"""Teach a creature to move during its life, then score it on unseen starts."""

from dataclasses import dataclass

import torch

from .body import PHYSICS_STEP
from .brain import Brain, blank, inherit
from .env import EPISODE_DECISIONS, FlatGround
from .genome import Genome
from .ppo import PPO, ActorCritic, PPOConfig
from .recording import Recorder
from .sim import DECISION_TIME

WORLDS = 2048
EVALUATION_WORLDS = 64
EVALUATION_SEED = 1_000_000  # far from training seeds: courses are never shared
REFLEX_WARMUP = 50  # decisions of pure noise, to learn what senses usually say
REFLEX_DECISIONS = 300
REFLEX_FINALISTS = 32
REFLEX_STRENGTH = 3.0
WINDOW = 250  # decisions; steady progress is judged over 5 s


class Trainer:
    """Alternates rollouts and PPO updates on any environment with the same interface."""

    def __init__(self, env, model: ActorCritic, config: PPOConfig | None = None):
        self.env, self.config, self.model = env, config or PPOConfig(), model.cuda()
        obs, state = env.observe()
        t, worlds = self.config.horizon, env.worlds
        self.ppo = PPO(self.model, self.config)
        self.obs = torch.zeros(t, worlds, obs.shape[1], device="cuda")
        self.states = torch.zeros(t + 1, worlds, state.shape[1], device="cuda")
        self.actions = torch.zeros(t, worlds, env.actions, device="cuda")
        self.rewards = torch.zeros(t, worlds, device="cuda")
        self.dones = torch.zeros(t, worlds, device="cuda")
        self.drift = torch.zeros(worlds, env.actions, device="cuda")

    @property
    def decisions(self) -> int:
        """Decisions taken by one call to `iterate`."""
        return self.rewards.numel()

    def iterate(self) -> None:
        self.collect()
        self.learn()

    @torch.no_grad()
    def collect(self) -> None:
        std = self.model.spread.exp()
        for t in range(self.config.horizon):
            self.obs[t], self.states[t] = self.env.observe()
            mean = self.model.act(self.obs[t])
            self.actions[t] = mean + std * torch.randn_like(mean)
            # Muscles average out noise that changes every 20 ms. The remembered part of the
            # noise is added outside the policy, like a push from the world, so PPO's
            # probabilities stay exact.
            applied = self.actions[t] + self.drift
            self.drift = self.config.noise_memory * (applied - mean)
            self.rewards[t], done = self.env.step(applied)
            self.dones[t] = done
            self.env.restart(done)
            self.drift.masked_fill_(done[:, None], 0.0)
        _, self.states[-1] = self.env.observe()

    def learn(self) -> None:
        self.model.obs_norm.update(self.obs)
        self.model.state_norm.update(self.states)
        self.ppo.update(self.obs, self.states, self.actions, self.rewards, self.dones)


@torch.no_grad()
def find_reflex(env, model: ActorCritic) -> int:
    """Give a blank brain the best of many random reflexes, and return the decisions spent.

    Exploration around a creature that does nothing rarely finds a gait: small moves lead
    nowhere. But among thousands of random connections to the muscles, some already walk.
    """
    everyone = torch.ones(env.worlds, dtype=torch.bool, device="cuda")
    first, last = model.actor[0], model.actor[-1]
    # Nothing in these short trials tells how to react to energy running out.
    first.weight[:, env.wiring.senses.index("energy")] = 0.0
    model.obs_norm.update(_senses(env, REFLEX_WARMUP, lambda obs: REFLEX_STRENGTH * noise(env)))

    weights = torch.randn(env.worlds, last.out_features, last.in_features + 1, device="cuda")
    weights *= REFLEX_STRENGTH
    seen = _senses(env, REFLEX_WARMUP, lambda obs: REFLEX_STRENGTH * noise(env))
    thoughts = model.actor[:-1](model.obs_norm(seen)).square().mean((0, 1)).sqrt()
    weights[..., :-1] /= thoughts * last.in_features**0.5
    # Starts given to each reflex, and how many go on to the next round.
    contest = [(1, REFLEX_FINALISTS), (env.worlds // REFLEX_FINALISTS, 1)]
    for starts, winners in contest:
        env.restart(everyone)
        for _ in range(REFLEX_DECISIONS):
            env.step(model.act(env.observe()[0], weights.repeat_interleave(starts, 0)))
        reached = env.distance.nan_to_num(-1.0).view(-1, starts).median(dim=1).values
        weights = weights[reached.topk(winners).indices]
    last.weight.copy_(weights[0, :, :-1])
    last.bias.copy_(weights[0, :, -1])
    env.restart(everyone)
    model.renormalize(_senses(env, REFLEX_DECISIONS, model.act))
    return env.worlds * (2 * REFLEX_WARMUP + 3 * REFLEX_DECISIONS)


def noise(env) -> torch.Tensor:
    return torch.randn(env.worlds, env.actions, device="cuda")


def _senses(env, decisions: int, policy) -> torch.Tensor:
    """What is sensed during a few decisions."""
    seen = []
    for _ in range(decisions):
        seen.append(env.observe()[0])
        env.step(policy(seen[-1]))
    return torch.stack(seen)


@dataclass(frozen=True)
class Score:
    """How far each evaluation run went, second by second."""

    traces: torch.Tensor  # (decision, run) distance in meters, frozen when a run ends
    lengths: torch.Tensor  # decisions lived by each run
    energy: torch.Tensor  # joules spent by each run
    broken: int = 0  # runs stopped because the physics broke down
    frames: torch.Tensor | None = None  # (decision, run, value), when recorded

    @property
    def distances(self) -> torch.Tensor:
        return self.traces[-1]

    @property
    def distance(self) -> float:
        """The creature's score: the median distance."""
        return self.distances.median().item()

    @property
    def median_run(self) -> int:
        """The run whose distance is the score."""
        return self.distances.median(dim=0).indices.item()

    @property
    def forward_share(self) -> float:
        """Share of runs that end ahead of where they started."""
        return (self.distances > 0).float().mean().item()

    @property
    def steady_share(self) -> float:
        """Share of 5 s windows, over all runs, that move the creature forward."""
        progress = self.traces[WINDOW - 1 :: WINDOW].diff(dim=0, prepend=self.traces[:1])
        starts = torch.arange(len(progress), device=progress.device)[:, None] * WINDOW
        lived = starts + WINDOW <= self.lengths
        return (progress > 0)[lived].float().mean().item() if lived.any() else 0.0


@torch.no_grad()
def evaluate(
    genome: Genome,
    brain: Brain,
    seed: int = EVALUATION_SEED,
    record: bool = False,
    decisions: int = EPISODE_DECISIONS,
    step: float = PHYSICS_STEP,
) -> Score:
    model = brain.model().cuda()
    env = FlatGround(genome, EVALUATION_WORLDS, seed, step)
    alive = torch.ones(env.worlds, dtype=torch.bool, device="cuda")
    lengths = torch.zeros(env.worlds, dtype=torch.int64, device="cuda")
    distance = torch.zeros(env.worlds, device="cuda")
    traces = torch.zeros(decisions, env.worlds, device="cuda")
    spent = torch.zeros(env.worlds, device="cuda")
    broken = torch.zeros(env.worlds, dtype=torch.bool, device="cuda")
    recorder = Recorder(env, decisions) if record else None
    for t in range(decisions):
        _, done = env.step(model.act(env.observe()[0]))
        if recorder:
            recorder.capture(t)
        distance = torch.where(alive, env.distance, distance)
        spent += torch.where(alive, env.power * DECISION_TIME, 0.0)
        lengths += alive
        broken |= alive & env.broken
        alive &= ~done
        traces[t] = distance
        if t % WINDOW == WINDOW - 1 and not alive.any():
            traces[t:] = distance
            break
    frames = recorder.frames if recorder else None
    return Score(traces, lengths, spent, int(broken.sum()), frames)


def live(
    genome: Genome,
    decisions: int,
    seed: int,
    parent: Brain | None = None,
    config: PPOConfig | None = None,
    report=None,
) -> Brain:
    """Train for one life, from the parent's brain or from a blank one."""
    torch.manual_seed(seed)
    env = FlatGround(genome, WORLDS, seed)
    config = config or PPOConfig()
    if parent:
        model = inherit(parent, env.wiring)
    else:
        model = blank(env.wiring, config.initial_std).cuda()
        decisions -= find_reflex(env, model)
    env.scatter()
    trainer = Trainer(env, model, config)
    for i in range(max(1, decisions // trainer.decisions)):
        trainer.iterate()
        if report:
            report(i, trainer)
    return Brain.of(trainer.model, env.wiring)
