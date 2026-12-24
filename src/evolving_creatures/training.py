"""Teach a creature to move during its life, then score it on unseen starts."""

from dataclasses import dataclass

import torch

from .env import DECISION_TIME, EPISODE_DECISIONS, FlatGround
from .genome import Genome
from .ppo import PPO, ActorCritic, PPOConfig
from .recording import Recorder

WORLDS = 2048
EVALUATION_WORLDS = 64
EVALUATION_SEED = 1_000_000  # far from training seeds: courses are never shared
WINDOW = 250  # decisions; steady progress is judged over 5 s


class Trainer:
    """Alternates rollouts and PPO updates on any environment with the same interface."""

    def __init__(self, env, brains: int, config: PPOConfig | None = None):
        self.env, self.config = env, config or PPOConfig()
        obs, state = env.observe()
        t, worlds = self.config.horizon, env.worlds
        self.model = ActorCritic(
            obs.shape[1], state.shape[1], env.actions, brains, initial_std=self.config.initial_std
        ).cuda()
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
        std = self.model.log_std.exp()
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


@dataclass(frozen=True)
class Score:
    """How far each evaluation run went, second by second."""

    traces: torch.Tensor  # (decision, run) distance in meters, frozen when a run ends
    lengths: torch.Tensor  # decisions lived by each run
    energy: torch.Tensor  # joules spent by each run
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
    genome: Genome, model: ActorCritic, seed: int = EVALUATION_SEED, record: bool = False
) -> Score:
    env = FlatGround(genome, EVALUATION_WORLDS, seed)
    alive = torch.ones(env.worlds, dtype=torch.bool, device="cuda")
    lengths = torch.zeros(env.worlds, dtype=torch.int64, device="cuda")
    distance = torch.zeros(env.worlds, device="cuda")
    traces = torch.zeros(EPISODE_DECISIONS, env.worlds, device="cuda")
    spent = torch.zeros(env.worlds, device="cuda")
    recorder = Recorder(env, EPISODE_DECISIONS) if record else None
    for t in range(EPISODE_DECISIONS):
        _, done = env.step(model.act(env.observe()[0]))
        if recorder:
            recorder.capture(t)
        distance = torch.where(alive, env.distance, distance)
        spent += torch.where(alive, env.power * DECISION_TIME, 0.0)
        lengths += alive
        alive &= ~done
        traces[t] = distance
    return Score(traces, lengths, spent, recorder.frames if recorder else None)


def live(
    genome: Genome, decisions: int, seed: int, config: PPOConfig | None = None, report=None
) -> ActorCritic:
    """Train a blank brain for one life."""
    torch.manual_seed(seed)
    env = FlatGround(genome, WORLDS, seed)
    env.scatter()
    trainer = Trainer(env, genome.brains, config)
    for i in range(max(1, decisions // trainer.decisions)):
        trainer.iterate()
        if report:
            report(i, trainer)
    return trainer.model
