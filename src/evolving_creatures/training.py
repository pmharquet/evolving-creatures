"""Teach a creature to move during its life, then score it on unseen starts."""

from dataclasses import dataclass

import torch

from .body import PHYSICS_STEP
from .brain import Brain, blank, inherit
from .course import Course, make_course
from .env import EPISODE_DECISIONS, World
from .foraging import Foraging
from .genome import Genome
from .meadow import MEADOW, make_meadow
from .ppo import PPO, ActorCritic, PPOConfig
from .recording import Recorder
from .sim import DECISION_TIME
from .terrain import Terrain
from .ways import Observer

WORLDS = 4096
EVALUATION_WORLDS = 256  # each on its own course, the same for all creatures
EVALUATION_SEED = 1_000_000_000  # far from training seeds: courses are never shared
COURSES = 64  # different courses in one training
START_BLOCKS = 2  # training lives start on any of the first blocks, to meet harder ground
REFLEX_WARMUP = 50  # decisions of pure noise, to learn what senses usually say
REFLEX_START = 100  # decisions; what a reflex does first, like falling forward, does not count
REFLEX_DECISIONS = 400
REFLEX_FINALISTS = 32
REFLEX_STRENGTH = 3.0
WINDOW = 250  # decisions; steady progress is judged over 5 s
# How much a reward counts for each decision it is away. A corridor pays at every step, food only
# after a detour: with the usual 0.99, which looks 2 s ahead, creatures stopped for good halfway
# through their life. This looks 7 s ahead.
FARSIGHTED = 0.997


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
        reflexes = weights.repeat_interleave(starts, 0)
        for t in range(REFLEX_DECISIONS):
            if t == REFLEX_START:
                start = env.distance.clone()
            env.step(model.act(env.sense(), reflexes))
        reached = (env.distance - start).nan_to_num(-1.0).view(-1, starts).median(dim=1).values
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
        seen.append(env.sense())
        env.step(policy(seen[-1]))
    return torch.stack(seen)


@dataclass(frozen=True)
class Score:
    """What each evaluation run was worth, second by second."""

    traces: torch.Tensor  # (decision, run) distance in meters, or meals; frozen when a run ends
    lengths: torch.Tensor  # decisions lived by each run
    energy: torch.Tensor  # joules spent by each run
    broken: int = 0  # runs stopped because the physics broke down
    meals: bool = False  # whether meals are counted, rather than meters
    recorder: Recorder | None = None
    way: dict[str, float] | None = None  # how the creature lived, see `ways.py`

    @property
    def results(self) -> torch.Tensor:
        return self.traces[-1]

    @property
    def value(self) -> float:
        """The creature's score."""
        return self.after(len(self.traces))

    def after(self, decisions: int) -> float:
        """The score that the first decisions alone would give.

        A lucky run can go very far, so meters are judged by their median. No run can eat much
        more than the others, and the median of whole numbers hides progress: meals are averaged.
        """
        reached = self.traces[decisions - 1]
        return (reached.mean() if self.meals else reached.median()).item()

    @property
    def typical_run(self) -> int:
        """The run closest to the score."""
        return (self.results - self.value).abs().argmin().item()

    @property
    def forward_share(self) -> float:
        """Share of runs that end ahead of where they started, or that found food."""
        return (self.results > 0).float().mean().item()

    @property
    def steady_share(self) -> float:
        """Share of 5 s windows, over all runs, that move the creature forward."""
        progress = self.traces[WINDOW - 1 :: WINDOW].diff(dim=0, prepend=self.traces[:1])
        starts = torch.arange(len(progress), device=progress.device)[:, None] * WINDOW
        lived = starts + WINDOW <= self.lengths
        return (progress > 0)[lived].float().mean().item() if lived.any() else 0.0


def courses(seed: int, kinds: tuple[str, ...], count: int = COURSES) -> list[Course]:
    seeds = range(seed * COURSES, seed * COURSES + count)
    if MEADOW in kinds:
        return [make_meadow(s) for s in seeds]
    return [make_course(s, kinds) for s in seeds]


def world_of(
    genome: Genome,
    worlds: int,
    seed: int,
    kinds: tuple[str, ...],
    count: int = COURSES,
    **options,
) -> World:
    """A creature where it lives: in a meadow, on courses, or on endless flat ground."""
    terrain = Terrain(courses(seed, kinds, count)) if kinds else None
    if MEADOW in kinds:
        return Foraging(genome, worlds, seed, terrain=terrain, **options)
    return World(genome, worlds, seed, terrain=terrain, **options)


@torch.no_grad()
def evaluate(
    genome: Genome,
    brain: Brain,
    seed: int = EVALUATION_SEED,
    record: bool = False,
    decisions: int = EPISODE_DECISIONS,
    step: float = PHYSICS_STEP,
    kinds: tuple[str, ...] = (),
) -> Score:
    """Score on unseen courses made of these kinds of blocks, in unseen meadows, or on flat
    ground."""
    model = brain.model().cuda()
    env = world_of(genome, EVALUATION_WORLDS, seed, kinds, EVALUATION_WORLDS, step=step)
    alive = torch.ones(env.worlds, dtype=torch.bool, device="cuda")
    lengths = torch.zeros(env.worlds, dtype=torch.int64, device="cuda")
    result = torch.zeros(env.worlds, device="cuda")
    traces = torch.zeros(decisions, env.worlds, device="cuda")
    spent = torch.zeros(env.worlds, device="cuda")
    broken = torch.zeros(env.worlds, dtype=torch.bool, device="cuda")
    recorder, observer = Recorder(env, decisions) if record else None, Observer(env)
    for t in range(decisions):
        _, done = env.step(model.act(env.sense()))
        if recorder:
            recorder.capture(t)
        observer.watch(alive)
        result = torch.where(alive, env.result, result)
        spent += torch.where(alive, env.power * DECISION_TIME, 0.0)
        lengths += alive
        broken |= alive & env.broken
        alive &= ~done
        traces[t] = result
        if t % WINDOW == WINDOW - 1 and not alive.any():
            traces[t:] = result
            break
    return Score(
        traces, lengths, spent, int(broken.sum()), MEADOW in kinds, recorder, observer.way()
    )


def live(
    genome: Genome,
    decisions: int,
    seed: int,
    parent: Brain | None = None,
    config: PPOConfig | None = None,
    report=None,
    kinds: tuple[str, ...] = (),
    moved: bool = False,
) -> Brain:
    """Train for one life, from the parent's brain or from a blank one. Say if the parent `moved`
    here from another scenery."""
    torch.manual_seed(seed)
    starts = 1 if MEADOW in kinds else START_BLOCKS
    env = world_of(genome, WORLDS, seed, kinds, start_blocks=starts, patient=False)
    config = config or (PPOConfig(gamma=FARSIGHTED) if MEADOW in kinds else PPOConfig())
    if parent:
        twins = {m.id: m.twin for m in genome.muscles if m.twin}
        model = inherit(parent, env.wiring, moved, twins)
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
