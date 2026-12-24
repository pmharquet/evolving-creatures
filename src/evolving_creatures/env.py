"""A creature on flat ground: go as far forward as possible on limited energy."""

import math

import torch

from .body import CONTACT_ROWS, PHYSICS_STEP, build_model, start_height
from .brain import Wiring
from .genome import Genome
from .sim import DECISION_TIME, BatchSim
from .symmetry import Symmetry

EPISODE_DECISIONS = 3000  # 60 s
EFFORT = 0.02  # W per newton of activated muscle
ENERGY_PENALTY = 0.0001  # reward lost per watt, against 1 per m/s
MAX_SPEED = 30.0  # m/s; faster than this, the physics has broken down
TILT = 0.1  # rad; spread of the birth poses
RESTING_ACTION = -1.0  # shifts the network's zero towards relaxed muscles


class FlatGround:
    def __init__(self, genome: Genome, worlds: int, seed: int, step: float = PHYSICS_STEP):
        self.genome, self.model = genome, build_model(genome, step=step)
        contacts = 8 + 4 * len(genome.segments)
        self.sim = BatchSim(self.model, worlds, contacts, CONTACT_ROWS * contacts + self.model.njnt)
        self.worlds, self.actions = worlds, self.model.nu
        self.capacity, self.fixed_power = genome.energy, genome.power
        self.force = torch.tensor([m.force for m in genome.muscles], device="cuda")
        self.height, self.heading = start_height(self.model), math.radians(genome.heading)
        self.random = torch.Generator("cuda").manual_seed(seed)

        self.energy = torch.full((worlds,), self.capacity, device="cuda")
        self.age = torch.zeros(worlds, dtype=torch.int64, device="cuda")
        self.distance = torch.zeros(worlds, device="cuda")
        self.saturated = torch.zeros((), dtype=torch.int64, device="cuda")
        self.unstable = torch.zeros((), dtype=torch.int64, device="cuda")
        self.speed = torch.zeros(worlds, device="cuda")
        self.power = torch.zeros(worlds, device="cuda")
        self.broken = torch.zeros(worlds, dtype=torch.bool, device="cuda")
        self._start = torch.zeros(worlds, device="cuda")
        self._fresh = torch.ones(worlds, dtype=torch.bool, device="cuda")
        self.sim.reset(self._fresh, self._poses())

    def scatter(self) -> None:
        """Give worlds different ages and energies, so that they do not all end together."""
        self.age.random_(0, EPISODE_DECISIONS, generator=self.random)
        self.energy.uniform_(0.1, 1.0, generator=self.random).mul_(self.capacity)

    def _poses(self) -> torch.Tensor:
        """Birth poses, slightly tilted: a perfectly upright body would balance on edge."""
        qpos = torch.zeros_like(self.sim.qpos)
        qpos[:, 7:].uniform_(-0.1, 0.1, generator=self.random)
        roll, pitch, yaw = torch.rand(3, self.worlds, device="cuda", generator=self.random) - 0.5
        half = torch.stack([roll * TILT, pitch * TILT, self.heading + yaw * TILT]) / 2
        (cr, cp, cy), (sr, sp, sy) = half.cos(), half.sin()
        qpos[:, 2] = self.height
        qpos[:, 3] = cr * cp * cy + sr * sp * sy
        qpos[:, 4] = sr * cp * cy - cr * sp * sy
        qpos[:, 5] = cr * sp * cy + sr * cp * sy
        qpos[:, 6] = cr * cp * sy - sr * sp * cy
        return qpos

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the creature senses, and the fuller state only the critic sees."""
        s = self.sim
        share = self.energy[:, None] / self.capacity
        obs = torch.cat([s.qpos[:, 7:], s.qvel[:, 6:], s.act, s.muscle_length, share], dim=1)
        age = self.age[:, None] / EPISODE_DECISIONS
        return obs, torch.cat([obs, s.qpos[:, 2:7], s.qvel[:, :6], age], dim=1)

    @property
    def wiring(self) -> Wiring:
        """Names of everything `observe` returns, in the same order."""
        joints = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        muscles = [m.id for m in self.genome.muscles]
        senses = [f"{j}.angle" for j in joints] + [f"{j}.speed" for j in joints]
        senses += [f"{m}.activation" for m in muscles] + [f"{m}.length" for m in muscles]
        senses += ["energy"]
        states = [*senses, *(f"root.{i}" for i in range(11)), "age"]
        brains = [b.id for b in self.genome.brains]
        return Wiring(
            tuple(senses), tuple(states), tuple(muscles), tuple(brains), self._mirror(senses)
        )

    def _mirror(self, senses: list[str]) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        twins = Symmetry.of(self.genome)
        if twins is None:
            return None
        parents = {s.id: s.parent for s in self.genome.segments}
        others = dict(twins.organs)
        for segment, twin in twins.segments.items():
            # The hinge between two twins is in the middle: it is its own mirror image.
            between = twin == parents[segment] or segment == parents[twin]
            others[segment] = segment if between else twin
        muscles = [m.id for m in self.genome.muscles]

        def other(sense: str) -> str:
            part, _, kind = sense.partition(".")
            return f"{others[part]}.{kind}" if part in others else sense

        return (
            tuple(senses.index(other(s)) for s in senses),
            tuple(muscles.index(others[m]) for m in muscles),
        )

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance every world by one decision; returns rewards and ended episodes."""
        s = self.sim
        s.ctrl.copy_(torch.sigmoid(action + RESTING_ACTION))
        s.step()
        self.saturated += s.take_saturated().sum()

        work = (s.muscle_force * s.muscle_velocity).clamp(min=0).sum(1)
        self.power = self.fixed_power + EFFORT * (s.act * self.force).sum(1) + work
        # Distance is measured at the center of mass: growing longer or falling forward
        # must not count as progress.
        distance = s.center_of_mass[:, 0] - self._start
        distance = torch.where(self._fresh, 0.0, distance)
        self._start = torch.where(self._fresh, s.center_of_mass[:, 0], self._start)
        self._fresh = torch.zeros_like(self._fresh)
        self.speed = (distance - self.distance) / DECISION_TIME
        broken = ~(torch.isfinite(s.qpos).all(1) & torch.isfinite(self.power))
        broken |= ~(self.speed.abs() < MAX_SPEED)
        self.broken = broken
        self.unstable += broken.sum()
        self.distance = torch.where(broken, self.distance, distance)
        self.energy -= torch.where(broken, 0.0, self.power * DECISION_TIME)
        self.age += 1

        reward = torch.where(broken, 0.0, self.speed - ENERGY_PENALTY * self.power)
        done = broken | (self.energy <= 0) | (self.age >= EPISODE_DECISIONS)
        return reward, done

    def restart(self, done: torch.Tensor) -> None:
        self.sim.reset(done, self._poses())
        self.energy.masked_fill_(done, self.capacity)
        self.age.masked_fill_(done, 0)
        self.distance.masked_fill_(done, 0.0)
        self._fresh = done.clone()
