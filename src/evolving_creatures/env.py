"""A creature on its course: go as far forward as possible on limited energy."""

import math

import mujoco
import numpy as np
import torch
import warp as wp

from . import water
from .body import (
    CONTACT_ROWS,
    FLAT,
    PHYSICS_STEP,
    build_model,
    corridor,
    eye_rays,
    locate,
    rest_frames,
    start_height,
)
from .brain import Wiring
from .contacts import ReliefContacts
from .course import BEHIND, BLOCK, CELL, CORRIDOR
from .eyes import RANGE, RAYS
from .genome import Ear, Eye, Genome, Memory, Skin
from .sim import DECISION_TIME, BatchSim, rotate
from .symmetry import Symmetry
from .terrain import Terrain

EPISODE_DECISIONS = 3000  # 60 s
EFFORT = 0.02  # W per newton of activated muscle
ENERGY_PENALTY = 0.0001  # reward lost per watt, against 1 per m/s
MAX_SPEED = 30.0  # m/s; faster than this, the physics has broken down
TILT = 0.1  # rad; spread of the birth poses
RESTING_ACTION = -1.0  # shifts the network's zero towards relaxed muscles
BIRTH = 1.0  # m; where creatures are born on a block's landing
SCOUT = (-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)  # m ahead; ground heights the critic sees


class World:
    """Many copies of one creature, on endless flat ground or each on a course of `terrain`."""

    def __init__(
        self,
        genome: Genome,
        worlds: int,
        seed: int,
        step: float = PHYSICS_STEP,
        terrain: Terrain | None = None,
        start_blocks: int = 1,
    ):
        self.genome, self.terrain, self.start_blocks = genome, terrain, start_blocks
        self.worlds = worlds
        self.random = torch.Generator("cuda").manual_seed(seed)
        self.model = build_model(genome, corridor(CORRIDOR) if terrain else FLAT, step)
        self._place_senses()
        contacts = 8 + 4 * len(genome.segments) * (2 if terrain else 1)
        self.lane = torch.arange(worlds, dtype=torch.int32, device="cuda")
        self.origin = torch.zeros(worlds, 3, device="cuda")
        own, before_step, add_contacts = (), None, None
        if terrain:
            self.lane %= terrain.lanes
            own = ("geom_friction",)
            before_step = self._water()
            add_contacts = ReliefContacts(self.model, terrain.relief(self.lane, self.origin))
        self.sim = BatchSim(
            self.model,
            worlds,
            contacts,
            CONTACT_ROWS * contacts + self.model.njnt,
            own,
            before_step,
            add_contacts,
        )
        self.actions = self.model.nu
        self.capacity, self.fixed_power = genome.energy, genome.power
        self.force = torch.tensor([m.force for m in genome.muscles], device="cuda")
        self.height, self.heading = start_height(self.model), math.radians(genome.heading)
        self.center, self.reach = _extent(self.model, genome)

        self.energy = torch.full((worlds,), self.capacity, device="cuda")
        self.age = torch.zeros(worlds, dtype=torch.int64, device="cuda")
        self.distance = torch.zeros(worlds, device="cuda")
        self.saturated = torch.zeros((), dtype=torch.int64, device="cuda")
        self.unstable = torch.zeros((), dtype=torch.int64, device="cuda")
        self.speed = torch.zeros(worlds, device="cuda")
        self.power = torch.zeros(worlds, device="cuda")
        self.broken = torch.zeros(worlds, dtype=torch.bool, device="cuda")
        if terrain:
            starts = [BLOCK * i + BIRTH for i in range(start_blocks)]
            heights = [terrain.landing(x, self.reach) for x in starts]
            self.births = torch.zeros(terrain.lanes, start_blocks, 3, device="cuda")
            self.births[:, :, 0] = torch.tensor(starts)
            self.births[:, :, 2] = torch.stack(heights, dim=1)
        self._start = torch.zeros(worlds, device="cuda")
        self._fresh = torch.ones(worlds, dtype=torch.bool, device="cuda")
        self._birth(self._fresh)

    def scatter(self) -> None:
        """Give worlds different ages and energies, so that they do not all end together."""
        self.age.random_(0, EPISODE_DECISIONS, generator=self.random)
        self.energy.uniform_(0.1, 1.0, generator=self.random).mul_(self.capacity)

    # Birth

    def _birth(self, mask: torch.Tensor) -> None:
        if self.terrain:
            self._settle(mask)
        self.sim.reset(mask, self._poses())

    def _settle(self, mask: torch.Tensor) -> None:
        """Choose the block where each world starts."""
        blocks = torch.randint(
            self.start_blocks, (self.worlds,), device="cuda", generator=self.random
        )
        origin = self.births[self.lane, blocks]
        self.origin.copy_(torch.where(mask[:, None], origin, self.origin))

    def _poses(self) -> torch.Tensor:
        """Birth poses, slightly tilted: a perfectly upright body would balance on edge."""
        qpos = torch.zeros_like(self.sim.qpos)
        qpos[:, 7:].uniform_(-0.1, 0.1, generator=self.random)
        roll, pitch, yaw = torch.rand(3, self.worlds, device="cuda", generator=self.random) - 0.5
        half = torch.stack([roll * TILT, pitch * TILT, self.heading + yaw * TILT]) / 2
        (cr, cp, cy), (sr, sp, sy) = half.cos(), half.sin()
        if self.terrain:  # in the middle of the corridor
            qpos[:, 0], qpos[:, 1] = -self.center[0], -self.center[1]
        qpos[:, 2] = self.height
        qpos[:, 3] = cr * cp * cy + sr * sp * sy
        qpos[:, 4] = sr * cp * cy - cr * sp * sy
        qpos[:, 5] = cr * sp * cy + sr * cp * sy
        qpos[:, 6] = cr * cp * sy - sr * sp * cy
        return qpos

    def _water(self):
        shapes, t = water.pieces(self.genome, self.model), self.terrain
        lanes = water.Lanes(
            wp.from_torch(t.water),
            wp.from_torch(self.lane),
            wp.from_torch(self.origin, dtype=wp.vec3),
            -BEHIND,
            CELL,
        )
        return lambda data: water.launch(shapes, lanes, data)

    # Senses

    def _place_senses(self) -> None:
        """Where each sense organ sits, and the names of what it reports."""
        model, genome = self.model, self.genome
        by_id = {s.id: s for s in genome.segments}
        self.sense_names: list[str] = []
        eyes = genome.having(Eye)
        if eyes:
            origins, rays, bodies = [], [], []
            for eye in eyes:
                origins.append(locate(by_id[eye.on.segment], eye.on))
                rays.append(eye_rays(eye))
                bodies.append(model.body(eye.on.segment).id)
                self.sense_names += [f"{eye.id}.distance.{k}" for k in range(RAYS)]
                self.sense_names += [f"{eye.id}.water.{k}" for k in range(RAYS)]
            self._eye_origins = torch.tensor(np.array(origins), dtype=torch.float32).cuda()
            self._eye_rays = torch.tensor(np.stack(rays), dtype=torch.float32).cuda()
            self._eye_bodies = bodies
        self._ears = [
            (
                model.site(ear.id).id,
                *(model.sensor(f"{ear.id}:{kind}").adr[0] for kind in ("turn", "push")),
            )
            for ear in genome.having(Ear)
        ]
        for ear in genome.having(Ear):
            self.sense_names += [f"{ear.id}.{k}.{a}" for k in ("up", "turn", "push") for a in "xyz"]
        self._skins = [model.sensor(skin.id).adr[0] for skin in genome.having(Skin)]
        self.sense_names += [f"{skin.id}.touch" for skin in genome.having(Skin)]

    def _organ_senses(self) -> list[torch.Tensor]:
        s, found = self.sim, []
        if self.genome.having(Eye):
            distance, wet = self.look()
            # Closeness rather than distance: nothing in sight reads as zero.
            closeness = 1 - distance / RANGE
            found.append(torch.cat([closeness, wet.float()], dim=2).flatten(1))
        for site, turn, push in self._ears:
            up = rotate(_inverse(s.site_quaternion[:, site]), _UP.expand(self.worlds, 3))
            found += [up, s.sensors[:, turn : turn + 3], s.sensors[:, push : push + 3] / 9.81]
        for touch in self._skins:
            found.append(torch.log1p(s.sensors[:, touch : touch + 1]))
        # Newborns feel nothing yet: the simulator still holds the end of the previous life.
        return [torch.where(self._fresh[:, None], 0.0, sense) for sense in found]

    def look(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(world, eye, ray) distances, and whether each ray ends on water."""
        s = self.sim
        turn = s.body_quaternion[:, self._eye_bodies]
        origin = s.body_position[:, self._eye_bodies] + rotate(
            turn, self._eye_origins.expand(self.worlds, -1, -1)
        )
        rays = self._eye_rays.expand(self.worlds, -1, -1, -1)
        rays = rotate(turn[:, :, None].expand(-1, -1, RAYS, -1), rays)
        origin = origin[:, :, None].expand(-1, -1, RAYS, -1) + self.origin[:, None, None]
        if self.terrain is None:  # endless flat ground
            falling = rays[..., 2] < -1e-6
            distance = torch.where(falling, origin[..., 2] / -rays[..., 2].clamp(max=-1e-6), RANGE)
            return distance.clamp(0, RANGE), torch.zeros_like(falling)
        distance, wet = self.terrain.rays.cast(origin.flatten(1, 2), rays.flatten(1, 2), self.lane)
        shape = (self.worlds, len(self._eye_bodies), RAYS)
        return distance.view(shape), wet.view(shape)

    def _course_ahead(self) -> torch.Tensor:
        """What the critic knows of the course: ground ahead, water, grip, place across."""
        born = torch.tensor([0.0, 0.0, self.height], device="cuda")
        place = torch.where(self._fresh[:, None], born, self.sim.center_of_mass) + self.origin
        t = self.terrain
        x, lane = place[:, :1] + torch.tensor(SCOUT, device="cuda"), self.lane[:, None]
        ground = t.ground(lane, x, place[:, 1:2]) - place[:, 2:]
        depth = (t.level(lane, x[:, 1:2]) - place[:, 2:]).clamp(-1, 1)
        return torch.cat([ground, depth, t.grip(lane, x[:, 1:2]), place[:, 1:2]], dim=1)

    def sense(self) -> torch.Tensor:
        """What the creature senses."""
        s, share = self.sim, self.energy[:, None] / self.capacity
        inner = [s.qpos[:, 7:], s.qvel[:, 6:], s.act, s.muscle_length, share]
        return torch.cat([*inner, *self._organ_senses()], dim=1)

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the creature senses, and the fuller state only the critic sees."""
        s, obs = self.sim, self.sense()
        state = [s.qpos[:, 2:7], s.qvel[:, :6], self.age[:, None] / EPISODE_DECISIONS]
        if self.terrain:
            state.append(self._course_ahead())
        return obs, torch.cat([obs, *state], dim=1)

    @property
    def wiring(self) -> Wiring:
        """Names of everything `observe` returns, in the same order."""
        joints = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        muscles = [m.id for m in self.genome.muscles]
        senses = [f"{j}.angle" for j in joints] + [f"{j}.speed" for j in joints]
        senses += [f"{m}.activation" for m in muscles] + [f"{m}.length" for m in muscles]
        senses += ["energy", *self.sense_names]
        states = [*senses, *(f"root.{i}" for i in range(11)), "age"]
        if self.terrain:
            states += [f"course.{i}" for i in range(len(SCOUT) + 3)]
        brains = [b.id for b in self.genome.brains]
        memory = next((m.id for m in self.genome.having(Memory)), None)
        return Wiring(
            tuple(senses),
            tuple(states),
            tuple(muscles),
            tuple(brains),
            memory,
            self._mirror(senses),
        )

    def _mirror(self, senses: list[str]) -> tuple[tuple[int, ...], ...] | None:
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

        # Left and right swap in what ears feel; rotations also change sense.
        flipped = (".up.y", ".push.y", ".turn.x", ".turn.z")
        return (
            tuple(senses.index(other(s)) for s in senses),
            tuple(-1 if s.endswith(flipped) else 1 for s in senses),
            tuple(muscles.index(others[m]) for m in muscles),
        )

    # Life

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance every world by one decision; returns rewards and ended episodes."""
        s = self.sim
        s.ctrl.copy_(torch.sigmoid(action + RESTING_ACTION))
        if self.terrain:
            place = torch.where(self._fresh, 0.0, s.center_of_mass[:, 0]) + self.origin[:, 0]
            s.fields["geom_friction"][:, 0, 0] = self.terrain.grip(self.lane, place)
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
        self._birth(done)
        self.energy.masked_fill_(done, self.capacity)
        self.age.masked_fill_(done, 0)
        self.distance.masked_fill_(done, 0.0)
        self._fresh = done.clone()


_UP = torch.tensor([0.0, 0.0, 1.0], device="cuda" if torch.cuda.is_available() else "cpu")


def _inverse(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion * torch.tensor([1.0, -1.0, -1.0, -1.0], device=quaternion.device)


def _extent(model: mujoco.MjModel, genome: Genome) -> tuple[tuple[float, float], float]:
    """Center of mass at rest, seen from the root, and how far the body reaches from it."""
    data = mujoco.MjData(model)
    half = math.radians(genome.heading) / 2
    data.qpos[3:7] = [math.cos(half), 0, 0, math.sin(half)]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    x, y, _ = data.subtree_com[1]
    ends = [
        point
        for s in genome.segments
        for origin, frame in [rest_frames(genome)[s.id]]
        for point in (origin, origin + s.length * frame[:, 0])
    ]
    return (x, y), max(abs(p[0] - x) for p in ends) + max(s.radius for s in genome.segments)
