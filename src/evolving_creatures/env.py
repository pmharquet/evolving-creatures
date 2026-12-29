"""A creature on its course: go as far forward as possible on limited energy."""

import math

import mujoco
import numpy as np
import torch
import warp as wp

from . import water
from .anatomy import corners, eye_rays, surface
from .body import CONTACT_ROWS, FLAT, PHYSICS_STEP, build_model, relief, start_height
from .brain import Wiring
from .contacts import CONTACTS, ReliefContacts
from .course import BLOCK, CELL
from .eyes import RANGE, RAYS
from .genome import RESERVE, Balance, Eye, Genome, Touch
from .sim import DECISION_TIME, BatchSim, rotate
from .terrain import Terrain

EPISODE_DECISIONS = 3000  # 60 s
EFFORT = 0.005  # W per newton of activated muscle
PATIENCE = 150  # decisions; how long training lets a creature go nowhere
NUDGE = 0.15  # m; what it must cover in that time to go on
MAX_SPEED = 30.0  # m/s; faster than this, the physics has broken down
TILT = 0.1  # rad; spread of the birth poses
RESTING_ACTION = -1.0  # shifts the network's zero towards relaxed muscles
BALANCE = ("up", "ahead", "turn", "push")
RHYTHMS = (1.0, 2.0, 3.0)  # Hz; every brain beats time, as spinal cords do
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
        patient: bool = True,
    ):
        """Without patience, creatures that no longer advance are born again.

        One that fell on its back would otherwise lie there for the rest of its minute, and
        most of what training sees would be bodies lying down.
        """
        self.genome, self.terrain, self.start_blocks = genome, terrain, start_blocks
        self.worlds, self.patient = worlds, patient
        self.random = torch.Generator("cuda").manual_seed(seed)
        self.model = build_model(genome, relief(terrain.walls) if terrain else FLAT, step)
        self._place_senses()
        contacts = 8 + len(genome.blocks) * (CONTACTS if terrain else 4)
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
        self.capacity, self.fixed_power = RESERVE, genome.power
        self.force = torch.tensor([m.force for m in genome.muscles], device="cuda")
        self.height, self.heading = start_height(genome), math.radians(genome.heading)
        self.center, self.reach = _extent(self.model, genome)

        self.first_energy = self.capacity
        self.energy = torch.full((worlds,), self.capacity, device="cuda")
        self.age = torch.zeros(worlds, dtype=torch.int64, device="cuda")
        self.distance = torch.zeros(worlds, device="cuda")
        self._waited = torch.zeros(worlds, dtype=torch.int64, device="cuda")
        self.saturated = torch.zeros((), dtype=torch.int64, device="cuda")
        self.unstable = torch.zeros((), dtype=torch.int64, device="cuda")
        self.speed = torch.zeros(worlds, device="cuda")
        self.power = torch.zeros(worlds, device="cuda")
        self.broken = torch.zeros(worlds, dtype=torch.bool, device="cuda")
        if terrain:
            starts = self._starts()
            heights = [terrain.landing(x, self.reach) for x in starts]
            self.births = torch.zeros(terrain.lanes, start_blocks, 3, device="cuda")
            self.births[:, :, 0] = torch.tensor(starts)
            self.births[:, :, 2] = torch.stack(heights, dim=1)
            self._scout = torch.tensor(SCOUT, device="cuda")
            self._born = torch.tensor([0.0, 0.0, self.height], device="cuda")
        self._beat = 2 * math.pi * DECISION_TIME * torch.tensor(RHYTHMS, device="cuda")
        self._start = torch.zeros(worlds, device="cuda")
        self._fresh = torch.ones(worlds, dtype=torch.bool, device="cuda")
        self._birth(self._fresh)
        self._milestone = torch.zeros_like(self.whereabouts)

    def scatter(self) -> None:
        """Give worlds different ages and energies, so that they do not all end together."""
        self.age.random_(0, EPISODE_DECISIONS, generator=self.random)
        self.energy.uniform_(0.1, 1.0, generator=self.random).mul_(self.capacity)
        self._waited.random_(0, PATIENCE, generator=self.random)

    # Birth

    def _starts(self) -> list[float]:
        """Places along the course where creatures are born."""
        return [BLOCK * i + BIRTH for i in range(self.start_blocks)]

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
        yaw = self._facing(yaw)
        half = torch.stack([roll * TILT, pitch * TILT, self.heading + yaw]) / 2
        (cr, cp, cy), (sr, sp, sy) = half.cos(), half.sin()
        if self.terrain:  # its center of mass right where it is born
            (x, y), c, s = self.center, yaw.cos(), yaw.sin()
            qpos[:, 0], qpos[:, 1] = s * y - c * x, -s * x - c * y
        qpos[:, 2] = self.height
        qpos[:, 3] = cr * cp * cy + sr * sp * sy
        qpos[:, 4] = sr * cp * cy - cr * sp * sy
        qpos[:, 5] = cr * sp * cy + sr * cp * sy
        qpos[:, 6] = cr * cp * sy - sr * sp * cy
        return qpos

    def _facing(self, luck: torch.Tensor) -> torch.Tensor:
        """Where newborns look, from their own heading, given a draw between -0.5 and 0.5."""
        return luck * TILT

    def _water(self):
        shapes, t = water.pieces(self.genome, self.model), self.terrain
        lanes = water.Lanes(
            wp.from_torch(t.water),
            wp.from_torch(self.lane),
            wp.from_torch(self.origin, dtype=wp.vec3),
            wp.vec2(*t.corner),
            CELL,
        )
        return lambda data: water.launch(shapes, lanes, data)

    # Senses

    def _place_senses(self) -> None:
        """Where each sense sits, and the names of what it reports."""
        model, genome = self.model, self.genome
        by_id = {b.id: b for b in genome.blocks}
        self.sense_names: list[str] = []
        self._eyes, balances = genome.having(Eye), genome.having(Balance)
        if self._eyes:
            origins = [surface(by_id[eye.block], eye.at) for eye in self._eyes]
            rays = [eye_rays(eye) for eye in self._eyes]
            self._eye_origins = torch.tensor(np.array(origins), dtype=torch.float32).cuda()
            self._eye_rays = torch.tensor(np.stack(rays), dtype=torch.float32).cuda()
            bodies = [model.body(eye.block).id for eye in self._eyes]
            self._eye_bodies = torch.tensor(bodies, device="cuda")
            for eye in self._eyes:
                self.sense_names += [f"{eye.id}.distance.{k}" for k in range(RAYS)]
                self.sense_names += [f"{eye.id}.water.{k}" for k in range(RAYS)]
        self._balances = [
            (model.site(b.id).id, *(model.sensor(f"{b.id}:{k}").adr[0] for k in ("turn", "push")))
            for b in balances
        ]
        for b in balances:
            self.sense_names += [f"{b.id}.{k}.{a}" for k in BALANCE for a in "xyz"]
        self._touches = [model.sensor(touch.id).adr[0] for touch in genome.having(Touch)]
        self.sense_names += [f"{touch.id}.newtons" for touch in genome.having(Touch)]

    def _outer_senses(self) -> list[torch.Tensor]:
        s, found = self.sim, []
        if self._eyes:
            distance, wet = self.look()
            # Closeness rather than distance: nothing in sight reads as zero.
            closeness = 1 - distance / RANGE
            found.append(torch.cat([closeness, wet.float()], dim=2).flatten(1))
        for site, turn, push in self._balances:
            back = _inverse(s.site_quaternion[:, site])
            found += [rotate(back, way.expand(self.worlds, 3)) for way in (_UP, _AHEAD)]
            found += [s.sensors[:, turn : turn + 3], s.sensors[:, push : push + 3] / 9.81]
        for touch in self._touches:
            found.append(torch.log1p(s.sensors[:, touch : touch + 1]))
        # Newborns feel nothing yet: the simulator still holds the end of the previous life.
        return [torch.where(self._fresh[:, None], 0.0, sense) for sense in found]

    def look(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(world, eye, ray) distances, and whether each ray ends on water."""
        origin, rays = self._gaze()
        if self.terrain is None:  # endless flat ground
            falling = rays[..., 2] < -1e-6
            distance = torch.where(falling, origin[..., 2] / -rays[..., 2].clamp(max=-1e-6), RANGE)
            return distance.clamp(0, RANGE), torch.zeros_like(falling)
        distance, wet = self.terrain.rays.cast(origin.flatten(1, 2), rays.flatten(1, 2), self.lane)
        shape = (self.worlds, len(self._eye_bodies), RAYS)
        return distance.view(shape), wet.view(shape)

    def view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The same for replays: what ends each ray is 1 for water, 2 for food, or else 0."""
        distance, wet = self.look()
        return distance, wet.float()

    def _gaze(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Where each (world, eye, ray) starts, and its direction."""
        s = self.sim
        turn = s.body_quaternion[:, self._eye_bodies]
        origin = s.body_position[:, self._eye_bodies] + rotate(
            turn, self._eye_origins.expand(self.worlds, -1, -1)
        )
        rays = self._eye_rays.expand(self.worlds, -1, -1, -1)
        rays = rotate(turn[:, :, None].expand(-1, -1, RAYS, -1), rays)
        return origin[:, :, None].expand(-1, -1, RAYS, -1) + self.origin[:, None, None], rays

    def _place(self) -> torch.Tensor:
        """Center of mass in the frame of the course, known even before the first step."""
        return torch.where(self._fresh[:, None], self._born, self.sim.center_of_mass) + self.origin

    def _surroundings(self) -> torch.Tensor:
        """What the critic knows of the course: ground ahead, water, grip, place across."""
        place, t = self._place(), self.terrain
        x, lane = place[:, :1] + self._scout, self.lane[:, None]
        ground = t.ground(lane, x, place[:, 1:2]) - place[:, 2:]
        depth = (t.level(lane, x[:, 1:2], place[:, 1:2]) - place[:, 2:]).clamp(-1, 1)
        return torch.cat([ground, depth, t.grip(lane, x[:, 1:2]), place[:, 1:2]], dim=1)

    def sense(self) -> torch.Tensor:
        """What the creature senses."""
        s, share = self.sim, self.energy[:, None] / self.capacity
        phase = self.age[:, None] * self._beat
        rhythm = [torch.sin(phase), torch.cos(phase)]
        inner = [s.qpos[:, 7:], s.qvel[:, 6:], s.act, s.muscle_length, share, *rhythm]
        return torch.cat([*inner, *self._outer_senses()], dim=1)

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the creature senses, and the fuller state only the critic sees."""
        s, obs = self.sim, self.sense()
        state = [s.qpos[:, 2:7], s.qvel[:, :6], self.age[:, None] / EPISODE_DECISIONS]
        if self.terrain:
            state.append(self._surroundings())
        return obs, torch.cat([obs, *state], dim=1)

    @property
    def wiring(self) -> Wiring:
        """Names of everything `observe` returns, in the same order."""
        joints = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        muscles = [m.id for m in self.genome.muscles]
        senses = [f"{j}.angle" for j in joints] + [f"{j}.speed" for j in joints]
        senses += [f"{m}.activation" for m in muscles] + [f"{m}.length" for m in muscles]
        senses += ["energy", *(f"rhythm.{i}" for i in range(2 * len(RHYTHMS)))]
        senses += self.sense_names
        states = [*senses, *(f"root.{i}" for i in range(11)), "age"]
        if self.terrain:
            states += self._surrounding_names()
        return Wiring(tuple(senses), tuple(states), tuple(muscles))

    def _surrounding_names(self) -> list[str]:
        return [f"course.{i}" for i in range(len(SCOUT) + 3)]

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
        distance = self._advance()
        self._fresh = torch.zeros_like(self._fresh)
        self.speed = (distance - self.distance) / DECISION_TIME
        broken = ~(torch.isfinite(s.qpos).all(1) & torch.isfinite(self.power))
        broken |= ~(self.speed.abs() < MAX_SPEED)
        self.broken = broken
        self.unstable += broken.sum()
        self.distance = torch.where(broken, self.distance, distance)
        self.energy -= torch.where(broken, 0.0, self.power * DECISION_TIME)
        self.age += 1

        # Effort already costs the energy that a life runs on. Charging it here as well taught
        # creatures that eat little to lie still.
        reward = torch.where(broken, 0.0, self.speed) + self._feed()
        done = broken | (self.energy <= 0) | (self.age >= EPISODE_DECISIONS)
        if not self.patient:
            done |= self._stuck()
        return reward, done

    def _advance(self) -> torch.Tensor:
        """Meters gained since birth.

        Measured at the center of mass: growing longer or falling forward must not count.
        """
        x = self.sim.center_of_mass[:, 0]
        self._start = torch.where(self._fresh, x, self._start)
        return x - self._start

    def _feed(self) -> torch.Tensor | float:
        """Reward for what is eaten: there is no food on a course."""
        return 0.0

    @property
    def result(self) -> torch.Tensor:
        """What a life is worth."""
        return self.distance

    @property
    def whereabouts(self) -> torch.Tensor:
        """Where each world stands, for `moved`."""
        return self.distance[:, None]

    def moved(self, since: torch.Tensor) -> torch.Tensor:
        """Meters covered since a call to `whereabouts`."""
        return (self.whereabouts - since)[:, 0]

    def _stuck(self) -> torch.Tensor:
        self._waited += 1
        due = self._waited >= PATIENCE
        stuck = due & (self.moved(self._milestone) < NUDGE)
        self._milestone = torch.where(due[:, None], self.whereabouts, self._milestone)
        self._waited.masked_fill_(due, 0)
        return stuck

    def restart(self, done: torch.Tensor) -> None:
        self._birth(done)
        self.energy.masked_fill_(done, self.first_energy)
        self.age.masked_fill_(done, 0)
        self.distance.masked_fill_(done, 0.0)
        self._milestone.masked_fill_(done[:, None], 0.0)
        self._waited.masked_fill_(done, 0)
        self._fresh = done.clone()


# Built once: every copy from the processor to the GPU waits for the GPU to finish its work.
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_UP = torch.tensor([0.0, 0.0, 1.0], device=_DEVICE)
_AHEAD = torch.tensor([1.0, 0.0, 0.0], device=_DEVICE)
_CONJUGATE = torch.tensor([1.0, -1.0, -1.0, -1.0], device=_DEVICE)


def _inverse(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion * _CONJUGATE


def _extent(model: mujoco.MjModel, genome: Genome) -> tuple[tuple[float, float], float]:
    """Center of mass at rest, seen from the root, and how far the body reaches from it."""
    data = mujoco.MjData(model)
    half = math.radians(genome.heading) / 2
    data.qpos[3:7] = [math.cos(half), 0, 0, math.sin(half)]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    x, y, _ = data.subtree_com[1]
    return (x, y), float(np.abs(corners(genome)[:, 0] - x).max())
