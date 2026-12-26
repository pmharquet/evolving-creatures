"""A creature in a meadow: it lives on the food it finds.

Any block that touches a piece of food eats it: a body needs no mouth. One piece holds the same
energy for all, so it feeds a light creature for longer than a heavy one.

A creature that cannot steer yet gains nothing by walking, and forgets how to. So lessons get harder
as it learns: in training, newborns first face the nearest food, then look further and further away
from it. They are always judged facing anywhere.
"""

import math

import torch
import warp as wp

from .contacts import Box, boxes
from .env import World
from .eyes import RANGE, RAYS
from .meadow import FOOD_RADIUS
from .sim import DECISION_TIME
from .terrain import FAR, Terrain

MEAL = 1000.0  # J in one piece of food: some 12 s of walking
HUNGER = 0.5  # share of its reserve that a creature is born with
APPETITE = 0.5  # m; training values a meal like this much progress towards food
FIRST_LESSON = math.radians(10)  # how far from the nearest food newborns look at first, at most
PACE = 2.0  # half turns gained if every creature finds food once, and lost if none does
AROUND = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))  # m; seen by the critic


class Foraging(World):
    """Creatures are born in the middle of a meadow, half full."""

    def __init__(self, genome, worlds: int, seed: int, *args, terrain: Terrain, **options):
        lane = torch.arange(worlds, device="cuda") % terrain.lanes
        self.food = terrain.food[lane]  # (world, piece, 3)
        self.eaten = torch.zeros(self.food.shape[:2], dtype=torch.int32, device="cuda")
        self.meals = torch.zeros(worlds, device="cuda")
        self._bites = torch.zeros(worlds, dtype=torch.int32, device="cuda")
        self._gap = torch.zeros(worlds, device="cuda")
        nearest = self.food[..., :2].norm(dim=2).argmin(dim=1)
        x, y, _ = self.food[torch.arange(worlds, device="cuda"), nearest].unbind(1)
        self._bearing = torch.atan2(y, x)
        learning = not options.get("patient", True)
        self.spread = torch.tensor(FIRST_LESSON if learning else math.pi, device="cuda")
        super().__init__(genome, worlds, seed, *args, terrain=terrain, **options)
        self.boxes, self._around = boxes(self.model), torch.tensor(AROUND, device="cuda")
        self.first_energy = HUNGER * self.capacity
        self.energy.fill_(self.first_energy)

    def _starts(self) -> list[float]:
        return [0.0]

    def _facing(self, luck: torch.Tensor) -> torch.Tensor:
        return self._bearing + 2 * self.spread * luck

    # Senses

    def _place_senses(self) -> None:
        super()._place_senses()
        for eye in self._eyes:
            self.sense_names += [f"{eye.id}.food.{k}" for k in range(RAYS)]

    def _outer_senses(self) -> list[torch.Tensor]:
        found = super()._outer_senses()
        if self._eyes:
            seen = self.look_for_food().flatten(1)
            found.append(torch.where(self._fresh[:, None], 0.0, seen))
        return found

    def look_for_food(self) -> torch.Tensor:
        """How close the nearest food is in the direction of each (world, eye, ray): 1 when
        touched, 0 when there is none in sight."""
        origin, rays = self._gaze()
        return self.terrain.rays.spot(origin[:, :, 0], rays, self.lane, self.food, self.eaten)

    def view(self) -> tuple[torch.Tensor, torch.Tensor]:
        (distance, what), close = super().view(), self.look_for_food()
        found = close > 0
        return torch.where(found, RANGE * (1 - close), distance), torch.where(found, 2.0, what)

    def _surroundings(self) -> torch.Tensor:
        """What the critic knows: ground and water around, and the way to the nearest food."""
        place, t = self._place(), self.terrain
        spots, lane = place[:, None, :2] + self._around, self.lane[:, None]
        x, y = spots[..., 0], spots[..., 1]
        ground = t.ground(lane, x, y) - place[:, 2:]
        depth = (t.level(lane, x[:, :1], y[:, :1]) - place[:, 2:]).clamp(-1, 1)
        way, gap = self._nearest_food()
        return torch.cat([ground, depth, way / (1 + gap[:, None]), gap[:, None]], dim=1)

    def _surrounding_names(self) -> list[str]:
        return [f"meadow.{i}" for i in range(len(AROUND) + 5)]

    def _nearest_food(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The way to the closest piece that is left, and how far it is."""
        ways = self.food - self._place()[:, None]
        gaps = torch.where(self.eaten > 0, FAR, ways.norm(dim=2))
        gap, which = gaps.min(dim=1)
        way = ways.gather(1, which[:, None, None].expand(-1, 1, 3))[:, 0]
        return way, gap

    # Life

    def _advance(self) -> torch.Tensor:
        """Meters gained since birth towards the nearest food, whichever it was at the time."""
        gap = self._nearest_food()[1]
        closer = torch.where(self._fresh, 0.0, self._gap - gap)
        self._gap = gap
        return self.distance + closer

    def _feed(self) -> torch.Tensor:
        s = self.sim
        self._bites.zero_()
        wp.launch(
            _eat,
            dim=self.eaten.shape,
            inputs=[
                self.boxes,
                s.data.geom_xpos,
                s.data.geom_xquat,
                wp.from_torch(self.origin, dtype=wp.vec3),
                wp.from_torch(self.food, dtype=wp.vec3),
                FOOD_RADIUS,
            ],
            outputs=[wp.from_torch(self.eaten), wp.from_torch(self._bites)],
            device="cuda:0",
        )
        self.meals += self._bites
        # A full creature leaves what it cannot store.
        self.energy = (self.energy + MEAL * self._bites).clamp(max=self.capacity)
        # The next food is farther than the one just eaten: that is no step back.
        self._gap = self._nearest_food()[1]
        return self._bites * (APPETITE / DECISION_TIME)

    @property
    def result(self) -> torch.Tensor:
        """Meals, not meters: what counts is to live from this place."""
        return self.meals

    @property
    def whereabouts(self) -> torch.Tensor:
        return self._place()[:, :2]

    def moved(self, since: torch.Tensor) -> torch.Tensor:
        """In any direction: food is all around."""
        return (self.whereabouts - since).norm(dim=1)

    def restart(self, done: torch.Tensor) -> None:
        if not self.patient:
            self._adapt(done)
        super().restart(done)
        self.eaten.masked_fill_(done[:, None], 0)
        self.meals.masked_fill_(done, 0.0)

    def _adapt(self, done: torch.Tensor) -> None:
        """A harder lesson for each life that found food, an easier one for each that did not."""
        found = torch.where(self.meals > 0, 1.0, -1.0) * done
        wider = self.spread + PACE * math.pi * found.mean()
        self.spread = wider.clamp(FIRST_LESSON, math.pi)


@wp.kernel(enable_backward=False)
def _eat(
    boxes: wp.array(dtype=Box),
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat),
    origin: wp.array(dtype=wp.vec3),
    food: wp.array2d(dtype=wp.vec3),
    radius: float,
    eaten: wp.array2d(dtype=int),
    bites: wp.array(dtype=int),
):
    world, piece = wp.tid()
    if eaten[world, piece] > 0:
        return
    place = food[world, piece] - origin[world]
    for i in range(boxes.shape[0]):
        box = boxes[i]
        q = geom_xquat[world, box.geom]  # stored w first
        turn = wp.quat(q[1], q[2], q[3], q[0])
        inside = wp.quat_rotate_inv(turn, place - geom_xpos[world, box.geom])
        out = wp.vec3(
            wp.max(wp.abs(inside[0]) - box.half[0], 0.0),
            wp.max(wp.abs(inside[1]) - box.half[1], 0.0),
            wp.max(wp.abs(inside[2]) - box.half[2], 0.0),
        )
        if wp.length(out) <= radius:
            eaten[world, piece] = 1
            wp.atomic_add(bites, world, 1)
            return
