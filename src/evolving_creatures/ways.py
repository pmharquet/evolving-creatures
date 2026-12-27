"""How a creature lives: how it moves, where it finds its food, and on how many limbs.

Evolution uses this to tell who resembles whom, see `evolution.standings`. Nothing here says that
one way is better than another.
"""

import math

import torch
import warp as wp

from .genome import Genome
from .meadow import EACH, PLACES
from .sim import DECISION_TIME, rotate

TOUCHING = 0.01  # m between a block and the ground
LIMBS = 3.0  # more or fewer that make as much difference as opposite ways of moving
QUICK = 5.0  # times per second that a block lands or lifts off, counted as 1
FEW = (
    24  # meals on the plain added to each creature's: one that finds nothing lives where it is born
)


def gap(one: dict[str, float], other: dict[str, float]) -> float:
    """How differently two creatures live: 0 when they live alike, around 1 for opposite ways."""
    return math.dist([one[name] for name in other], other.values())


def limbs(genome: Genome) -> float:
    """How many limbs a body has, as if all were as long as each other.

    A limb runs from a free end to the first block where the body forks. One much shorter than the
    others hardly counts, so a stub is no fourth leg: this is (sum of lengths)^2 / sum of squares.
    """
    length = {block.id: block.size[0] for block in genome.blocks}
    beside: dict[str, set[str]] = {name: set() for name in length}
    for block in genome.blocks[1:]:
        beside[block.id].add(block.parent)
        beside[block.parent].add(block.id)
    reach = []
    for end in (name for name, others in beside.items() if len(others) == 1):
        long, last, here = 0.0, None, end
        while len(beside[here]) < 3:
            long += length[here]
            ahead = beside[here] - {last}
            if not ahead:
                return 1.0  # no fork from one end to the other
            last, here = here, ahead.pop()
        reach.append(long)
    return sum(reach) ** 2 / sum(x * x for x in reach) if reach else 1.0


class Observer:
    """Follows the creatures of a world through one life."""

    def __init__(self, env):
        self.env, model = env, env.model
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] > 0]
        self.geoms = torch.tensor(geoms, device="cuda")
        self.half = torch.tensor(model.geom_size[geoms], dtype=torch.float32, device="cuda")
        mass = torch.tensor(model.body_mass[model.geom_bodyid[geoms]], dtype=torch.float32)
        self.share = (mass / mass.sum()).cuda()[:, None]
        self.place = wp.to_torch(env.sim.data.geom_xpos)
        self.turn = wp.to_torch(env.sim.data.geom_xquat)
        self.back = torch.tensor([1.0, -1.0, -1.0, -1.0], device="cuda")
        self.above = torch.tensor([0.0, 0.0, 1.0], device="cuda").expand(len(geoms), 3)
        self.touching = torch.zeros(env.worlds, len(geoms), dtype=torch.bool, device="cuda")
        self.lived, self.ground, self.height, self.steps = torch.zeros(4, env.worlds, device="cuda")
        self.posture = torch.zeros(env.worlds, 3, device="cuda")
        self.eaten = torch.zeros_like(env.eaten) if hasattr(env, "eaten") else None

    def watch(self, alive: torch.Tensor) -> None:
        """Look at the creatures that are still alive, after each decision."""
        env, living = self.env, alive.float()
        turn = self.turn[:, self.geoms].nan_to_num()
        place = self.place[:, self.geoms].nan_to_num() + env.origin[:, None]
        up = rotate(turn * self.back, self.above.expand(env.worlds, -1, -1))
        corner = place + rotate(turn, -torch.sign(up) * self.half)  # the lowest of each block
        touching = corner[..., 2] - self._ground(corner) < TOUCHING
        center = (place * self.share).sum(1)
        away = ((place - center[:, None])[..., :2].square().sum(2) * self.share[:, 0]).sum(1)
        height = (center[:, 2] - self._ground(center[:, None])[:, 0]).clamp(min=0)

        self.lived += living
        self.ground += living * touching.float().mean(1)
        self.height += living * height / (height.square() + away).sqrt().clamp(min=1e-3)
        self.steps += living * (touching != self.touching).float().mean(1)
        self.posture += living[:, None] * up[:, 0]
        self.touching = touching
        if self.eaten is not None:
            self.eaten = torch.where(alive[:, None], env.eaten, self.eaten)

    def _ground(self, places: torch.Tensor) -> torch.Tensor:
        if self.env.terrain is None:
            return torch.zeros_like(places[..., 0])
        return self.env.terrain.ground(self.env.lane[:, None], places[..., 0], places[..., 1])

    def way(self) -> dict[str, float]:
        """Each number goes from 0 to 1, and none depends on how well the creature does."""
        lived = self.lived.clamp(min=1)
        found = {
            "on the ground": self.ground / lived,  # share of its blocks that touch it
            "upright": self.height / lived,  # 0 when lying flat, 1 when standing like a pole
            "quick": self.steps / lived / DECISION_TIME / QUICK,
            "rolling": 1 - (self.posture / lived[:, None]).norm(dim=1),  # 0 when it keeps its side
        }
        way = {name: value.mean().item() for name, value in found.items()}
        if self.eaten is not None:
            meals = (self.eaten > 0).view(-1, len(PLACES), EACH).sum((0, 2)).float()
            meals[PLACES.index("plain")] += FEW
            way |= dict(zip(PLACES, (meals / meals.sum()).tolist(), strict=True))
        return {name: round(value, 4) for name, value in way.items()}
