"""How a creature lives, how it moves and where it finds its food, and which bodies are related.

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
QUICK = 5.0  # times per second that a block lands or lifts off, counted as 1
FEW = (
    24  # meals on the plain added to each creature's: one that finds nothing lives where it is born
)


def gap(one: dict[str, float], other: dict[str, float]) -> float:
    """How differently two creatures live: 0 when they live alike, around 1 for opposite ways."""
    return math.dist([one[name] for name in other], other.values())


def apart(one: Genome, other: Genome) -> float:
    """How little two bodies have in common: 0 for twins, 1 when none of their blocks are related.

    Blocks keep their id from parent to child, which tells them apart like the numbered genes of
    Stanley and Miikkulainen, 2002, https://doi.org/10.1162/106365602320169811. Each block counts
    by its length, so that a stub does not make another skeleton.
    """
    here, there = ({block.id: block.size[0] for block in body.blocks} for body in (one, other))
    lengths = [(here.get(name, 0.0), there.get(name, 0.0)) for name in here.keys() | there.keys()]
    return 1 - sum(map(min, lengths)) / sum(map(max, lengths))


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
