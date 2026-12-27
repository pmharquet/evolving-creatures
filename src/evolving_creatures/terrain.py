"""The ground on the GPU: many courses side by side."""

from collections.abc import Sequence

import torch
import warp as wp

from .contacts import Relief
from .course import BLOCK, CELL, Course
from .eyes import GroundRays
from .sim import share_stream

FAR = 1e6  # m; where walls stand when there are none


class Terrain:
    """Heights, water and grip of several courses, looked up by lane and position."""

    def __init__(self, courses: Sequence[Course]):
        share_stream()
        self.lanes = len(courses)
        self.heights = torch.stack([torch.from_numpy(c.heights) for c in courses]).cuda()
        self.water = torch.stack([torch.from_numpy(c.water) for c in courses]).cuda()
        self.grips = torch.stack([torch.from_numpy(c.grip) for c in courses]).cuda()
        self.food = torch.stack([torch.from_numpy(c.food) for c in courses]).cuda()
        self.corner, self.walls = courses[0].corner, courses[0].walls
        edges = tuple(w / 2 if w else FAR for w in self.walls)
        self.rays = GroundRays(self.heights, CELL, self.corner, self.water, edges)

    def relief(self, lane: torch.Tensor, origin: torch.Tensor) -> Relief:
        """What each world stands on, from its lane and where in it creatures are born."""
        relief = Relief()
        relief.heights = wp.from_torch(self.heights)
        relief.cell, relief.corner = CELL, wp.vec2(*self.corner)
        relief.lane = wp.from_torch(lane)
        relief.origin = wp.from_torch(origin, dtype=wp.vec3)
        return relief

    def ground(self, lane, x, y) -> torch.Tensor:
        """Bilinear height of the ground."""
        _, rows, columns = self.heights.shape
        u = ((x - self.corner[0]) / CELL).clamp(0, columns - 1 - 1e-3)
        v = ((y - self.corner[1]) / CELL).clamp(0, rows - 1 - 1e-3)
        column, row = u.long(), v.long()
        fu, fv = u - column, v - row
        flat = self.heights.view(-1)
        index = (lane * rows + row) * columns + column
        low = flat[index] * (1 - fu) + flat[index + 1] * fu
        high = flat[index + columns] * (1 - fu) + flat[index + columns + 1] * fu
        return low * (1 - fv) + high * fv

    def level(self, lane, x, y) -> torch.Tensor:
        """Height of the water surface, far below ground where there is none."""
        _, rows, columns = self.water.shape
        column = ((x - self.corner[0]) / CELL).long().clamp(0, columns - 1)
        row = ((y - self.corner[1]) / CELL).long().clamp(0, rows - 1)
        return self.water[lane, row, column]

    def grip(self, lane, x) -> torch.Tensor:
        block = (x / BLOCK).long().clamp(0, self.grips.shape[1] - 1)
        return self.grips[lane, block]

    def landing(self, x: float, reach: float) -> torch.Tensor:
        """Highest ground of each lane within `reach` meters of `x`, in the middle."""
        _, rows, columns = self.heights.shape
        places = self.corner[0] + CELL * torch.arange(columns)
        return self.heights[:, rows // 2, abs(places - x) <= reach].amax(1)
