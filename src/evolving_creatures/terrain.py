"""The ground on the GPU: many courses side by side."""

from collections.abc import Sequence

import torch
import warp as wp

from .contacts import Relief
from .course import BEHIND, BLOCK, CELL, COLUMNS, CORRIDOR, ROWS, Course, X
from .eyes import GroundRays
from .sim import share_stream


class Terrain:
    """Heights, water and grip of several courses, looked up by lane and position."""

    def __init__(self, courses: Sequence[Course]):
        share_stream()
        self.lanes = len(courses)
        self.heights = torch.stack([torch.from_numpy(c.heights) for c in courses]).cuda()
        self.water = torch.stack([torch.from_numpy(c.water) for c in courses]).cuda()
        self.grips = torch.stack([torch.from_numpy(c.grip) for c in courses]).cuda()
        self.corner = (-BEHIND, -(ROWS - 1) / 2 * CELL)
        self.rays = GroundRays(self.heights, CELL, self.corner, self.water, CORRIDOR / 2)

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
        u = ((x + BEHIND) / CELL).clamp(0, COLUMNS - 1 - 1e-3)
        v = (y / CELL + (ROWS - 1) / 2).clamp(0, ROWS - 1 - 1e-3)
        column, row = u.long(), v.long()
        fu, fv = u - column, v - row
        flat = self.heights.view(-1)
        index = (lane * ROWS + row) * COLUMNS + column
        low = flat[index] * (1 - fu) + flat[index + 1] * fu
        high = flat[index + COLUMNS] * (1 - fu) + flat[index + COLUMNS + 1] * fu
        return low * (1 - fv) + high * fv

    def level(self, lane, x) -> torch.Tensor:
        """Height of the water surface, far below ground where there is none."""
        column = ((x + BEHIND) / CELL).long().clamp(0, COLUMNS - 1)
        return self.water[lane, column]

    def grip(self, lane, x) -> torch.Tensor:
        block = (x / BLOCK).long().clamp(0, self.grips.shape[1] - 1)
        return self.grips[lane, block]

    def landing(self, x: float, reach: float) -> torch.Tensor:
        """Highest ground of each lane within `reach` meters of `x`, in the middle."""
        near = self.heights[:, ROWS // 2, abs(torch.from_numpy(X) - x) <= reach]
        return near.amax(1)
