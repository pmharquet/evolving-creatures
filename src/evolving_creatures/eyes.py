"""Eye rays against the ground, computed once per decision.

MuJoCo Warp's own rangefinder tests every heightfield cell in the rectangle a ray
crosses, at every physics step. On relief that took ten times longer than the physics.
"""

import torch

RANGE = 5.0
SAMPLES = 64


class GroundRays:
    """Distance from each eye to a square heightfield centered on the origin."""

    def __init__(self, heights: torch.Tensor, half_size: float):
        self.heights = heights  # (rows along y, columns along x), in meters
        self.half_size = half_size
        self.cell = 2 * half_size / (heights.shape[0] - 1)
        self.steps = torch.linspace(0, RANGE, SAMPLES, device=heights.device)

    def height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Bilinear ground height, held constant past the edges."""
        last = self.heights.shape[0] - 1
        u = ((x + self.half_size) / self.cell).clamp(0, last - 1e-3)
        v = ((y + self.half_size) / self.cell).clamp(0, last - 1e-3)
        col, row = u.long(), v.long()
        fu, fv = u - col, v - row
        flat, index = self.heights.view(-1), row * (last + 1) + col
        low = flat[index] * (1 - fu) + flat[index + 1] * fu
        high = flat[index + last + 1] * (1 - fu) + flat[index + last + 2] * fu
        return low * (1 - fv) + high * fv

    def cast(self, origin: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """Distance along each (..., 3) ray, or `RANGE` when nothing is closer."""
        points = origin[..., None, :] + self.steps[:, None] * direction[..., None, :]
        gap = points[..., 2] - self.height(points[..., 0], points[..., 1])
        below = gap <= 0
        hit = below.any(-1)
        after = below.int().argmax(-1).clamp(min=1)
        gap_after = gap.gather(-1, after[..., None]).squeeze(-1)
        gap_before = gap.gather(-1, after[..., None] - 1).squeeze(-1)
        fraction = (gap_before / (gap_before - gap_after).clamp(min=1e-6)).clamp(0, 1)
        distance = (after - 1 + fraction) * (RANGE / (SAMPLES - 1))
        return torch.where(hit, distance, RANGE)
