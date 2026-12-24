"""Eye rays against the ground and the water, computed once per decision.

MuJoCo Warp's own rangefinder tests every heightfield cell in the rectangle a ray
crosses, at every physics step. On relief that took ten times longer than the physics.
"""

import torch
import warp as wp

RAYS, FAN = 8, 90.0  # per eye, and the angle they cover in degrees
RANGE = 5.0
SAMPLES = 64  # tested along each ray


class GroundRays:
    """What rays meet first over fields laid out as (lane, rows along y, columns along x)."""

    def __init__(
        self,
        heights: torch.Tensor,
        cell: float,
        corner: tuple[float, float],
        water: torch.Tensor | None = None,
        wall: float = 1e6,
    ):
        """`corner` is the (x, y) of the first cell, `water` the level by lane and column.

        Two walls stand at y = -wall and y = wall.
        """
        wp.init()
        if water is None:
            water = torch.full_like(heights[:, 0], -1e6)
        self.heights = wp.from_torch(heights.contiguous())
        self.water = wp.from_torch(water.contiguous())
        self.cell, self.corner, self.wall = cell, wp.vec2(*corner), wall

    def cast(
        self, origin: torch.Tensor, direction: torch.Tensor, lane: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance along each (world, ray, 3) ray, and whether it ends on water.

        The distance is `RANGE` when nothing is closer. Eyes under water see through it.
        """
        if lane is None:
            lane = torch.zeros(len(origin), dtype=torch.int32, device=origin.device)
        distance = torch.empty(origin.shape[:-1], device=origin.device)
        wet = torch.empty_like(distance)
        wp.launch(
            _cast,
            dim=distance.shape,
            inputs=[
                self.heights,
                self.water,
                self.cell,
                self.corner,
                self.wall,
                wp.from_torch(lane),
                wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                wp.from_torch(direction.contiguous(), dtype=wp.vec3),
            ],
            outputs=[wp.from_torch(distance), wp.from_torch(wet)],
            device=self.heights.device,
        )
        return distance, wet


@wp.func
def _height(heights: wp.array3d(dtype=float), lane: int, u: float, v: float) -> float:
    """Bilinear ground height at a (column, row), held constant past the edges."""
    x = wp.clamp(u, 0.0, float(heights.shape[2] - 1) - 1e-3)
    y = wp.clamp(v, 0.0, float(heights.shape[1] - 1) - 1e-3)
    c, r = int(x), int(y)
    fx, fy = x - float(c), y - float(r)
    low = heights[lane, r, c] * (1.0 - fx) + heights[lane, r, c + 1] * fx
    high = heights[lane, r + 1, c] * (1.0 - fx) + heights[lane, r + 1, c + 1] * fx
    return low * (1.0 - fy) + high * fy


@wp.kernel(enable_backward=False)
def _cast(
    heights: wp.array3d(dtype=float),
    water: wp.array2d(dtype=float),
    cell: float,
    corner: wp.vec2,
    wall: float,
    lanes: wp.array(dtype=int),
    origins: wp.array2d(dtype=wp.vec3),
    directions: wp.array2d(dtype=wp.vec3),
    distance: wp.array2d(dtype=float),
    wet: wp.array2d(dtype=float),
):
    world, ray = wp.tid()
    lane = lanes[world]
    origin, direction = origins[world, ray], directions[world, ray]
    reach, step = RANGE, RANGE / float(SAMPLES - 1)
    if wp.abs(direction[1]) > 1e-6:
        reach = wp.min(
            reach, wp.max((wp.sign(direction[1]) * wall - origin[1]) / direction[1], 0.0)
        )
    # Warp only lets a loop change variables declared with an explicit type.
    found, on_water = wp.float32(reach), wp.float32(0.0)
    before, dived = wp.float32(0.0), wp.bool(False)
    for i in range(SAMPLES):
        along = float(i) * step
        if along > reach + step:
            break
        point = origin + along * direction
        u, v = (point[0] - corner[0]) / cell, (point[1] - corner[1]) / cell
        ground = _height(heights, lane, u, v)
        level = water[lane, wp.clamp(int(u), 0, water.shape[1] - 1)]
        if i == 0:
            dived = point[2] < level
        flooded = level > ground and not dived
        gap = point[2] - wp.where(flooded, level, ground)
        if gap <= 0.0:
            if i == 0:
                hit = 0.0
            else:
                hit = along - step * wp.clamp(gap / wp.min(gap - before, -1e-6), 0.0, 1.0)
            if hit <= reach:
                found = hit
                on_water = wp.where(flooded, 1.0, 0.0)
            break
        before = gap
    distance[world, ray] = found
    wet[world, ray] = on_water
