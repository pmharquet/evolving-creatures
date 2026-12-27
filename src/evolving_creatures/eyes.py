"""Eye rays against the ground and the water, computed once per decision.

MuJoCo Warp's own rangefinder tests every heightfield cell in the rectangle a ray
crosses, at every physics step. On relief that took ten times longer than the physics.
"""

import math

import torch
import warp as wp

RAYS, FAN = 8, 90.0  # per eye, and the angle they cover in degrees
SPACING = math.radians(FAN / (RAYS - 1))
TALL = math.radians(45.0)  # food is seen this far above and below the fan
LOOKS = 16  # places where the ground may hide a piece of food, on the way to it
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
        walls: tuple[float, float] = (1e6, 1e6),
    ):
        """`corner` is the (x, y) of the first cell, `water` the level, laid out like heights.

        Walls stand on both sides, at these distances along x and along y.
        """
        wp.init()
        if water is None:
            water = torch.full_like(heights, -1e6)
        self.heights = wp.from_torch(heights.contiguous())
        self.water = wp.from_torch(water.contiguous())
        self.cell, self.corner, self.walls = cell, wp.vec2(*corner), wp.vec2(*walls)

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
                self.walls,
                wp.from_torch(lane),
                wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                wp.from_torch(direction.contiguous(), dtype=wp.vec3),
            ],
            outputs=[wp.from_torch(distance), wp.from_torch(wet)],
            device=self.heights.device,
        )
        return distance, wet

    def spot(
        self,
        origin: torch.Tensor,
        direction: torch.Tensor,
        lane: torch.Tensor,
        food: torch.Tensor,
        eaten: torch.Tensor,
    ) -> torch.Tensor:
        """How close the nearest food is around each ray, from 0 out of `RANGE` to 1 when touched.

        `origin` is (world, eye, 3), `direction` (world, eye, ray, 3). `food` gives the place of
        each (world, piece), and `eaten` which are gone. An eye tells on which side food is, not
        how high.
        """
        seen = torch.zeros(direction.shape[:-1], device=origin.device)
        wp.launch(
            _spot,
            dim=origin.shape[:-1],
            inputs=[
                self.heights,
                self.cell,
                self.corner,
                wp.from_torch(lane),
                wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                wp.from_torch(direction.contiguous(), dtype=wp.vec3),
                wp.from_torch(food.contiguous(), dtype=wp.vec3),
                wp.from_torch(eaten),
            ],
            outputs=[wp.from_torch(seen)],
            device=self.heights.device,
        )
        return seen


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
    water: wp.array3d(dtype=float),
    cell: float,
    corner: wp.vec2,
    walls: wp.vec2,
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
    for axis in range(2):
        if wp.abs(direction[axis]) > 1e-6:
            wall = wp.sign(direction[axis]) * walls[axis]
            reach = wp.min(reach, wp.max((wall - origin[axis]) / direction[axis], 0.0))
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
        row, column = int(v), int(u)
        level = water[
            lane, wp.clamp(row, 0, water.shape[1] - 1), wp.clamp(column, 0, water.shape[2] - 1)
        ]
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


@wp.func
def _hidden(
    heights: wp.array3d(dtype=float),
    cell: float,
    corner: wp.vec2,
    lane: int,
    eye: wp.vec3,
    way: wp.vec3,
) -> bool:
    """Whether the ground stands between an eye and what lies at the end of `way`."""
    for i in range(1, LOOKS):
        point = eye + float(i) / float(LOOKS) * way
        u, v = (point[0] - corner[0]) / cell, (point[1] - corner[1]) / cell
        if _height(heights, lane, u, v) > point[2]:
            return True
    return False


@wp.kernel(enable_backward=False)
def _spot(
    heights: wp.array3d(dtype=float),
    cell: float,
    corner: wp.vec2,
    lanes: wp.array(dtype=int),
    origins: wp.array2d(dtype=wp.vec3),
    directions: wp.array3d(dtype=wp.vec3),
    food: wp.array2d(dtype=wp.vec3),
    eaten: wp.array2d(dtype=int),
    seen: wp.array3d(dtype=float),
):
    world, eye = wp.tid()
    origin = origins[world, eye]
    first, last = directions[world, eye, 0], directions[world, eye, RAYS - 1]
    ahead, across = wp.normalize(first + last), wp.normalize(last - first)
    up = wp.cross(ahead, across)
    for i in range(food.shape[1]):
        way = food[world, i] - origin
        distance = wp.length(way)
        if eaten[world, i] > 0 or distance >= RANGE:
            continue
        side = wp.atan2(wp.dot(way, across), wp.dot(way, ahead))
        ray = int(wp.floor(side / SPACING + 0.5 * float(RAYS)))
        if ray < 0 or ray >= RAYS or wp.abs(wp.dot(way, up)) > distance * wp.sin(TALL):
            continue
        close = 1.0 - distance / RANGE
        if close <= seen[world, eye, ray]:
            continue
        if not _hidden(heights, cell, corner, lanes[world], origin, way):
            seen[world, eye, ray] = close
