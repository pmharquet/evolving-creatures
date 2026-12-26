"""Water without fluid simulation: buoyancy and drag on each piece of the body.

Nothing is a fin: a flat block pushes water with its wide faces and slips along the others.
Added to MuJoCo Warp as one more kernel, run before every physics step.
"""

import math
from dataclasses import dataclass
from itertools import product

import mujoco
import warp as wp

from .anatomy import surface
from .genome import DENSITY, Genome

# Flesh weighs as much as the water it displaces: only muscles pull a body down.
WATER = DENSITY  # kg/m3
CUTS = (4, 2, 2)  # pieces of a block along its length, width and height
DRAG = 1.2  # of a face pushed straight through water


@wp.struct
class Piece:
    body: int
    position: wp.vec3  # in the frame of its block
    volume: float
    faces: wp.vec3  # its share of the block's faces across each axis


@dataclass
class Lanes:
    """Which water lies under each world."""

    level: wp.array  # (lane, row, column), in the course's frame
    lane: wp.array  # by world
    origin: wp.array  # by world: where it was born, in the course's frame
    corner: wp.vec2  # x and y of the first cell
    cell: float


def pieces(genome: Genome, model: mujoco.MjModel) -> wp.array:
    found = []
    for block in genome.blocks:
        volume = math.prod(block.size)
        for cell in product(*map(range, CUTS)):
            piece = Piece()
            piece.body = model.body(block.id).id
            at = [(2 * i + 1) / n - 1 for i, n in zip(cell, CUTS, strict=True)]
            piece.position = wp.vec3(*surface(block, at))
            piece.volume = volume / math.prod(CUTS)
            piece.faces = wp.vec3(*(volume / size / math.prod(CUTS) for size in block.size))
            found.append(piece)
    return wp.array(found, dtype=Piece, device="cuda:0")


@wp.kernel
def push(
    pieces: wp.array(dtype=Piece),
    level: wp.array3d(dtype=float),
    lane: wp.array(dtype=int),
    origin: wp.array(dtype=wp.vec3),
    corner: wp.vec2,
    cell: float,
    gravity: float,
    xpos: wp.array2d(dtype=wp.vec3),
    xquat: wp.array2d(dtype=wp.quat),
    xipos: wp.array2d(dtype=wp.vec3),
    subtree_com: wp.array2d(dtype=wp.vec3),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    xfrc: wp.array2d(dtype=wp.spatial_vector),
):
    world, i = wp.tid()
    piece = pieces[i]
    body = piece.body
    q = xquat[world, body]  # stored w first
    turn = wp.quat(q[1], q[2], q[3], q[0])
    point = xpos[world, body] + wp.quat_rotate(turn, piece.position)

    place = point + origin[world]
    row = wp.clamp(int((place[1] - corner[1]) / cell), 0, level.shape[1] - 1)
    column = wp.clamp(int((place[0] - corner[0]) / cell), 0, level.shape[2] - 1)
    depth = level[lane[world], row, column] - place[2]
    # From dry to submerged over its own size, whichever way it is turned.
    wet = wp.clamp(0.5 + depth / wp.cbrt(piece.volume), 0.0, 1.0)
    if wet <= 0.0:
        return

    # Bodies of one creature share a reference point: the center of mass of the whole.
    spatial = cvel[world, body]
    velocity = wp.spatial_bottom(spatial) + wp.cross(
        wp.spatial_top(spatial), point - subtree_com[world, 1]
    )
    flow = wp.quat_rotate_inv(turn, velocity)
    # Each pair of faces resists on its own.
    drag = wp.cw_mul(piece.faces, wp.cw_mul(flow, wp.abs(flow)))
    lift = wp.vec3(0.0, 0.0, gravity * piece.volume)
    force = wet * WATER * (lift - 0.5 * DRAG * wp.quat_rotate(turn, drag))
    torque = wp.cross(point - xipos[world, body], force)
    wp.atomic_add(xfrc, world, body, wp.spatial_vector(force, torque))


def launch(shapes: wp.array, lanes: Lanes, data) -> None:
    data.xfrc_applied.zero_()
    wp.launch(
        push,
        dim=(data.nworld, shapes.shape[0]),
        inputs=[
            shapes, lanes.level, lanes.lane, lanes.origin, lanes.corner, lanes.cell, 9.81,
            data.xpos, data.xquat, data.xipos, data.subtree_com, data.cvel,
        ],
        outputs=[data.xfrc_applied],
    )  # fmt: skip
