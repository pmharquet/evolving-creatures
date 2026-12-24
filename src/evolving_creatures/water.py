"""Water without fluid simulation: buoyancy and drag on each piece of the body.

Added to MuJoCo Warp as one more kernel, run before every physics step.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import warp as wp

from .body import locate
from .genome import DENSITY, Fin, Float, Genome

# Creatures weigh 0.14 kg per liter, so real water would throw them out like corks. This one
# is a little lighter than bare segments: without a float, bodies slowly sink.
WATER = 0.9 * DENSITY  # kg/m3
PIECES = 4  # per segment
CROSS_DRAG, SKIN_DRAG, PLATE_DRAG = 1.2, 0.05, 2.0
FIN_AREA = 0.03  # m2
FLOAT_LIFT = 0.5  # kg carried by a float


@wp.struct
class Piece:
    body: int
    position: wp.vec3  # in the frame of its segment
    axis: wp.vec3
    normal: wp.vec3  # of the fin, if it is one
    volume: float
    half_height: float  # to go smoothly from dry to submerged
    area: float  # facing the flow, across the axis
    plate: float  # fin area


@dataclass
class Lanes:
    """Which water lies under each world."""

    level: wp.array  # (lane, column), in the course's frame
    lane: wp.array  # by world
    origin: wp.array  # by world: where it was born, in the course's frame
    first: float  # x of the first column
    cell: float


def pieces(genome: Genome, model: mujoco.MjModel) -> wp.array:
    found, by_id = [], {s.id: s for s in genome.segments}
    for s in genome.segments:
        volume = math.pi * s.radius**2 * (s.length + 4 / 3 * s.radius)
        for i in range(PIECES):
            piece = Piece()
            piece.body = model.body(s.id).id
            piece.position = wp.vec3((i + 0.5) / PIECES * s.length, 0.0, 0.0)
            piece.axis = wp.vec3(1.0, 0.0, 0.0)
            piece.volume, piece.half_height = volume / PIECES, s.radius
            piece.area = 2 * s.radius * s.length / PIECES
            found.append(piece)
    for organ in genome.organs:
        if not isinstance(organ, Fin | Float):
            continue
        segment = by_id[organ.on.segment]
        point = locate(segment, organ.on)
        piece = Piece()
        piece.body = model.body(segment.id).id
        piece.position = wp.vec3(*point)
        piece.axis = wp.vec3(1.0, 0.0, 0.0)
        piece.half_height = 0.05
        if isinstance(organ, Float):
            piece.volume = FLOAT_LIFT / WATER
        else:
            # A blade along the segment, standing out from it.
            outward = np.array([0, *point[1:]]) / segment.radius
            piece.normal = wp.vec3(*np.cross([1.0, 0, 0], outward))
            piece.plate = FIN_AREA
        found.append(piece)
    return wp.array(found, dtype=Piece, device="cuda:0")


@wp.kernel
def push(
    pieces: wp.array(dtype=Piece),
    level: wp.array2d(dtype=float),
    lane: wp.array(dtype=int),
    origin: wp.array(dtype=wp.vec3),
    first: float,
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
    column = wp.clamp(int((place[0] - first) / cell), 0, level.shape[1] - 1)
    depth = level[lane[world], column] - place[2]
    wet = wp.clamp(0.5 + depth / (2.0 * piece.half_height), 0.0, 1.0)
    if wet <= 0.0:
        return

    # Bodies of one creature share a reference point: the center of mass of the whole.
    spatial = cvel[world, body]
    velocity = wp.spatial_bottom(spatial) + wp.cross(
        wp.spatial_top(spatial), point - subtree_com[world, 1]
    )
    axis = wp.quat_rotate(turn, piece.axis)
    along = wp.dot(velocity, axis) * axis
    across = velocity - along
    normal = wp.quat_rotate(turn, piece.normal)
    through = wp.dot(velocity, normal)
    drag = (
        piece.area
        * (CROSS_DRAG * wp.length(across) * across + SKIN_DRAG * wp.length(along) * along)
        + PLATE_DRAG * piece.plate * wp.abs(through) * through * normal
    )
    force = wet * WATER * (wp.vec3(0.0, 0.0, gravity * piece.volume) - 0.5 * drag)
    torque = wp.cross(point - xipos[world, body], force)
    wp.atomic_add(xfrc, world, body, wp.spatial_vector(force, torque))


def launch(shapes: wp.array, lanes: Lanes, data) -> None:
    data.xfrc_applied.zero_()
    wp.launch(
        push,
        dim=(data.nworld, shapes.shape[0]),
        inputs=[
            shapes, lanes.level, lanes.lane, lanes.origin, lanes.first, lanes.cell, 9.81,
            data.xpos, data.xquat, data.xipos, data.subtree_com, data.cvel,
        ],
        outputs=[data.xfrc_applied],
    )  # fmt: skip
