"""Where everything sits in a block: joints on its surface, bones inside, muscles along them.

Positions are in meters, in the frame of the block: x runs along its length, from its joint.
"""

import math
from collections.abc import Iterator

import numpy as np

from .eyes import FAN, RAYS
from .genome import Block, Eye, Genome, Muscle, Vector

GAP = 0.01  # m between a joint and the block it holds
SKIN = 0.006  # m; muscles stay at least this deep in the flesh
LEVER = 0.055  # m; muscles never pass further than this from a joint


def middle(block: Block) -> np.ndarray:
    return np.array([GAP + block.size[0] / 2, 0, 0])


def surface(block: Block, at: Vector) -> np.ndarray:
    """A place given from -1 to 1 along each size."""
    return middle(block) + np.array(at) * block.size / 2


def outward(at: Vector) -> np.ndarray:
    """Away from the face that holds this place."""
    face = int(np.argmax(np.abs(at)))
    return np.sign(at[face]) * np.eye(3)[face]


def bones(genome: Genome) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Straight pieces of bone: one along each block, then one towards each joint it carries."""
    for block in genome.blocks:
        inset = _inset(block)
        start = np.zeros(3) if block.joint else np.array([GAP + inset, 0, 0])
        yield block.id, start, np.array([GAP + block.size[0] - inset, 0, 0])
        for child in genome.blocks:
            if child.parent == block.id:
                joint = surface(block, child.joint.at)
                yield block.id, _branch(block, joint), joint


def path(genome: Genome, muscle: Muscle) -> tuple[tuple[str, np.ndarray], ...]:
    """The four points a muscle goes through: two in the parent, then two in the block.

    It leaves the parent's bone, passes beside the joint, and ends on the block's bone.
    """
    blocks = {b.id: b for b in genome.blocks}
    block = blocks[muscle.block]
    parent = blocks[block.parent]
    joint, turn = surface(parent, block.joint.at), rest_turn(block)
    side = math.radians(muscle.side)
    beside = np.array([0, math.cos(side), math.sin(side)])
    above = turn @ beside  # the same way, seen from the parent
    lever = _lever(block, parent, beside, above)
    near = min(0.35 * lever, 0.016)  # beside the bone rather than in it

    along = joint[0] > middle(parent)[0]  # the far end of the parent is the one without the joint
    share = 1 - muscle.start if along else muscle.start
    start = np.array([GAP + share * parent.size[0], 0, 0]) + near * above
    end = np.array([GAP + muscle.end * block.size[0], 0, 0]) + near * beside
    return (
        (parent.id, _inside(parent, start)),
        (parent.id, _inside(parent, joint + 0.9 * lever * above)),
        (block.id, _inside(block, np.array([GAP + _inset(block), 0, 0]) + lever * beside)),
        (block.id, _inside(block, end)),
    )


def lever(genome: Genome, muscle: Muscle) -> float:
    """How far from its joint a muscle passes, in meters."""
    blocks = {b.id: b for b in genome.blocks}
    block = blocks[muscle.block]
    side = math.radians(muscle.side)
    beside = np.array([0, math.cos(side), math.sin(side)])
    return _lever(block, blocks[block.parent], beside, rest_turn(block) @ beside)


def _lever(block: Block, parent: Block, beside: np.ndarray, above: np.ndarray) -> float:
    return min(0.62 * _thickness(block, beside), 0.9 * _thickness(parent, above), LEVER)


def _thickness(block: Block, way: np.ndarray) -> float:
    """From the bone to the skin, across the block."""
    shares = np.abs(way[1:]) / block.size[1:]
    return 0.5 / max(shares.max(), 1e-3)


def _inset(block: Block) -> float:
    return min(0.2 * block.size[0], 0.04)


def _branch(block: Block, joint: np.ndarray) -> np.ndarray:
    """Where a bone leaves the main one to reach a joint."""
    inset = _inset(block)
    return np.array([np.clip(joint[0], GAP + inset, GAP + block.size[0] - inset), 0, 0])


def _inside(block: Block, point: np.ndarray) -> np.ndarray:
    room = np.array(block.size) / 2
    room = room - np.minimum(SKIN, 0.3 * room)
    return np.clip(point, middle(block) - room, middle(block) + room)


def eye_rays(eye: Eye) -> np.ndarray:
    """Directions of an eye's rays, in the frame of its block."""
    ahead = outward(eye.at)
    along = np.eye(3)[1 if abs(ahead[0]) > 0.5 else 0]
    turn = math.radians(eye.turn)
    spread = math.cos(turn) * along + math.sin(turn) * np.cross(ahead, along)
    angles = np.radians(np.linspace(-FAN / 2, FAN / 2, RAYS))
    return np.cos(angles)[:, None] * ahead + np.sin(angles)[:, None] * spread


# Orientations


def rest_turn(block: Block) -> np.ndarray:
    """Rotation from the block's frame to its parent's, at rest."""
    x, y, z = np.array(block.joint.direction, float) / np.linalg.norm(block.joint.direction)
    if x < -1 + 1e-9:
        shortest = np.diag([-1.0, -1.0, 1.0])
    else:  # the smallest rotation that brings x where the block points
        shortest = np.array(
            [
                [x, -y, -z],
                [y, 1 - y * y / (1 + x), -y * z / (1 + x)],
                [z, -y * z / (1 + x), 1 - z * z / (1 + x)],
            ]
        )
    roll = math.radians(block.joint.roll)
    cos, sin = math.cos(roll), math.sin(roll)
    return shortest @ np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])


def rest_frames(genome: Genome) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Origin and orientation of each block at rest, the root's origin being at zero."""
    heading, blocks = math.radians(genome.heading), {b.id: b for b in genome.blocks}
    cos, sin = math.cos(heading), math.sin(heading)
    frames = {
        genome.blocks[0].id: (np.zeros(3), np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]))
    }
    for block in genome.blocks[1:]:
        origin, frame = frames[block.parent]
        joint = surface(blocks[block.parent], block.joint.at)
        frames[block.id] = origin + frame @ joint, frame @ rest_turn(block)
    return frames


CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def corners(genome: Genome) -> np.ndarray:
    """Every corner of the body at rest."""
    frames = rest_frames(genome)
    return np.concatenate(
        [
            frames[b.id][0] + np.stack([surface(b, c) for c in CORNERS]) @ frames[b.id][1].T
            for b in genome.blocks
        ]
    )
