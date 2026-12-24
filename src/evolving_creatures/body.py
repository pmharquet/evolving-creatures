"""Builds the MuJoCo model of a genome."""

import math

import mujoco
import numpy as np

from .eyes import FAN, RAYS
from .genome import Attachment, Ear, Eye, Genome, InvalidGenome, Muscle, Segment, Skin
from .housing import check_room

# Rolling resistance (condim 6 and the last two frictions) matters: without it, a straight
# body pushed once rolls like a log for the whole 60 s, for free.
GROUND = 'condim="6" friction="1 0.005 0.003"'
CONTACT_ROWS = 10  # constraints used by one contact with the ground
PHYSICS_STEP = 0.005
START_GAP = 0.05
FLAT = f'<geom name="ground" type="plane" size="0 0 1" {GROUND}/>'
NOTHING = ""


def corridor(width: float) -> str:
    """Two walls, and a ground that touches nothing by itself: see `ReliefContacts`.

    The walls are slippery: they guide but never hold.
    """
    wall = (
        '<geom name="{}" type="plane" size="0 0 1" pos="0 {} 0" zaxis="0 {} 0" '
        'condim="1" priority="1"/>'
    )
    return (
        f'<geom name="ground" type="plane" size="0 0 1" {GROUND} contype="0" conaffinity="0"/>'
        + wall.format("wall:left", width / 2, -1)
        + wall.format("wall:right", -width / 2, 1)
    )


def build_model(genome: Genome, ground: str = FLAT, step: float = PHYSICS_STEP):
    """The first body is the root segment; joints and actuators follow the genome's order."""
    children: dict[str | None, list[Segment]] = {}
    for segment in genome.segments:
        children.setdefault(segment.parent, []).append(segment)
    by_id = {s.id: s for s in genome.segments}
    extras: dict[str, list[str]] = {s.id: [] for s in genome.segments}
    tendons, actuators, sensors = [], [], []
    frames = rest_frames(genome)

    def add_mass(name: str, on: Attachment, mass: float, share: float = 0.0) -> None:
        # Organs weigh on the body but never touch anything.
        segment = by_id[on.segment]
        shape = f'type="sphere" size="0.02" pos="{_vec(locate(segment, on))}"'
        if share:  # it fills a slice of its segment
            ends = [segment.length * (on.at + side * share / 2) for side in (-1, 1)]
            shape = f'type="cylinder" size="{segment.radius}" fromto="{ends[0]} 0 0 {ends[1]} 0 0"'
        extras[on.segment].append(
            f'<geom name="{name}" {shape} mass="{mass}" contype="0" conaffinity="0" group="1"/>'
        )

    for organ in genome.organs:
        if not isinstance(organ, Muscle):
            on = by_id[organ.on.segment]
            add_mass(organ.id, organ.on, organ.mass, on.share(organ))
            if isinstance(organ, Ear):
                position = _vec(locate(on, organ.on))
                # Its axes are forward, left and up when the body is at rest.
                axes = np.zeros(4)
                mujoco.mju_mat2Quat(axes, frames[on.id][1].T.flatten())
                extras[on.id].append(
                    f'<site name="{organ.id}" pos="{position}" quat="{_vec(axes)}"/>'
                )
                sensors.append(f'<gyro name="{organ.id}:turn" site="{organ.id}"/>')
                sensors.append(f'<accelerometer name="{organ.id}:push" site="{organ.id}"/>')
            elif isinstance(organ, Skin):
                # Around the whole segment: contacts count wherever they are.
                extras[on.id].append(
                    f'<site name="{organ.id}" type="capsule" size="{1.2 * on.radius + 0.01}" '
                    f'fromto="0 0 0 {on.length} 0 0"/>'
                )
                sensors.append(f'<touch name="{organ.id}" site="{organ.id}"/>')
            continue
        for name, end in ((f"{organ.id}:start", organ.start), (f"{organ.id}:end", organ.end)):
            add_mass(name, end, organ.mass / 2)
            position = _vec(locate(by_id[end.segment], end))
            extras[end.segment].append(f'<site name="{name}" pos="{position}"/>')
        tendons.append(
            f'<spatial name="{organ.id}" width="0.008">'
            f'<site site="{organ.id}:start"/><site site="{organ.id}:end"/></spatial>'
        )
        # The real length range is measured below, once the model exists.
        actuators.append(
            f'<muscle name="{organ.id}" tendon="{organ.id}" force="{organ.force}" '
            'lengthrange="0.1 1"/>'
        )

    def body_xml(segment: Segment) -> str:
        placement, joint = "", "<freejoint/>"
        if segment.joint is not None:
            j = segment.joint
            turn = _turn_x_to(np.array(j.direction))
            axis, back = np.zeros(3), np.zeros(4)
            mujoco.mju_negQuat(back, turn)
            mujoco.mju_rotVecQuat(axis, np.array(j.axis, float), back)
            hinge = (by_id[segment.parent].length * j.at, 0, 0)
            placement = f'pos="{_vec(hinge)}" quat="{_vec(turn)}"'
            joint = (
                f'<joint name="{segment.id}" axis="{_vec(axis)}" range="{j.min} {j.max}" '
                f'stiffness="{j.spring}" damping="0.05" armature="0.002"/>'
            )
        inner = "".join(body_xml(child) for child in children.get(segment.id, []))
        capsule = f'<geom name="{{}}" type="capsule" size="{segment.radius}" mass="{{}}" {{}}/>'
        trim = _shared_joint(segment, children[segment.parent], by_id)
        whole = f'fromto="0 0 0 {segment.length} 0 0"'
        geoms = capsule.format(segment.id, segment.mass, whole)
        if trim:
            whole += ' contype="0" conaffinity="0"'
            geoms = capsule.format(segment.id, segment.mass, whole)
            geoms += capsule.format(
                f"{segment.id}:touch", 0, f'fromto="{trim} 0 0 {segment.length} 0 0"'
            )
        return (
            f'<body name="{segment.id}" {placement}>{joint}{geoms}'
            f"{''.join(extras[segment.id])}{inner}</body>"
        )

    def compile_on(ground: str) -> mujoco.MjModel:
        return mujoco.MjModel.from_xml_string(f"""<mujoco>
  <option timestep="{step}" integrator="implicitfast" cone="elliptic"
    iterations="5" ls_iterations="10"/>
  <worldbody>{ground}{body_xml(genome.segments[0])}</worldbody>
  <tendon>{"".join(tendons)}</tendon>
  <actuator>{"".join(actuators)}</actuator>
  <sensor>{"".join(sensors)}</sensor>
</mujoco>""")

    model, alone = compile_on(ground), compile_on(NOTHING)
    model.actuator_lengthrange[:] = _muscle_ranges(alone)
    return model


def _shared_joint(segment: Segment, siblings: list[Segment], by_id: dict[str, Segment]) -> float:
    """Length of a limb that cannot touch anything, next to a joint it shares with another.

    Limbs that start from the same point always overlap there. Without this, the simulator
    would push them apart forever. Their parent still covers the spot.
    """
    trim = 0.0
    for other in siblings:
        if other is segment:
            continue
        reach = segment.radius + other.radius
        if by_id[segment.parent].length * abs(segment.joint.at - other.joint.at) < reach:
            trim = max(trim, min(reach, segment.length / 2))
    return trim


def check_body(genome: Genome) -> None:
    """Refuse bodies whose segments pass through each other, or are too small for their organs.

    The simulator lets a child overlap its parent, since they always touch at their joint, so
    a limb that folds back into its parent has to be caught here.
    """
    check_room(genome)
    by_id = {s.id: s for s in genome.segments}
    for segment in genome.segments[1:]:
        parent, joint = by_id[segment.parent], segment.joint
        thickness = parent.radius + segment.radius
        beyond_joint = np.linspace(1.5 * thickness, max(1.5 * thickness, segment.length), 8)
        rest = np.array(joint.direction) / np.linalg.norm(joint.direction)
        for angle in np.radians(np.linspace(joint.min, joint.max, 13)):
            points = parent.length * joint.at * np.array([1.0, 0, 0]) + np.outer(
                beyond_joint, _rotate(rest, np.array(joint.axis, float), angle)
            )
            along = np.clip(points[:, 0], 0, parent.length)
            gap = np.hypot(np.hypot(points[:, 0] - along, points[:, 1]), points[:, 2])
            if (gap < 0.8 * thickness).any():
                raise InvalidGenome(f"{genome.id}: {segment.id} folds into its parent")

    model = build_model(genome, NOTHING)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if any(contact.dist < 0 for contact in data.contact):
        raise InvalidGenome(f"{genome.id}: segments overlap at rest")


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    aside = np.cross(axis, vector)
    return (
        vector * np.cos(angle)
        + aside * np.sin(angle)
        + axis * (axis @ vector) * (1 - np.cos(angle))
    )


def capsules(model: mujoco.MjModel) -> list[int]:
    """The geoms that touch things: one by segment, a little shorter near a shared joint."""
    shapes = (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE) & (model.geom_contype != 0)
    return np.flatnonzero(shapes).tolist()


def start_height(model: mujoco.MjModel) -> float:
    """Height of the root that leaves the lowest segment just above flat ground, at rest."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    capsules = model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
    radius, half = model.geom_size[capsules, 0], model.geom_size[capsules, 1]
    lowest = data.geom_xpos[capsules, 2] - abs(data.geom_xmat[capsules, 8]) * half - radius
    return START_GAP - float(lowest.min())


def rest_frames(genome: Genome) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Origin and orientation of each segment at rest, the root's joint being at zero."""
    heading, by_id = math.radians(genome.heading), {s.id: s for s in genome.segments}
    cos, sin = math.cos(heading), math.sin(heading)
    root = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    frames = {genome.segments[0].id: (np.zeros(3), root)}
    for segment in genome.segments[1:]:
        origin, frame = frames[segment.parent]
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, _turn_x_to(np.array(segment.joint.direction, float)))
        hinge = origin + frame[:, 0] * by_id[segment.parent].length * segment.joint.at
        frames[segment.id] = hinge, frame @ turn.reshape(3, 3)
    return frames


def locate(segment: Segment, point: Attachment) -> tuple[float, float, float]:
    """Position of an attachment in its segment's frame."""
    if point.side is None:
        return segment.length * point.at, 0.0, 0.0
    angle = math.radians(point.side)
    return (
        segment.length * point.at,
        segment.radius * math.sin(angle),
        segment.radius * math.cos(angle),
    )


def eye_rays(eye: Eye) -> np.ndarray:
    """Directions of an eye's rays, in its segment's frame.

    They spread in the plane that holds the segment and points away from it.
    """
    side = math.radians(eye.on.side)
    away, along = np.array([0, math.sin(side), math.cos(side)]), np.array([1.0, 0, 0])
    angles = np.radians(eye.aim + np.linspace(-FAN / 2, FAN / 2, RAYS))
    return np.cos(angles)[:, None] * away + np.sin(angles)[:, None] * along


def _turn_x_to(direction: np.ndarray) -> np.ndarray:
    """Shortest rotation, as a quaternion, from the x axis to `direction`."""
    direction = direction / np.linalg.norm(direction)
    if direction[0] < -1 + 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    quaternion = np.array([1 + direction[0], 0, -direction[2], direction[1]])
    return quaternion / np.linalg.norm(quaternion)


def _muscle_ranges(model: mujoco.MjModel) -> np.ndarray:
    """A muscle's force depends on its length relative to the range its joints allow."""
    data, rng = mujoco.MjData(model), np.random.default_rng(0)
    low, high = model.jnt_range[1:].T
    lengths = []
    for share in (*np.linspace(0, 1, 25)[:, None], *rng.random((200, model.njnt - 1))):
        data.qpos[7:] = low + share * (high - low)
        mujoco.mj_fwdPosition(model, data)
        lengths.append(data.ten_length.copy())
    shortest, longest = np.min(lengths, axis=0), np.max(lengths, axis=0)
    return np.stack([shortest, np.maximum(longest, shortest + 1e-3)], axis=1)


def _vec(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)
