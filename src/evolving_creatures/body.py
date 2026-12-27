"""Builds the MuJoCo model of a genome."""

import mujoco
import numpy as np

from .anatomy import GAP, corners, middle, path, rest_frames, rest_turn, surface
from .genome import Balance, Block, Genome, InvalidGenome, Touch

# Rolling resistance (condim 6 and the last two frictions) matters: without it, a straight
# body pushed once rolls like a log for the whole 60 s, for free.
GROUND = 'condim="6" friction="1 0.005 0.003"'
CONTACT_ROWS = 6  # constraints used by one contact with the ground
PHYSICS_STEP = 0.005
START_GAP = 0.05
OVERLAP = 0.02  # m; how far a block may sink in the one that holds it, at rest
FLAT = f'<geom name="ground" type="plane" size="0 0 1" {GROUND}/>'
NOTHING = ""
SIDES = (("front", "back"), ("left", "right"))


def relief(walls: tuple[float | None, float | None]) -> str:
    """A ground that touches nothing by itself, see `ReliefContacts`, between walls or none.

    The walls are slippery: they guide but never hold.
    """
    wall = (
        '<geom name="wall:{}" type="plane" size="0 0 1" pos="{}" zaxis="{}" '
        'condim="1" priority="1"/>'
    )
    ground = f'<geom name="ground" type="plane" size="0 0 1" {GROUND} contype="0" conaffinity="0"/>'
    for axis, (width, names) in enumerate(zip(walls, SIDES, strict=True)):
        for name, side in zip(names, (1, -1), strict=True):
            if width is not None:
                out = side * np.eye(3)[axis]
                ground += wall.format(name, _vec(width / 2 * out), _vec(-out))
    return ground


def build_model(genome: Genome, ground: str = FLAT, step: float = PHYSICS_STEP):
    """The first body is the root block. Everything is named after the part it stands for."""
    children: dict[str | None, list[Block]] = {}
    for block in genome.blocks:
        children.setdefault(block.parent, []).append(block)
    by_id = {b.id: b for b in genome.blocks}
    sites: dict[str, list[str]] = {b.id: [] for b in genome.blocks}
    tendons, actuators, sensors = [], [], []
    frames = rest_frames(genome)

    for muscle in genome.muscles:
        route = path(genome, muscle)
        for i, (block, point) in enumerate(route):
            sites[block].append(f'<site name="{muscle.id}:{i}" pos="{_vec(point)}"/>')
        stops = "".join(f'<site site="{muscle.id}:{i}"/>' for i in range(len(route)))
        tendons.append(f'<spatial name="{muscle.id}">{stops}</spatial>')
        # The real length range is measured below, once the model exists.
        actuators.append(
            f'<muscle name="{muscle.id}" tendon="{muscle.id}" force="{muscle.force}" '
            'lengthrange="0.1 1"/>'
        )
    for sense in genome.senses:
        block = by_id[sense.block]
        if isinstance(sense, Balance):
            # Its axes are forward, left and up when the body is at rest.
            axes = _vec(_quaternion(frames[block.id][1].T))
            sites[block.id].append(
                f'<site name="{sense.id}" pos="{_vec(middle(block))}" quat="{axes}"/>'
            )
            sensors.append(f'<gyro name="{sense.id}:turn" site="{sense.id}"/>')
            sensors.append(f'<accelerometer name="{sense.id}:push" site="{sense.id}"/>')
        elif isinstance(sense, Touch):
            # A little larger than the block: contacts count wherever they are.
            size = _vec(np.array(block.size) / 2 + 0.02)
            sites[block.id].append(
                f'<site name="{sense.id}" type="box" pos="{_vec(middle(block))}" size="{size}"/>'
            )
            sensors.append(f'<touch name="{sense.id}" site="{sense.id}"/>')

    def body_xml(block: Block) -> str:
        placement, joint = "", "<freejoint/>"
        if block.joint is not None:
            j, turn = block.joint, rest_turn(block)
            place = _vec(surface(by_id[block.parent], j.at))
            placement = f'pos="{place}" quat="{_vec(_quaternion(turn))}"'
            joint = (
                f'<joint name="{block.id}" axis="{_vec(turn.T @ j.axis)}" range="{j.min} {j.max}" '
                f'stiffness="{j.spring}" damping="{0.02 + 0.03 * j.spring}" armature="0.002"/>'
            )
        shape = f'pos="{_vec(middle(block))}" size="{_vec(np.array(block.size) / 2)}"'
        geom = f'<geom name="{block.id}" type="box" {shape} mass="{genome.weight(block)}"/>'
        inner = "".join(body_xml(child) for child in children.get(block.id, []))
        return (
            f'<body name="{block.id}" {placement}>{joint}{geom}'
            f"{''.join(sites[block.id])}{inner}</body>"
        )

    def compile_on(ground: str) -> mujoco.MjModel:
        return mujoco.MjModel.from_xml_string(f"""<mujoco>
  <option timestep="{step}" integrator="implicitfast" cone="elliptic"
    iterations="5" ls_iterations="10"/>
  <worldbody>{ground}{body_xml(genome.blocks[0])}</worldbody>
  <tendon>{"".join(tendons)}</tendon>
  <actuator>{"".join(actuators)}</actuator>
  <sensor>{"".join(sensors)}</sensor>
</mujoco>""")

    model, alone = compile_on(ground), compile_on(NOTHING)
    model.actuator_lengthrange[:] = _muscle_ranges(alone)
    return model


def check_body(genome: Genome) -> None:
    """Refuse bodies whose blocks pass through each other.

    The simulator lets a block cross its parent, since they always touch at their joint, so
    one that folds back into its parent has to be caught here.
    """
    by_id = {b.id: b for b in genome.blocks}
    for block in genome.blocks[1:]:
        parent, joint = by_id[block.parent], block.joint
        hinge, axis = surface(parent, joint.at), np.array(joint.axis) / np.linalg.norm(joint.axis)
        rest = rest_turn(block)[:, 0]
        bone = GAP + block.size[0] * np.linspace(0.3, 1, 8)
        for angle in np.radians(np.linspace(joint.min, joint.max, 9)):
            points = hinge + np.outer(bone, _rotate(rest, axis, angle))
            depth = np.array(parent.size) / 2 - np.abs(points - middle(parent))
            if (depth.min(1) > 0).any():
                raise InvalidGenome(f"{genome.id}: {block.id} folds into its parent")

    model = build_model(genome, NOTHING)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for i, block in enumerate(genome.blocks):
        for other in genome.blocks[:i]:
            near = other.id == block.parent
            pair = model.geom(block.id).id, model.geom(other.id).id
            gap = mujoco.mj_geomDistance(model, data, *pair, 2 * GAP, None)
            if gap < (-OVERLAP if near else GAP):
                raise InvalidGenome(f"{genome.id}: {block.id} and {other.id} overlap at rest")


def start_height(genome: Genome) -> float:
    """Height of the root that leaves the lowest corner just above flat ground, at rest."""
    return START_GAP - float(corners(genome)[:, 2].min())


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    aside = np.cross(axis, vector)
    return (
        vector * np.cos(angle)
        + aside * np.sin(angle)
        + axis * (axis @ vector) * (1 - np.cos(angle))
    )


def _quaternion(turn: np.ndarray) -> np.ndarray:
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, turn.flatten())
    return quaternion


def _muscle_ranges(model: mujoco.MjModel) -> np.ndarray:
    """A muscle's force depends on its length relative to the range its joint allows."""
    data = mujoco.MjData(model)
    low, high = model.jnt_range[1:].T
    lengths = []
    for share in np.linspace(0, 1, 25):  # each muscle crosses one joint: turn all at once
        data.qpos[7:] = low + share * (high - low)
        mujoco.mj_fwdPosition(model, data)
        lengths.append(data.ten_length.copy())
    shortest, longest = np.min(lengths, axis=0), np.max(lengths, axis=0)
    return np.stack([shortest, np.maximum(longest, shortest + 1e-3)], axis=1)


def _vec(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)
