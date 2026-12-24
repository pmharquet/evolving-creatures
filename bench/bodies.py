"""Three hand-written bodies, from the starting creature to the V1 segment limit.

They only exist to measure speed: real creatures will be built from a genome.
"""

from dataclasses import dataclass, field

import mujoco
import numpy as np

LENGTH = 0.4
RADIUS = 0.05
MASS = 0.5
MUSCLE_FORCE = 80.0
SPRING = 2.0
MAX_ANGLE = 60.0
EYE_RAYS = 8
RELIEF_HALF_SIZE = 30.0
RELIEF_CELL = 0.1
RELIEF_HEIGHT = 0.15

X, Y, Z = np.eye(3)


@dataclass(frozen=True)
class Segment:
    name: str
    parent: str | None
    direction: np.ndarray
    axis: np.ndarray = field(default_factory=lambda: Y)
    at: float = 1.0  # position of the joint along the parent
    side: float = 0.0  # sideways offset of the joint
    muscles: int = 2


@dataclass(frozen=True)
class Body:
    segments: tuple[Segment, ...]
    brains: int
    eyes: int  # one per segment, starting from the head end

    @property
    def muscle_count(self) -> int:
        return sum(s.muscles for s in self.segments if s.parent)


def _limb(name: str, parent: str, at: float, side: float, muscles: int = 2) -> Segment:
    return Segment(name, parent, -Z, at=at, side=side, muscles=muscles)


BODIES = {
    2: Body((Segment("s1", None, X), Segment("s2", "s1", X, muscles=1)), brains=0, eyes=1),
    6: Body(
        (
            Segment("s1", None, X),
            Segment("s2", "s1", X),
            _limb("l1", "s1", 0.2, 0.12),
            _limb("l2", "s1", 0.2, -0.12),
            _limb("l3", "s2", 0.8, 0.12),
            _limb("l4", "s2", 0.8, -0.12),
        ),
        brains=2,
        eyes=2,
    ),
    12: Body(
        (
            Segment("s1", None, X),
            Segment("s2", "s1", X),
            _limb("l1", "s1", 0.2, 0.12),
            _limb("l2", "s1", 0.2, -0.12),
            _limb("l3", "s2", 0.8, 0.12),
            _limb("l4", "s2", 0.8, -0.12),
            _limb("f1", "l1", 1.0, 0.0),
            _limb("f2", "l2", 1.0, 0.0),
            _limb("f3", "l3", 1.0, 0.0),
            _limb("f4", "l4", 1.0, 0.0),
            Segment("head", "s2", X),
            Segment("tail", "s1", -X, at=0.0, axis=Z),
        ),
        brains=8,
        eyes=4,
    ),
}


def eye_rays() -> np.ndarray:
    """Directions of one eye's rays in its segment's frame, a vertical fan facing forward."""
    angles = np.linspace(-0.9, 0.3, EYE_RAYS)
    return np.column_stack([np.cos(angles), np.zeros(EYE_RAYS), np.sin(angles)])


def _vec(v: np.ndarray) -> str:
    return " ".join(f"{x:.5g}" for x in v)


def build_xml(body: Body, relief: bool, senses: bool) -> str:
    by_name = {s.name: s for s in body.segments}
    children: dict[str | None, list[Segment]] = {}
    for s in body.segments:
        children.setdefault(s.parent, []).append(s)
    sites: dict[str, list[str]] = {s.name: [] for s in body.segments}
    tendons, muscles = [], []

    def joint_position(s: Segment) -> np.ndarray:
        parent = by_name[s.parent]
        return parent.direction * LENGTH * s.at + Y * s.side

    for s in body.segments:
        if s.parent is None:
            continue
        joint, normal = joint_position(s), np.cross(s.axis, s.direction)
        aligned = abs(by_name[s.parent].direction @ s.direction) > 0.9
        for i, sign in enumerate((1.0, -1.0)[: s.muscles]):
            lift = sign * (RADIUS + 0.01) * normal
            start = joint - 0.2 * s.direction + lift if aligned else joint + sign * 0.15 * normal
            end = 0.2 * s.direction + lift
            a, b, tendon = f"{s.name}_{i}a", f"{s.name}_{i}b", f"{s.name}_t{i}"
            sites[s.parent].append(f'<site name="{a}" pos="{_vec(start)}"/>')
            sites[s.name].append(f'<site name="{b}" pos="{_vec(end)}"/>')
            tendons.append(
                f'<spatial name="{tendon}"><site site="{a}"/><site site="{b}"/></spatial>'
            )
            muscles.append(
                f'<muscle name="{tendon}" tendon="{tendon}" force="{MUSCLE_FORCE}" '
                'lengthrange="0.1 0.5"/>'
            )

    sensors = []
    if senses:
        for i, s in enumerate(body.segments[1 : 1 + body.eyes]):
            position = s.direction * (LENGTH + RADIUS)
            sites[s.name].append(f'<site name="eye{i}" pos="{_vec(position)}"/>')
        root = body.segments[0].name
        sites[root].append('<site name="ear"/>')
        sensors += ['<gyro site="ear"/>', '<accelerometer site="ear"/>', '<framezaxis '
                    'objtype="site" objname="ear"/>']  # fmt: skip
        for s in body.segments:
            center = s.direction * LENGTH / 2
            sites[s.name].append(
                f'<site name="skin_{s.name}" type="sphere" size="{LENGTH / 2 + 2 * RADIUS}" '
                f'pos="{_vec(center)}"/>'
            )
            sensors.append(f'<touch site="skin_{s.name}"/>')

    def body_xml(s: Segment) -> str:
        position = joint_position(s) if s.parent else np.zeros(3)
        joint = (
            f'<joint name="{s.name}" axis="{_vec(s.axis)}" range="{-MAX_ANGLE} {MAX_ANGLE}" '
            f'stiffness="{SPRING}" damping="0.2" armature="0.005"/>'
            if s.parent
            else "<freejoint/>"
        )
        inner = "".join(body_xml(c) for c in children.get(s.name, []))
        return (
            f'<body name="{s.name}" pos="{_vec(position)}">{joint}'
            f'<geom type="capsule" size="{RADIUS}" mass="{MASS}" '
            f'fromto="0 0 0 {_vec(s.direction * LENGTH)}"/>'
            f"{''.join(sites[s.name])}{inner}</body>"
        )

    cells = int(2 * RELIEF_HALF_SIZE / RELIEF_CELL) + 1
    asset = (
        f'<asset><hfield name="relief" nrow="{cells}" ncol="{cells}" '
        f'size="{RELIEF_HALF_SIZE} {RELIEF_HALF_SIZE} {RELIEF_HEIGHT} 1"/></asset>'
        if relief
        else ""
    )
    ground = (
        '<geom name="ground" type="hfield" hfield="relief"/>'
        if relief
        else '<geom name="ground" type="plane" size="0 0 1"/>'
    )
    return f"""<mujoco>
  <option timestep="0.005" integrator="implicitfast" iterations="5" ls_iterations="10"/>
  {asset}
  <worldbody>{ground}{body_xml(body.segments[0])}</worldbody>
  <tendon>{"".join(tendons)}</tendon>
  <actuator>{"".join(muscles)}</actuator>
  <sensor>{"".join(sensors)}</sensor>
</mujoco>"""


def relief_heights(cells: int, seed: int = 0) -> np.ndarray:
    """Smooth random bumps in [0, 1], a few cells wide."""
    rng = np.random.default_rng(seed)
    coarse = rng.random((cells // 4 + 2, cells // 4 + 2))
    grid = np.arange(cells) / 4
    low, frac = grid.astype(int), grid % 1
    rows = coarse[low] * (1 - frac[:, None]) + coarse[low + 1] * frac[:, None]
    return rows[:, low] * (1 - frac) + rows[:, low + 1] * frac


def build_model(segments: int, relief: bool, senses: bool) -> mujoco.MjModel:
    body = BODIES[segments]
    model = mujoco.MjModel.from_xml_string(build_xml(body, relief, senses))
    if relief:
        model.hfield_data[:] = relief_heights(model.hfield_nrow[0]).ravel()
    _measure_muscle_ranges(model)
    return model


def _measure_muscle_ranges(model: mujoco.MjModel) -> None:
    """Muscle force depends on length relative to the range its own joint allows."""
    data = mujoco.MjData(model)
    lengths = []
    for angle in np.radians(np.linspace(-MAX_ANGLE, MAX_ANGLE, 25)):
        data.qpos[7:] = angle
        mujoco.mj_fwdPosition(model, data)
        lengths.append(data.ten_length.copy())
    model.actuator_lengthrange[:, 0] = np.min(lengths, axis=0)
    model.actuator_lengthrange[:, 1] = np.max(lengths, axis=0)
