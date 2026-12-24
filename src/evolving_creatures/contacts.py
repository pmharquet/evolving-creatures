"""Contacts between the capsules of a body and the relief of its course.

MuJoCo Warp's own test of a heightfield answers with tilted contacts wherever a capsule lies
across the edge of a cell, even on level ground: a gait learned on a plane lost two thirds of
its speed there. Here spheres along each capsule look for the nearest point of the ground.
"""

import mujoco
import warp as wp
from mujoco_warp import OverflowType
from mujoco_warp._src.collision_core import write_contact_entry
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import ContactType, vec5

from .body import capsules

INSIDE = 8  # spheres tried in each half of a capsule, besides its two ends
HALVINGS = 3  # of the space between them, around the best one
BUMP = 1e-4  # m; how far ground must rise between the ends to be worth its own contact
CONTACTS = 4  # at most for one capsule
Row = wp.types.vector(length=2 * INSIDE, dtype=float)


@wp.struct
class Capsule:
    geom: int
    radius: float
    half: float


@wp.struct
class Relief:
    heights: wp.array3d(dtype=float)  # (lane, row, column)
    cell: float
    corner: wp.vec2  # x and y of the first cell
    lane: wp.array(dtype=int)  # by world
    origin: wp.array(dtype=wp.vec3)  # by world: where it was born, in the course's frame


@wp.func
def _nearest_on_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + d1 / (d1 - d3) * ab
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    scale = 1.0 / (va + vb + vc)
    return a + vb * scale * ab + vc * scale * ac


@wp.func
def _corner(relief: Relief, lane: int, row: int, column: int) -> wp.vec3:
    return wp.vec3(
        relief.corner[0] + float(column) * relief.cell,
        relief.corner[1] + float(row) * relief.cell,
        relief.heights[lane, row, column],
    )


@wp.func
def _gap(relief: Relief, lane: int, center: wp.vec3, radius: float) -> wp.vec4:
    """Direction out of the ground, and distance from it to a sphere."""
    rows, columns = relief.heights.shape[1], relief.heights.shape[2]
    u = (center[0] - relief.corner[0]) / relief.cell
    v = (center[1] - relief.corner[1]) / relief.cell
    reach = radius / relief.cell
    column = wp.clamp(int(wp.floor(u)), 0, columns - 2)
    row = wp.clamp(int(wp.floor(v)), 0, rows - 2)
    first_column = wp.clamp(int(wp.floor(u - reach)), 0, columns - 2)
    last_column = wp.clamp(int(wp.floor(u + reach)), 0, columns - 2)
    first_row = wp.clamp(int(wp.floor(v - reach)), 0, rows - 2)
    last_row = wp.clamp(int(wp.floor(v + reach)), 0, rows - 2)

    nearest, closest = wp.float32(1e6), wp.vec3(0.0, 0.0, 0.0)
    face, buried = wp.vec3(0.0, 0.0, 1.0), wp.bool(False)
    for r in range(first_row, last_row + 1):
        for c in range(first_column, last_column + 1):
            # Two triangles by cell, split like the viewer draws them.
            a, b = _corner(relief, lane, r, c), _corner(relief, lane, r + 1, c + 1)
            for half in range(2):
                third = _corner(relief, lane, r + half, c + 1 - half)
                normal = wp.normalize(wp.cross(a - third, b - third))
                if normal[2] < 0.0:
                    normal = -normal
                under = (u - float(c) >= v - float(r)) == (half == 0)
                if r == row and c == column and under:
                    buried = wp.dot(center - third, normal) < 0.0
                point = _nearest_on_triangle(center, third, a, b)
                distance = wp.length(center - point)
                if distance < nearest:
                    nearest, closest, face = distance, point, normal
    out = face
    if nearest > 1e-5:
        out = (center - closest) / nearest
        if buried:
            out = -out
    if buried:
        nearest = -nearest
    return wp.vec4(out[0], out[1], out[2], nearest - radius)


@wp.kernel(enable_backward=False)
def _touch(
    capsules: wp.array(dtype=Capsule),
    relief: Relief,
    ground: int,
    condim: int,
    solref: wp.vec2,
    solimp: vec5,
    friction: wp.array2d(dtype=wp.vec3),
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat),
    naconmax: int,
    dist_out: wp.array(dtype=float),
    pos_out: wp.array(dtype=wp.vec3),
    frame_out: wp.array(dtype=wp.mat33),
    includemargin_out: wp.array(dtype=float),
    friction_out: wp.array(dtype=vec5),
    solref_out: wp.array(dtype=wp.vec2),
    solreffriction_out: wp.array(dtype=wp.vec2),
    solimp_out: wp.array(dtype=vec5),
    dim_out: wp.array(dtype=int),
    geom_out: wp.array(dtype=wp.vec2i),
    efc_address_out: wp.array2d(dtype=int),
    worldid_out: wp.array(dtype=int),
    type_out: wp.array(dtype=int),
    geomcollisionid_out: wp.array(dtype=int),
    adhesion_out: wp.array(dtype=float),
    nacon_out: wp.array(dtype=int),
    overflow_out: wp.array(dtype=int),
):
    world, i = wp.tid()
    capsule, lane = capsules[i], relief.lane[world]
    middle = geom_xpos[world, capsule.geom] + relief.origin[world]
    q = geom_xquat[world, capsule.geom]  # stored w first
    along = wp.quat_rotate(wp.quat(q[1], q[2], q[3], q[0]), wp.vec3(0.0, 0.0, 2.0 * capsule.half))
    start = middle - 0.5 * along

    gaps = wp.matrix(shape=(4, 4), dtype=float)
    places = wp.vec4(0.0, 1.0, -1.0, -1.0)
    gaps[0] = _gap(relief, lane, start, capsule.radius)
    gaps[1] = _gap(relief, lane, start + along, capsule.radius)
    first, last = gaps[0][3], gaps[1][3]
    space = 0.5 / float(INSIDE)
    row = Row()
    for k in range(2 * INSIDE):
        row[k] = _gap(relief, lane, start + (float(k) + 0.5) * space * along, capsule.radius)[3]
    for half in range(2):
        # The deepest place that is deeper than what surrounds it. Without any, an end is deepest.
        low = 0.5 * float(half)
        depth, best = wp.float32(1e6), wp.float32(-1.0)
        for k in range(half * INSIDE, (half + 1) * INSIDE):
            before, after = first, last
            if k > 0:
                before = row[k - 1]
            if k < 2 * INSIDE - 1:
                after = row[k + 1]
            place = (float(k) + 0.5) * space
            above = first + place * (last - first) - row[k]
            if above > BUMP and row[k] <= wp.min(before, after) and row[k] < depth:
                depth, best = row[k], place
        if best < 0.0:
            continue
        here = _gap(relief, lane, start + best * along, capsule.radius)
        reach = wp.float32(space)
        for _ in range(HALVINGS):
            reach = 0.5 * reach
            around = best
            for side in range(2):
                place = wp.clamp(around + (2.0 * float(side) - 1.0) * reach, low, low + 0.5)
                gap = _gap(relief, lane, start + place * along, capsule.radius)
                if gap[3] < depth:
                    depth, best, here = gap[3], place, gap
        gaps[2 + half] = here
        places[2 + half] = best
    if places[2] >= 0.0 and places[3] >= 0.0 and places[3] - places[2] < 0.5 * space:
        places[3] = -1.0  # both halves found the same bump, in the middle

    rubbing = friction[world % friction.shape[0], ground]
    for k in range(4):
        gap = gaps[k]
        if places[k] < 0.0 or gap[3] >= 0.0:
            continue
        out = wp.vec3(gap[0], gap[1], gap[2])
        center = start + places[k] * along - relief.origin[world]
        written = write_contact_entry(
            naconmax,
            k,
            gap[3],
            center - (capsule.radius + 0.5 * gap[3]) * out,
            make_frame(out),
            0.0,
            condim,
            vec5(rubbing[0], rubbing[0], rubbing[1], rubbing[2], rubbing[2]),
            solref,
            wp.vec2(0.0, 0.0),
            solimp,
            0.0,
            wp.vec2i(ground, capsule.geom),
            world,
            wp.static(int(ContactType.CONSTRAINT)),
            dist_out,
            pos_out,
            frame_out,
            includemargin_out,
            friction_out,
            solref_out,
            solreffriction_out,
            solimp_out,
            dim_out,
            geom_out,
            efc_address_out,
            worldid_out,
            type_out,
            geomcollisionid_out,
            adhesion_out,
            nacon_out,
        )
        if not written:
            wp.atomic_or(overflow_out, world, wp.static(int(OverflowType.NARROWPHASE)))


class ReliefContacts:
    """Adds the contacts of every capsule with the relief to those MuJoCo Warp found."""

    def __init__(self, model: mujoco.MjModel, relief: Relief):
        self.relief, ground = relief, model.geom("ground")
        found = []
        for geom in capsules(model):
            capsule = Capsule()
            capsule.geom = geom
            capsule.radius, capsule.half = model.geom_size[geom][:2]
            found.append(capsule)
        self.capsules = wp.array(found, dtype=Capsule, device="cuda:0")
        self.ground, self.condim = ground.id, int(ground.condim[0])
        self.solref, self.solimp = wp.vec2(*ground.solref), vec5(*ground.solimp)

    def __call__(self, model, data) -> None:
        c = data.contact
        wp.launch(
            _touch,
            dim=(data.nworld, self.capsules.shape[0]),
            inputs=[
                self.capsules, self.relief, self.ground, self.condim, self.solref, self.solimp,
                model.geom_friction, data.geom_xpos, data.geom_xquat, data.naconmax,
            ],
            outputs=[
                c.dist, c.pos, c.frame, c.includemargin, c.friction, c.solref, c.solreffriction,
                c.solimp, c.dim, c.geom, c.efc_address, c.worldid, c.type, c.geomcollisionid,
                c.adhesion, data.nacon, data.overflow,
            ],
        )  # fmt: skip
