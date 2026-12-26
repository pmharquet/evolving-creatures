"""Contacts between the blocks of a body and the relief of its course.

MuJoCo Warp's own test of a heightfield answers with tilted contacts wherever a shape lies
across the edge of a cell, even on level ground: a gait learned on a plane lost two thirds of
its speed there. Here a block touches the ground in two ways: its corners sink into the
ground, or a ridge of the ground sinks into it. On level ground only corners are left, as on
a plane.
"""

import mujoco
import warp as wp
from mujoco_warp import OverflowType
from mujoco_warp._src.collision_core import write_contact_entry
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import ContactType, vec5

RIDGES = 4  # contacts of one block with ridges, at most, besides 4 corners
CONTACTS = 4 + RIDGES
FLAT = 2e-4  # m; ground that rises less than this between its neighbors has no ridge
APART = 0.01  # m; closer than this, two ridges meet at the same point
LEAN = 0.3  # how far a contact may lean out of the ground that surrounds a ridge
Hit = wp.types.vector(length=7, dtype=float)  # way out, depth, place
Found = wp.types.matrix(shape=(RIDGES, 7), dtype=float)


@wp.struct
class Box:
    geom: int
    half: wp.vec3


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
def _vertex(relief: Relief, lane: int, row: int, column: int) -> wp.vec3:
    return wp.vec3(
        relief.corner[0] + float(column) * relief.cell,
        relief.corner[1] + float(row) * relief.cell,
        relief.heights[lane, row, column],
    )


@wp.func
def _upward(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    """Normal of a triangle of the ground."""
    normal = wp.normalize(wp.cross(b - a, c - a))
    return wp.where(normal[2] < 0.0, -normal, normal)


@wp.func
def _column(relief: Relief, x: float) -> int:
    u = int(wp.floor((x - relief.corner[0]) / relief.cell))
    return wp.clamp(u, 0, relief.heights.shape[2] - 2)


@wp.func
def _row(relief: Relief, y: float) -> int:
    v = int(wp.floor((y - relief.corner[1]) / relief.cell))
    return wp.clamp(v, 0, relief.heights.shape[1] - 2)


@wp.func
def _sunk(relief: Relief, lane: int, p: wp.vec3) -> wp.vec4:
    """Way out of the ground for a point, and how deep it is; the depth is 0 above ground."""
    r, c = _row(relief, p[1]), _column(relief, p[0])
    # Two triangles by cell, split like the viewer draws them.
    a, b = _vertex(relief, lane, r, c), _vertex(relief, lane, r + 1, c + 1)
    third = _vertex(relief, lane, r + 1, c)
    if p[0] - a[0] >= p[1] - a[1]:
        third = _vertex(relief, lane, r, c + 1)
    out = _upward(a, b, third)
    depth = wp.dot(a - p, out)
    if depth <= 0.0:
        return wp.vec4(0.0, 0.0, 1.0, 0.0)
    # The surface straight above is this far: nothing further can be nearer.
    reach = wp.min(depth / out[2], relief.cell)
    nearest = wp.float32(1e6)
    for row in range(_row(relief, p[1] - reach), _row(relief, p[1] + reach) + 1):
        for column in range(_column(relief, p[0] - reach), _column(relief, p[0] + reach) + 1):
            first = _vertex(relief, lane, row, column)
            last = _vertex(relief, lane, row + 1, column + 1)
            for side in range(2):
                other = _vertex(relief, lane, row + side, column + 1 - side)
                away = _nearest_on_triangle(p, first, last, other) - p
                distance = wp.length(away)
                if distance < nearest:
                    nearest = distance
                    out = _upward(first, last, other)
                    # Rounding would tilt a contact straight above a face.
                    if wp.dot(away, out) < 0.9999 * distance:
                        out = away / distance
    return wp.vec4(out[0], out[1], out[2], nearest)


@wp.func
def _crossed(box: Box, turn: wp.quat, a: wp.vec3, b: wp.vec3, up: wp.vec3, steep: float) -> Hit:
    """Way out of a box for a ridge that runs from `a` to `b` in it, depth and place.

    `up` is halfway between both sides of the ridge, `steep` how close to it each side is.
    """
    nothing = Hit()
    h, along = box.half, b - a
    enter, leave = wp.float32(0.0), wp.float32(1.0)
    enter_axis, leave_axis = wp.int32(-1), wp.int32(-1)
    for i in range(3):
        if wp.abs(along[i]) < 1e-9:
            if wp.abs(a[i]) >= h[i]:
                return nothing
            continue
        toward = wp.sign(along[i])
        t0, t1 = (-toward * h[i] - a[i]) / along[i], (toward * h[i] - a[i]) / along[i]
        if t0 > enter:
            enter, enter_axis = t0, i
        if t1 < leave:
            leave, leave_axis = t1, i
    if enter >= leave:
        return nothing
    p, q = a + enter * along, a + leave * along

    # The least that separates them: along a face of the box...
    depth, out, place = wp.float32(1e6), wp.vec3(0.0, 0.0, 0.0), 0.5 * (p + q)
    for i in range(3):
        for side in range(2):
            way = wp.vec3(0.0, 0.0, 0.0)
            way[i] = 1.0 - 2.0 * float(side)  # from the face into the box
            if wp.dot(way, up) < steep - LEAN:
                continue
            first, last = h[i] + way[i] * p[i], h[i] + way[i] * q[i]
            if wp.max(first, last) < depth:
                depth, out = wp.max(first, last), way
                share = wp.clamp(0.5 + 50.0 * (last - first), 0.0, 1.0)
                place = p + share * (q - p)
    # ... or across an edge, when the ridge cuts one off.
    if enter_axis >= 0 and leave_axis >= 0 and enter_axis != leave_axis:
        edge, beam = wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
        edge[enter_axis] = wp.sign(p[enter_axis]) * h[enter_axis]
        edge[leave_axis] = wp.sign(q[leave_axis]) * h[leave_axis]
        beam[3 - enter_axis - leave_axis] = 1.0
        way = wp.normalize(wp.cross(along, beam))
        if wp.dot(way, edge) > 0.0:
            way = -way
        sunk = wp.dot(way, p - edge)
        if sunk < depth and wp.dot(way, up) >= steep - LEAN:
            depth, out, place = sunk, way, 0.5 * (p + q)
    if depth > 1e5:
        return nothing
    out = wp.quat_rotate(turn, out)
    return Hit(out[0], out[1], out[2], depth, place[0], place[1], place[2])


@wp.func
def _ridges(relief: Relief, lane: int, box: Box, center: wp.vec3, turn: wp.quat) -> Found:
    """The deepest ridges in a box."""
    found = Found()
    x, y, z = (
        wp.quat_rotate(turn, wp.vec3(box.half[0], 0.0, 0.0)),
        wp.quat_rotate(turn, wp.vec3(0.0, box.half[1], 0.0)),
        wp.quat_rotate(turn, wp.vec3(0.0, 0.0, box.half[2])),
    )
    reach = wp.vec3(
        wp.abs(x[0]) + wp.abs(y[0]) + wp.abs(z[0]),
        wp.abs(x[1]) + wp.abs(y[1]) + wp.abs(z[1]),
        wp.abs(x[2]) + wp.abs(y[2]) + wp.abs(z[2]),
    )
    rows, columns = relief.heights.shape[1], relief.heights.shape[2]
    first_row = wp.max(_row(relief, center[1] - reach[1]), 1)
    last_row = wp.min(_row(relief, center[1] + reach[1]), rows - 3)
    first_column = wp.max(_column(relief, center[0] - reach[0]), 1)
    last_column = wp.min(_column(relief, center[0] + reach[0]), columns - 3)
    bottom, back = center[2] - reach[2], wp.quat_inverse(turn)
    for r in range(first_row, last_row + 2):
        for c in range(first_column, last_column + 2):
            for way in range(3):
                # Both ends of an edge of the ground, and what lies on each side of it.
                r1, c1 = r + wp.min(way, 1), c + 1 - way % 2
                r2, c2 = r + 1, c + wp.where(way == 2, 0, 1)
                r3, c3 = r - wp.where(way == 0, 1, 0), c + wp.where(way == 2, 1, 0) - way % 2
                a, b = _vertex(relief, lane, r, c), _vertex(relief, lane, r1, c1)
                if wp.max(a[2], b[2]) <= bottom:
                    continue
                left, right = _vertex(relief, lane, r2, c2), _vertex(relief, lane, r3, c3)
                if a[2] + b[2] - left[2] - right[2] < 2.0 * FLAT:
                    continue
                side = _upward(a, b, left)
                up = wp.normalize(side + _upward(a, b, right))
                hit = _crossed(
                    box,
                    turn,
                    wp.quat_rotate(back, a - center),
                    wp.quat_rotate(back, b - center),
                    wp.quat_rotate(back, up),
                    wp.dot(side, up),
                )
                if hit[3] <= 0.0:
                    continue
                shallowest, same = wp.int32(0), wp.int32(-1)
                for k in range(RIDGES):
                    if found[k][3] < found[shallowest][3]:
                        shallowest = k
                    gap = wp.vec3(found[k][4] - hit[4], found[k][5] - hit[5], found[k][6] - hit[6])
                    if found[k][3] > 0.0 and wp.length(gap) < APART:
                        same = k
                if same >= 0:
                    shallowest = same
                if hit[3] > found[shallowest][3]:
                    found[shallowest] = hit
    return found


@wp.kernel(enable_backward=False)
def _touch(
    boxes: wp.array(dtype=Box),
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
    box, lane = boxes[i], relief.lane[world]
    center = geom_xpos[world, box.geom] + relief.origin[world]
    q = geom_xquat[world, box.geom]  # stored w first
    turn = wp.quat(q[1], q[2], q[3], q[0])
    ridges = _ridges(relief, lane, box, center, turn)
    rubbing = friction[world % friction.shape[0], ground]
    for k in range(8 + RIDGES):
        if k < 8:
            corner = wp.vec3(
                box.half[0] * (1.0 - 2.0 * float(k % 2)),
                box.half[1] * (1.0 - 2.0 * float((k // 2) % 2)),
                box.half[2] * (1.0 - 2.0 * float(k // 4)),
            )
            arm = wp.quat_rotate(turn, corner)
            sunk = _sunk(relief, lane, center + arm)
            out, depth = wp.vec3(sunk[0], sunk[1], sunk[2]), sunk[3]
            if depth <= 0.0 or wp.dot(out, arm) >= 0.0:
                continue  # above ground, or on the far side of a block that sank whole
            place = center + arm + 0.5 * depth * out
        else:
            ridge = ridges[k - 8]
            out, depth = wp.vec3(ridge[0], ridge[1], ridge[2]), ridge[3]
            if depth <= 0.0:
                continue
            inside = wp.vec3(ridge[4], ridge[5], ridge[6])
            place = center + wp.quat_rotate(turn, inside) - 0.5 * depth * out
        written = write_contact_entry(
            naconmax,
            k,
            -depth,
            place - relief.origin[world],
            make_frame(out),
            0.0,
            condim,
            vec5(rubbing[0], rubbing[0], rubbing[1], rubbing[2], rubbing[2]),
            solref,
            wp.vec2(0.0, 0.0),
            solimp,
            0.0,
            wp.vec2i(ground, box.geom),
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


def boxes(model: mujoco.MjModel) -> wp.array:
    """Every block of a body."""
    found = []
    for geom in range(model.ngeom):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            box = Box()
            box.geom, box.half = geom, wp.vec3(*model.geom_size[geom])
            found.append(box)
    return wp.array(found, dtype=Box, device="cuda:0")


class ReliefContacts:
    """Adds the contacts of every block with the relief to those MuJoCo Warp found."""

    def __init__(self, model: mujoco.MjModel, relief: Relief):
        self.relief, ground = relief, model.geom("ground")
        self.boxes = boxes(model)
        self.ground, self.condim = ground.id, int(ground.condim[0])
        self.solref, self.solimp = wp.vec2(*ground.solref), vec5(*ground.solimp)

    def __call__(self, model, data) -> None:
        c = data.contact
        wp.launch(
            _touch,
            dim=(data.nworld, self.boxes.shape[0]),
            inputs=[
                self.boxes, self.relief, self.ground, self.condim, self.solref, self.solimp,
                model.geom_friction, data.geom_xpos, data.geom_xquat, data.naconmax,
            ],
            outputs=[
                c.dist, c.pos, c.frame, c.includemargin, c.friction, c.solref, c.solreffriction,
                c.solimp, c.dim, c.geom, c.efc_address, c.worldid, c.type, c.geomcollisionid,
                c.adhesion, data.nacon, data.overflow,
            ],
        )  # fmt: skip
