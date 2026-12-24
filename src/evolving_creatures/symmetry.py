"""Left and right: finds the twin of each part, and repeats a mutation on the other side.

Nothing tells a creature where forward is, so a lopsided body runs in circles. 100 g on one
side of the ancestor are enough. A body that is its own mirror image goes straight.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .body import locate, rest_frames
from .genome import Attachment, Eye, Genome, InvalidGenome, Joint, Muscle, Organ, Segment

MIRROR = np.diag([1.0, -1.0, 1.0])  # y points left
CLOSE = 0.01  # m; how exactly twins must match
CENTERED = 0.02  # m; how far from the middle a lone organ may sit


@dataclass(frozen=True)
class Symmetry:
    """A symmetric body: the twin of each part, itself for those in the middle."""

    segments: dict[str, str]
    organs: dict[str, str]

    @classmethod
    def of(cls, genome: Genome) -> "Symmetry | None":
        """Compares the body at rest with its mirror image; None if they differ."""
        by_id, frames = {s.id: s for s in genome.segments}, rest_frames(genome)
        tips = {s.id: _tips(s, *frames[s.id]) for s in genome.segments}
        middle = _middle(genome.segments, frames)

        def seen(point: np.ndarray) -> np.ndarray:
            return MIRROR @ point + [0, 2 * middle, 0]

        def close(a, b) -> bool:
            straight = max(np.linalg.norm(p - q) for p, q in zip(a, b, strict=True))
            swapped = max(np.linalg.norm(p - q) for p, q in zip(a, b[::-1], strict=True))
            return min(straight, swapped) < CLOSE

        segments = {}
        for s in genome.segments:
            image = [seen(p) for p in tips[s.id]]
            for other in genome.segments:
                if other.id in segments.values():
                    continue
                if abs(other.radius - s.radius) < 1e-3 and close(image, tips[other.id]):
                    segments[s.id] = other.id
                    break
            else:
                return None

        def points(organ: Organ) -> list[np.ndarray]:
            found = []
            for end in organ.ends:
                origin, frame = frames[end.segment]
                found.append(origin + frame @ locate(by_id[end.segment], end))
            return found

        organs = {}
        for organ in genome.organs:
            image = [seen(p) for p in points(organ)]
            for other in genome.organs:
                if other.id in organs.values():
                    continue
                alike = type(other) is type(organ) and abs(other.mass - organ.mass) < 1e-3
                if alike and isinstance(organ, Eye):
                    alike = abs(other.aim - organ.aim) < 1
                if alike and close(image, points(other)):
                    organs[organ.id] = other.id
                    break
            else:
                if len(image) > 1 or abs(image[0][1] - middle) > CENTERED:
                    return None
                organs[organ.id] = organ.id
        return cls(segments, organs)


def _tips(segment: Segment, origin: np.ndarray, frame: np.ndarray) -> list[np.ndarray]:
    return [origin, origin + segment.length * frame[:, 0]]


def echo(before: Genome, after: Genome, twins: Symmetry, name: Callable[[str], str]) -> Genome:
    """Repeat on the other side what turned `before` into `after`.

    `name` makes ids for new parts. Raises InvalidGenome when the change has no mirror image.
    """
    old = {part.id: part for part in (*before.segments, *before.organs)}
    changed = {p.id for p in (*after.segments, *after.organs) if old.get(p.id) != p}
    lost = old.keys() - {part.id for part in (*after.segments, *after.organs)}
    after = _drop(after, {twins.segments.get(i) or twins.organs.get(i) for i in lost})

    parents = {s.id: s.parent for s in after.segments}
    side = dict(twins.segments)  # grows with the new segments
    segments = {s.id: s for s in after.segments}
    heading = after.heading

    def leads(segment: str) -> bool:
        """Whether this one is copied onto its twin, rather than the reverse."""
        while segment is not None:
            if segment in changed:
                return True
            segment = parents[segment]
        return False

    def frames() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return rest_frames(replace(after, segments=tuple(segments.values()), heading=heading))

    def reflection(segment: str) -> np.ndarray:
        """Turns directions seen from a segment into their mirror images, seen from its twin."""
        now = frames()
        return now[side[segment]][1].T @ MIRROR @ now[segment][1]

    def flat(s: Segment) -> Joint:
        """The joint of a segment that lies in the middle, whatever its parent does."""
        frame = frames()[s.parent][1]
        return _flatten(s.joint, frame.T @ MIRROR @ frame)

    def alone(s: Segment) -> bool:
        """Whether a new segment is its own mirror image."""
        now = frames()
        known = [p for p in after.segments if p.id in twins.segments]
        frame = now[s.parent][1]
        return abs(now[s.id][0][1] - _middle(known, now)) < CLOSE and _same(
            _reflect(s.joint, frame.T @ MIRROR @ frame), s.joint, at=False
        )

    for s in after.segments:
        s = segments[s.id]
        if s.id not in side:  # new
            if s.parent not in side:
                raise InvalidGenome("no mirror image")
            if alone(s):
                side[s.id] = s.id
                segments[s.id] = replace(s, joint=flat(s))
                continue
            joint = _reflect(s.joint, reflection(s.parent))
            twin = replace(s, id=name("segment"), parent=side[s.parent], joint=joint)
            segments[twin.id] = twin
            parents[twin.id] = twin.parent
            side |= {s.id: twin.id, twin.id: s.id}
            changed.add(s.id)
            continue
        twin = segments[side[s.id]]
        if twin.id == s.id:
            if s.id in changed and s.joint:
                segments[s.id] = replace(s, joint=flat(s))
        elif s.parent == twin.id:  # the hinge itself is in the middle
            if s.id in changed and s.joint != old[s.id].joint:
                joint, turned = _rehinge(old[s.id].joint, s.joint)
                segments[s.id] = replace(s, joint=joint)
                heading -= turned / 2
            if s.id in changed:
                segments[twin.id] = replace(twin, length=s.length, radius=s.radius)
        elif twin.parent == s.id:
            if s.id in changed:
                segments[twin.id] = replace(twin, length=s.length, radius=s.radius)
        elif leads(s.id) and not (leads(twin.id) and twin.id in changed):
            joint = _reflect(s.joint, reflection(s.parent)) if s.joint else None
            segments[twin.id] = replace(twin, length=s.length, radius=s.radius, joint=joint)

    for s in after.segments:  # their parents may have turned since
        if s.joint and s.id in side and side[s.id] == s.id and side[s.parent] != s.parent:
            segments[s.id] = replace(segments[s.id], joint=flat(segments[s.id]))
    after = replace(after, segments=_parents_first(segments), heading=round(heading, 3))

    def moved(end: Attachment) -> Attachment:
        return _reflect(replace(end, segment=side[end.segment]), reflection(end.segment))

    organs = {o.id: o for o in after.organs}
    for organ in after.organs:
        twin, fresh = twins.organs.get(organ.id), organ.id not in old
        if not isinstance(organ, Muscle):
            if fresh and offset(after, organ.on) > CENTERED:
                twin = name(organ.type)
                organs[twin] = replace(organ, id=twin, on=moved(organ.on))
            elif not fresh and organ.id in changed and twin == organ.id:
                organs[twin] = replace(organ, on=_midway(organ.on, moved(organ.on)))
            elif not fresh and twin != organ.id:
                if organ.id in changed or (leads(organ.on.segment) and twin not in changed):
                    organs[twin] = replace(organ, id=twin, on=moved(organ.on))
            continue
        touched = organ.id in changed or any(leads(end.segment) for end in organ.ends)
        start, end = moved(organ.start), moved(organ.end)
        if twin == organ.id or (fresh and _same(start, organ.end)):
            if start.segment == organ.end.segment != organ.start.segment:  # from twin to twin
                organs[organ.id] = replace(organ, end=start)
            else:  # along the middle
                middle = _midway(organ.start, start), _midway(organ.end, end)
                organs[organ.id] = replace(organ, start=middle[0], end=middle[1])
        elif fresh and _same(start, organ.start) and _same(end, organ.end):
            middle = _midway(organ.start, start), _midway(organ.end, end)
            organs[organ.id] = replace(organ, start=middle[0], end=middle[1])
        elif fresh:
            twin = name("muscle")
            organs[twin] = replace(organ, id=twin, start=start, end=end)
        elif touched and twin not in changed:
            organs[twin] = replace(organs[twin], force=organ.force, start=start, end=end)
    result = replace(after, organs=tuple(organs.values()))
    if Symmetry.of(result) is None:
        raise InvalidGenome("no mirror image")
    return result


def offset(genome: Genome, spot: Attachment) -> float:
    """Distance from a spot to the plane that separates left from right."""
    return _offsets(genome, [spot])[0]


def center(genome: Genome, spots: list[Attachment]) -> Attachment:
    """The spot closest to the plane that separates left from right."""
    offsets = _offsets(genome, spots)
    return spots[offsets.index(min(offsets))]


def middle_joints(genome: Genome) -> list[tuple[str, float]]:
    """Places, by segment, where a new one could grow in the middle."""
    spots = [Attachment(s.id, at, None) for s in genome.segments for at in (0.0, 0.5, 1.0)]
    offsets = _offsets(genome, spots)
    return [(p.segment, p.at) for p, far in zip(spots, offsets, strict=True) if far < CLOSE]


def _offsets(genome: Genome, spots: Sequence[Attachment]) -> list[float]:
    by_id, frames = {s.id: s for s in genome.segments}, rest_frames(genome)
    middle = _middle(genome.segments, frames)

    def across(spot: Attachment) -> float:
        origin, frame = frames[spot.segment]
        return (origin + frame @ locate(by_id[spot.segment], spot))[1]

    return [abs(across(spot) - middle) for spot in spots]


def _middle(segments: Sequence[Segment], frames: dict) -> float:
    masses = np.array([s.mass for s in segments])
    centers = [np.mean(_tips(s, *frames[s.id]), axis=0)[1] for s in segments]
    return float(masses @ centers / masses.sum())


def _reflect(part: Joint | Attachment, turn: np.ndarray) -> Joint | Attachment:
    """`turn` may reverse a segment: its start is then the twin's end."""
    at = round(1 - part.at, 4) if turn[0, 0] < 0 else part.at
    if isinstance(part, Attachment):
        if part.side is None:
            return replace(part, at=at)
        angle = math.radians(part.side)
        _, y, z = turn @ [0, math.sin(angle), math.cos(angle)]
        return replace(part, at=at, side=round(math.degrees(math.atan2(y, z)), 2))
    # A hinge axis stands for a rotation: its mirror image turns the other way.
    return replace(
        part, at=at, direction=_unit(turn @ part.direction), axis=_unit(-turn @ part.axis)
    )


def _flatten(joint: Joint, turn: np.ndarray) -> Joint:
    """Keep a limb that lies in the middle there."""
    image = _reflect(joint, turn)
    direction = np.add(joint.direction, image.direction)
    axis = np.add(joint.axis, image.axis)
    if np.linalg.norm(direction) < 0.1 or np.linalg.norm(axis) < 0.1:
        raise InvalidGenome("no mirror image")
    return replace(joint, direction=_unit(direction), axis=_unit(axis))


def _rehinge(old: Joint, new: Joint) -> tuple[Joint, float]:
    """A hinge between two twins keeps its place and axis; returns how far it opened, in degrees."""
    axis = np.array(old.axis) / np.linalg.norm(old.axis)
    first, second = (np.array(j.direction) - axis * (axis @ j.direction) for j in (old, new))
    if np.linalg.norm(second) < 0.1:
        raise InvalidGenome("no mirror image")
    angle = math.atan2(axis @ np.cross(first, second), first @ second)
    joint = replace(new, at=old.at, axis=old.axis, direction=_unit(second))
    return joint, math.degrees(angle) * float(np.sign(axis[2]))


def _midway(a: Attachment, b: Attachment) -> Attachment:
    if a.side is None:
        return replace(a, at=round((a.at + b.at) / 2, 4))
    first, second = math.radians(a.side), math.radians(b.side)
    side = math.atan2(math.sin(first) + math.sin(second), math.cos(first) + math.cos(second))
    return replace(a, at=round((a.at + b.at) / 2, 4), side=round(math.degrees(side), 2))


def _same(a: Joint | Attachment, b: Joint | Attachment, at: bool = True) -> bool:
    if isinstance(a, Attachment):
        return (
            a.segment == b.segment
            and abs(a.at - b.at) < 0.05
            and abs(math.remainder(a.side - b.side, 360)) < 15
        )
    alike = np.dot(a.direction, b.direction) / np.linalg.norm(b.direction) > 0.98
    return alike and not (at and abs(a.at - b.at) >= 0.05)


def _unit(vector: np.ndarray) -> tuple[float, float, float]:
    return tuple(round(float(v), 5) for v in np.asarray(vector) / np.linalg.norm(vector))


def _drop(genome: Genome, parts: set[str | None]) -> Genome:
    """Remove parts, everything that grows on them and the organs they carry."""
    gone = set(parts)
    for s in genome.segments:
        if s.parent in gone:
            gone.add(s.id)
    return replace(
        genome,
        segments=tuple(s for s in genome.segments if s.id not in gone),
        organs=tuple(
            o
            for o in genome.organs
            if o.id not in gone and all(e.segment not in gone for e in o.ends)
        ),
    )


def _parents_first(segments: dict[str, Segment]) -> tuple[Segment, ...]:
    ordered: dict[str, Segment] = {}
    while len(ordered) < len(segments):
        for s in segments.values():
            if s.id not in ordered and (s.parent is None or s.parent in ordered):
                ordered[s.id] = s
    return tuple(ordered.values())
