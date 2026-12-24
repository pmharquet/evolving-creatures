"""Random changes that turn a parent's genome into a child's.

Parts that survive keep their id; new ones are named after the child that invented them, so an
id never means two different things within a lineage.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .body import check_body, rest_frames
from .genome import (
    Attachment,
    Brain,
    Ear,
    Eye,
    Fin,
    Float,
    Genome,
    InvalidGenome,
    Joint,
    Memory,
    Muscle,
    Organ,
    Reserve,
    Segment,
    Skin,
)
from .housing import SPARE, settle
from .symmetry import Symmetry, center, echo, middle_joints

COUNTS = (0.6, 0.3, 0.1)  # chances of 1, 2 and 3 mutations
ATTEMPTS = 100
SYMMETRY = 0.9  # share of mutations repeated on the other side, while the body is symmetric
OWN_BODY = 0.5  # share of new organs that come with a segment of their own
MOVE_OUT = 0.3  # share of changed organs that move to another segment
LENGTHS = (0.1, 1.2)
RADII = (0.02, 0.12)
SPRINGS = (0.5, 40.0)
FORCES = (30.0, 1500.0)
MIN_RANGE = 20.0  # degrees


class Mutator:
    """Applies mutations to one child, and names the parts it creates."""

    def __init__(self, child: str, rng: np.random.Generator):
        self.child, self.rng, self.created = child, rng, 0

    def name(self, kind: str) -> str:
        self.created += 1
        return f"{kind}-{self.child}-{self.created}"

    def pick(self, items):
        if not items:
            raise InvalidGenome("nothing to mutate")
        return items[self.rng.integers(len(items))]

    def scale(self, value: float, limits: tuple[float, float], spread: float = 0.12) -> float:
        return round(float(np.clip(value * self.rng.lognormal(0, spread), *limits)), 4)

    def shift(self, value: float, spread: float, low: float, high: float) -> float:
        return round(float(np.clip(value + self.rng.normal(0, spread), low, high)), 4)

    def turn(self, vector, spread: float) -> tuple[float, float, float]:
        """A unit vector pointing near `vector`."""
        unit = np.array(vector, float) / np.linalg.norm(vector)
        moved = unit + self.rng.normal(0, spread, 3)
        return tuple(round(float(v), 4) for v in moved / np.linalg.norm(moved))

    def attachment(self, segment: str) -> Attachment:
        at, side = self.rng.uniform(0.1, 0.9), self.rng.uniform(-180, 180)
        return Attachment(segment, round(at, 3), round(side, 1))

    # Each mutation takes a genome and returns a changed one, or raises InvalidGenome.

    def tune(self, genome: Genome) -> Genome:
        organs = [o for o in genome.organs if not isinstance(o, Muscle)]
        # A segment, a muscle, a joint, the heading, or another organ.
        weights = np.array([0.35, 0.3, 0.3, 0.05, 0.15 if organs else 0])
        choice = self.rng.choice(5, p=weights / weights.sum())
        if choice == 0:
            old = self.pick(genome.segments)
            length, radius = self.scale(old.length, LENGTHS), self.scale(old.radius, RADII)
            return _swap(genome, old, replace(old, length=length, radius=radius))
        if choice == 1:
            old = self.pick(genome.muscles)
            return _swap(
                genome,
                old,
                replace(
                    old,
                    force=self.scale(old.force, FORCES),
                    start=self._nudge(old.start),
                    end=self._nudge(old.end),
                ),
            )
        if choice == 2:
            old = self.pick(genome.segments[1:])
            return _swap(genome, old, replace(old, joint=self._tune_joint(old.joint)))
        if choice == 3:
            return replace(genome, heading=self.shift(genome.heading, 10, -180, 180))
        old = self.pick(organs)
        if self.rng.random() < MOVE_OUT:
            home = self.pick([s.id for s in genome.segments if s.id != old.on.segment])
            on = replace(old.on, segment=home, at=round(self.rng.random(), 3))
            return _swap(genome, old, replace(old, on=on))
        new = replace(old, on=self._nudge(old.on))
        if isinstance(old, Eye):
            new = replace(new, aim=self.shift(old.aim, 15, -180, 180))
        return _swap(genome, old, new)

    def _nudge(self, end: Attachment) -> Attachment:
        end = replace(end, at=self.shift(end.at, 0.05, 0, 1))
        if end.side is None:
            return end
        side = end.side + self.rng.normal(0, 12)
        return replace(end, side=round((side + 180) % 360 - 180, 1))

    def _tune_joint(self, joint: Joint) -> Joint:
        low, high = self.shift(joint.min, 6, -120, 0), self.shift(joint.max, 6, 0, 120)
        if high - low < MIN_RANGE:
            low, high = joint.min, joint.max
        return Joint(
            axis=self.turn(joint.axis, 0.1),
            direction=self.turn(joint.direction, 0.1),
            at=self.shift(joint.at, 0.05, 0, 1),
            min=low,
            max=high,
            spring=self.scale(joint.spring, SPRINGS, 0.2),
        )

    def add_segment(self, genome: Genome) -> Genome:
        """A new segment always comes with a muscle, or it would be dead weight."""
        parent = self.pick(genome.segments)
        direction = self.rng.normal(size=3)
        axis = np.cross(direction, self.rng.normal(size=3))  # a hinge along the limb is useless
        reach = float(self.rng.uniform(30, 70))
        joint = Joint(
            axis=self.turn(axis, 0),
            direction=self.turn(direction, 0),
            at=float(self.pick((0.0, 1.0, round(self.rng.uniform(0.1, 0.9), 3)))),
            min=round(-reach, 1),
            max=round(reach, 1),
            spring=round(self.rng.uniform(1, 6), 2),
        )
        segment = Segment(
            id=self.name("segment"),
            length=round(self.rng.uniform(0.15, 0.5), 3),
            radius=round(float(np.clip(parent.radius * self.rng.uniform(0.6, 1), *RADII)), 4),
            parent=parent.id,
            joint=joint,
        )
        grown = replace(genome, segments=(*genome.segments, segment))
        return self._connect(grown, parent.id, segment.id)

    def add_muscle(self, genome: Genome) -> Genome:
        """Across one joint, or two so that muscles can couple distant segments."""
        parents = {s.id: s.parent for s in genome.segments}
        pairs = [(p, s) for s, p in parents.items() if p]
        pairs += [(parents[p], s) for p, s in pairs if parents[p]]
        return self._connect(genome, *self.pick(pairs))

    def _connect(self, genome: Genome, first: str, second: str) -> Genome:
        muscle = Muscle(
            id=self.name("muscle"),
            start=self.attachment(first),
            end=self.attachment(second),
            force=round(self.rng.uniform(80, 350)),
        )
        return replace(genome, organs=(*genome.organs, muscle))

    def add_sensor(self, genome: Genome) -> Genome:
        return self._add_organ(genome, self.pick((Eye, Ear, Skin)))

    def add_brain(self, genome: Genome) -> Genome:
        return self._add_organ(genome, self.pick((Brain, Memory)))

    def add_support(self, genome: Genome) -> Genome:
        return self._add_organ(genome, self.pick((Reserve, Fin, Float)))

    def _add_organ(self, genome: Genome, kind: type) -> Genome:
        """In one of the segments, or in a new one made for it: evolution then sorts them out."""
        organ = kind(self.name(kind.type), Attachment(genome.segments[0].id, 0.5, None))
        if kind is Eye:
            organ = replace(organ, aim=round(self.rng.uniform(-180, 180), 1))
        if organ.volume and self.rng.random() < OWN_BODY:
            genome, home = self._new_body(genome, organ.volume)
            spots = [self._spot(home, organ) for _ in range(100)]
        else:
            spots = [self._spot(self.pick(genome.segments).id, organ) for _ in range(300)]
        # On a symmetric body, in the middle or by pairs: a weight on one side makes it turn.
        on = center(genome, spots) if self.rng.random() < 0.5 else spots[0]
        return replace(genome, organs=(*genome.organs, replace(organ, on=on)))

    def _spot(self, segment: str, organ: Organ) -> Attachment:
        side = None if organ.inside else round(self.rng.uniform(-180, 180), 1)
        return Attachment(segment, round(self.rng.random(), 3), side)

    def _new_body(self, genome: Genome, volume: float) -> tuple[Genome, str]:
        """A small segment on a stiff joint, without muscle, just big enough for one organ."""
        radius = round(self.rng.uniform(0.04, 0.09), 4)
        length = max(LENGTHS[0], SPARE * volume / (math.pi * radius**2))
        middle = middle_joints(genome)
        if middle and self.rng.random() < 0.5:
            parent, at = self.pick(middle)
            up = self.rng.uniform(-math.pi, math.pi)
            frame = rest_frames(genome)[parent][1]
            direction = frame.T @ [math.cos(up), 0, math.sin(up)]
            axis = frame.T @ [0, 1, 0]
        else:
            parent, at = self.pick(genome.segments).id, float(self.pick((0.0, 0.5, 1.0)))
            direction = self.rng.normal(size=3)
            axis = np.cross(direction, self.rng.normal(size=3))
        reach = round(self.rng.uniform(10, 40), 1)
        joint = Joint(
            axis=self.turn(axis, 0),
            direction=self.turn(direction, 0),
            at=at,
            min=-reach,
            max=reach,
            spring=round(self.rng.uniform(5, 30), 2),
        )
        segment = Segment(self.name("segment"), round(length, 4), radius, parent, joint)
        return replace(genome, segments=(*genome.segments, segment)), segment.id

    def mirror(self, genome: Genome) -> Genome:
        """Copy a limb to the other side of the segment that carries it."""
        root = self.pick(genome.segments[1:])
        limb = _descendants(genome, root.id)
        flip = self.pick((_flip_side, _flip_top))
        names = {s.id: self.name("segment") for s in genome.segments if s.id in limb}
        segments = [
            replace(s, id=names[s.id], parent=names.get(s.parent, s.parent), joint=flip(s.joint))
            for s in genome.segments
            if s.id in limb
        ]

        def moved(end: Attachment) -> Attachment:
            return replace(flip(end), segment=names.get(end.segment, end.segment))

        organs: list[Organ] = []
        for organ in genome.organs:
            if limb.isdisjoint(end.segment for end in organ.ends):
                continue
            name = self.name(organ.type)
            if isinstance(organ, Muscle):
                organs.append(
                    replace(organ, id=name, start=moved(organ.start), end=moved(organ.end))
                )
            else:
                organs.append(replace(organ, id=name, on=moved(organ.on)))
        return replace(
            genome,
            segments=(*genome.segments, *segments),
            organs=(*genome.organs, *organs),
        )

    def remove(self, genome: Genome) -> Genome:
        """Drop an organ, or a segment at the end of a limb with all it carries."""
        parents = {s.parent for s in genome.segments}
        ends = [s for s in genome.segments[1:] if s.id not in parents]
        part = self.pick((*genome.organs, *ends))
        organs = [o for o in genome.organs if o is not part]
        if isinstance(part, Segment):
            organs = [o for o in organs if all(e.segment != part.id for e in o.ends)]
        smaller = replace(
            genome,
            segments=tuple(s for s in genome.segments if s is not part),
            organs=tuple(organs),
        )
        if len(smaller.segments) < 2 or not smaller.muscles:
            raise InvalidGenome("nothing left to move")
        return smaller


Mutation = Callable[[Mutator, Genome], Genome]
SHARES: dict[Mutation, float] = {
    Mutator.tune: 50,
    Mutator.add_segment: 12,
    Mutator.add_muscle: 8,
    Mutator.add_sensor: 8,
    Mutator.add_brain: 6,
    Mutator.add_support: 6,
    Mutator.mirror: 4,
    Mutator.remove: 6,
}


def mutate(
    parent: Genome, child: str, rng: np.random.Generator, generation: int
) -> tuple[Genome, list[str]]:
    """A viable child of `parent`, one to three mutations away, and the names of these."""
    kinds, weights = list(SHARES), np.array(list(SHARES.values()), float)
    weights /= weights.sum()
    mutator = Mutator(child, rng)
    for _ in range(ATTEMPTS):
        drawn = rng.choice(len(kinds), size=1 + rng.choice(3, p=COUNTS), p=weights)
        genome = replace(parent, id=child, parent=parent.id, generation=generation)
        for kind in drawn:
            genome = genome and _attempt(mutator, kinds[kind], genome)
        if genome:
            return genome, [kinds[kind].__name__ for kind in drawn]
    raise InvalidGenome(f"{parent.id} has no viable child")


def _attempt(mutator: Mutator, kind: Mutation, genome: Genome) -> Genome | None:
    """Insist a little on each kind: the hard ones would otherwise become much rarer."""
    twins = Symmetry.of(genome)
    for _ in range(ATTEMPTS // 5):
        try:
            changed = settle(genome, kind(mutator, genome), RADII[1])
            if twins and mutator.rng.random() < SYMMETRY:
                changed = settle(genome, echo(genome, changed, twins, mutator.name), RADII[1])
                if Symmetry.of(changed) is None:
                    continue
            check_body(changed)
        except InvalidGenome:
            continue
        return changed
    return None


def _swap(genome: Genome, old: Segment | Organ, new: Segment | Organ) -> Genome:
    def swapped(parts: tuple) -> tuple:
        return tuple(new if part is old else part for part in parts)

    return replace(genome, segments=swapped(genome.segments), organs=swapped(genome.organs))


def _descendants(genome: Genome, root: str) -> set[str]:
    found = {root}
    for segment in genome.segments:  # parents come first
        if segment.parent in found:
            found.add(segment.id)
    return found


def _flip_side(part: Joint | Attachment) -> Joint | Attachment:
    """Mirror left and right. A hinge axis is a rotation, so its other two parts flip."""
    if isinstance(part, Attachment):
        if part.side is None:
            return part
        return replace(part, side=-part.side)
    (ax, ay, az), (dx, dy, dz) = part.axis, part.direction
    return replace(part, axis=(-ax, ay, -az), direction=(dx, -dy, dz))


def _flip_top(part: Joint | Attachment) -> Joint | Attachment:
    """Mirror top and bottom."""
    if isinstance(part, Attachment):
        if part.side is None:
            return part
        return replace(part, side=math.remainder(180 - part.side, 360))
    (ax, ay, az), (dx, dy, dz) = part.axis, part.direction
    return replace(part, axis=(-ax, -ay, az), direction=(dx, dy, -dz))
