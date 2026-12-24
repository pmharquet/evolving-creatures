"""Random changes that turn a parent's genome into a child's.

Parts that survive keep their id; new ones are named after the child that invented them, so an
id never means two different things within a lineage.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .body import check_body
from .genome import (
    Attachment,
    Brain,
    Genome,
    InvalidGenome,
    Joint,
    Muscle,
    Organ,
    Reserve,
    Segment,
)
from .symmetry import Symmetry, center, echo

COUNTS = (0.6, 0.3, 0.1)  # chances of 1, 2 and 3 mutations
ATTEMPTS = 100
SYMMETRY = 0.9  # share of mutations repeated on the other side, while the body is symmetric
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

    def scale(self, value: float, limits: tuple[float, float], spread: float = 0.2) -> float:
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
        segment, muscle, joint, heading = (0.35, 0.3, 0.3, 0.05)
        choice = self.rng.choice(4, p=(segment, muscle, joint, heading))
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
        return replace(genome, heading=self.shift(genome.heading, 15, -180, 180))

    def _nudge(self, end: Attachment) -> Attachment:
        at, side = self.shift(end.at, 0.08, 0, 1), end.side + self.rng.normal(0, 20)
        return replace(end, at=at, side=round((side + 180) % 360 - 180, 1))

    def _tune_joint(self, joint: Joint) -> Joint:
        low, high = self.shift(joint.min, 8, -120, 0), self.shift(joint.max, 8, 0, 120)
        if high - low < MIN_RANGE:
            low, high = joint.min, joint.max
        return Joint(
            axis=self.turn(joint.axis, 0.15),
            direction=self.turn(joint.direction, 0.15),
            at=self.shift(joint.at, 0.05, 0, 1),
            min=low,
            max=high,
            spring=self.scale(joint.spring, SPRINGS, 0.3),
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
            length=round(self.rng.uniform(0.15, 0.6), 3),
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

    def add_brain(self, genome: Genome) -> Genome:
        return self._add_organ(genome, Brain, "brain")

    def add_reserve(self, genome: Genome) -> Genome:
        return self._add_organ(genome, Reserve, "reserve")

    def _add_organ(self, genome: Genome, kind: type, name: str) -> Genome:
        """On a symmetric body, in the middle or by pairs: a weight on one side makes it turn."""
        spots = [
            Attachment(
                self.pick(genome.segments).id,
                round(self.rng.random(), 3),
                round(self.rng.uniform(-180, 180), 1),
            )
            for _ in range(300)
        ]
        on = center(genome, spots) if self.rng.random() < 0.5 else spots[0]
        return replace(genome, organs=(*genome.organs, kind(self.name(name), on)))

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
    Mutator.add_brain: 6,
    Mutator.add_reserve: 6,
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
            changed = kind(mutator, genome)
            if twins and mutator.rng.random() < SYMMETRY:
                changed = echo(genome, changed, twins, mutator.name)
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
        return replace(part, side=-part.side)
    (ax, ay, az), (dx, dy, dz) = part.axis, part.direction
    return replace(part, axis=(-ax, ay, -az), direction=(dx, -dy, dz))


def _flip_top(part: Joint | Attachment) -> Joint | Attachment:
    """Mirror top and bottom."""
    if isinstance(part, Attachment):
        return replace(part, side=math.remainder(180 - part.side, 360))
    (ax, ay, az), (dx, dy, dz) = part.axis, part.direction
    return replace(part, axis=(-ax, -ay, az), direction=(dx, dy, -dz))
