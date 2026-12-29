"""Random bodies, and the random changes that turn a parent's genome into a child's.

Both only know how to change, add or remove a block, a muscle or a sense: nothing here has
heard of legs, heads, left or right. Parts that survive keep their id; new ones are named
after the child that invented them, so an id never means two things within a lineage.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .anatomy import lever, outward, rest_turn
from .body import check_body
from .genome import (
    Balance,
    Block,
    Eye,
    Genome,
    InvalidGenome,
    Joint,
    Muscle,
    Sense,
    Touch,
    Vector,
)

COUNTS = (0.6, 0.3, 0.1)  # chances of 1, 2 and 3 mutations
ATTEMPTS = 100
FOUNDER_BLOCKS = (2, 7)  # how many a random body may start with
FOUNDER_SENSES = (1, 3)
NEW_SIZE = ((0.10, 0.45), (0.05, 0.22), (0.05, 0.22))  # m; length, width, height
SIZE = ((0.05, 1.0), (0.03, 0.4), (0.03, 0.4))
# How large a new block is, next to those of founders. At full size it jammed or weighed down the
# gait it joined: of 32 children none came near its parent, against 11 with small blocks.
BUD = 0.4
# How large a copied limb is, next to the first one. At full size, six copies on a champion that ate
# 10 times ate 2 to 3 times after one life, and 6.5 times at half size. Giving their muscles the
# commands of the first ones made it worse: 6.0 times, and 2.2 instead of 3.2 at full size.
COPY = 0.5
# Spread of the size of a block from parent to child, all dimensions together. Before any learning,
# a gait keeps 70% of its distance when a block changes by a quarter, but 15% when it grows by 1.7.
GROWTH = 0.25
LARGE_CHANGES = (2, 4)  # how many make an overhaul
RESHAPE = 0.5  # spread of each dimension in an overhaul: it often doubles or halves
SPRINGS = (0.1, 500.0)
FORCES = (20.0, 10_000.0)
# Of a new muscle: how many times it could hold the whole body up at the middle of the block.
# Below 3, the random bodies we tried hardly moved.
STRENGTH = (3.0, 20.0)
RETURN = (0.05, 0.5)  # spring of a new joint, as a share of the pull of its muscles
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

    def between(self, low: float, high: float) -> float:
        """Any order of magnitude between both is as likely."""
        return float(np.exp(self.rng.uniform(math.log(low), math.log(high))))

    def scale(self, value: float, limits: tuple[float, float], spread: float = 0.15) -> float:
        return round(float(np.clip(value * self.rng.lognormal(0, spread), *limits)), 4)

    def shift(self, value: float, spread: float, low: float, high: float) -> float:
        return round(float(np.clip(value + self.rng.normal(0, spread), low, high)), 4)

    def around(self, angle: float, spread: float) -> float:
        return round((angle + self.rng.normal(0, spread) + 180) % 360 - 180, 1)

    def turn(self, vector: Vector, spread: float) -> Vector:
        """A unit vector pointing near `vector`."""
        moved = np.array(vector, float) / np.linalg.norm(vector) + self.rng.normal(0, spread, 3)
        return tuple(round(float(v), 4) for v in moved / np.linalg.norm(moved))

    def place(self, near: Vector | None = None) -> Vector:
        """Somewhere on the surface of a block, or a little further along it."""
        if near is None:
            at = self.rng.uniform(-1, 1, 3)
            at[self.rng.integers(3)] = self.pick((-1.0, 1.0))
        else:
            at = np.array(near) + self.rng.normal(0, 0.12, 3)
            at = np.clip(at / np.abs(at).max(), -1, 1)
        return tuple(round(float(v), 4) for v in at)

    # Each mutation takes a genome and returns a changed one, or raises InvalidGenome.

    def tune(self, genome: Genome) -> Genome:
        # A block, a muscle, a joint, a sense, or the way the body faces at birth.
        weights = np.array([0.6, 0.3, 0.3, 0.1 if genome.senses else 0, 0.05])
        choice = self.rng.choice(5, p=weights / weights.sum())
        if choice == 0:
            growth = self.rng.lognormal(0, GROWTH)
            size = tuple(growth * self.rng.lognormal(0, 0.15, 3))
            return _resize(genome, self.pick(genome.blocks), size)
        if choice == 1:
            old = self.pick(genome.muscles)
            new = replace(
                old,
                force=self.scale(old.force, FORCES),
                start=self.shift(old.start, 0.08, 0, 1),
                end=self.shift(old.end, 0.08, 0, 1),
                side=self.around(old.side, 15),
            )
            return _swap(genome, old, new)
        if choice == 2:
            old = self.pick(genome.blocks[1:])
            return _swap(genome, old, replace(old, joint=self._tune_joint(old.joint)))
        if choice == 3:
            old = self.pick(genome.senses)
            if isinstance(old, Eye) and self.rng.random() < 0.7:
                new = replace(old, at=self.place(old.at), turn=self.around(old.turn, 20))
            else:
                new = replace(old, block=self.pick(genome.blocks).id)
            return _swap(genome, old, new)
        return replace(genome, heading=self.around(genome.heading, 10))

    def _tune_joint(self, joint: Joint) -> Joint:
        low, high = self.shift(joint.min, 6, -120, 0), self.shift(joint.max, 6, 0, 120)
        if high - low < MIN_RANGE:
            low, high = joint.min, joint.max
        return Joint(
            at=self.place(joint.at),
            direction=self.turn(joint.direction, 0.1),
            axis=self.turn(joint.axis, 0.1),
            roll=self.around(joint.roll, 8),
            min=low,
            max=high,
            spring=self.scale(joint.spring, SPRINGS, 0.25),
        )

    def add_block(self, genome: Genome) -> Genome:
        """A bud, which later mutations may enlarge."""
        grown = self.add_large_block(genome)
        return _resize(grown, grown.blocks[-1], (BUD, BUD, BUD))

    def add_large_block(self, genome: Genome) -> Genome:
        """Always with two opposed muscles: a muscle pulls and cannot push back."""
        parent, at = self.pick(genome.blocks), self.place()
        away = outward(at)
        direction = away + 0.6 * self.rng.normal(size=3) * (away == 0)
        axis = np.cross(direction, self.rng.normal(size=3))  # along the block, it would not swing
        block = Block(
            id=self.name("block"),
            size=tuple(round(self.between(*limits), 3) for limits in NEW_SIZE),
            parent=parent.id,
        )
        joint = Joint(
            at=at,
            direction=self.turn(direction, 0),
            axis=self.turn(axis, 0),
            roll=round(self.rng.uniform(-180, 180), 1),
            min=-round(self.rng.uniform(20, 70), 1),
            max=round(self.rng.uniform(20, 70), 1),
        )
        block = replace(block, joint=joint)
        grown = replace(genome, blocks=(*genome.blocks, block))
        torque, side = self._torque(grown, block), self.rng.uniform(-180, 180)
        spring = round(float(np.clip(self.between(*RETURN) * torque, *SPRINGS)), 3)
        grown = _swap(grown, block, replace(block, joint=replace(joint, spring=spring)))
        for way in (side, side + 180):
            grown = self._connect(grown, grown.blocks[-1], torque, way)
        return grown

    def add_muscle(self, genome: Genome) -> Genome:
        block, side = self.pick(genome.blocks[1:]), self.rng.uniform(-180, 180)
        return self._connect(genome, block, self._torque(genome, block), side)

    def _torque(self, genome: Genome, block: Block) -> float:
        """Newton meters of a new muscle."""
        return self.between(*STRENGTH) * genome.mass * 9.81 * block.size[0] / 2

    def _connect(self, genome: Genome, block: Block, torque: float, side: float) -> Genome:
        muscle = Muscle(
            id=self.name("muscle"),
            block=block.id,
            start=round(self.rng.uniform(0.2, 0.9), 3),
            end=round(self.rng.uniform(0.4, 0.95), 3),
            side=self.around(side, 15),
            force=1.0,
        )
        force = np.clip(torque / lever(genome, muscle), *FORCES)
        muscle = replace(muscle, force=round(float(force)))
        return replace(genome, muscles=(*genome.muscles, muscle))

    def copy_limb(self, genome: Genome) -> Genome:
        """A small copy of a block and of all it carries, on the same block as the first.

        Animals repeat their parts this way. It is a mirror image of the first, across any of the
        three middles of the block that holds both, or it grows anywhere else on it.
        """
        first = self.pick(genome.blocks[1:])
        names = {first.id: self.name("block")}
        for block in genome.blocks:
            if block.parent in names:
                names[block.id] = self.name("block")
        across = self.rng.integers(4)
        mirror, at = across < 3, self.place()
        blocks, muscles = [], []
        for block in genome.blocks:
            if block.id not in names:
                continue
            joint = block.joint
            if mirror:
                joint = _mirrored(block, across if block is first else 1)
            elif block is first:
                joint = replace(joint, at=at, direction=self.turn(outward(at), 0.2))
            parent = names.get(block.parent, block.parent)
            blocks.append(replace(block, id=names[block.id], parent=parent, joint=joint))
            for old in genome.muscles_of(block):
                side = self.around(180 - old.side, 0) if mirror else old.side
                new = replace(old, id=self.name("muscle"), block=names[block.id], side=side)
                muscles.append(new)
        grown = replace(
            genome, blocks=(*genome.blocks, *blocks), muscles=(*genome.muscles, *muscles)
        )
        for name in names.values():
            block = next(b for b in grown.blocks if b.id == name)
            grown = _resize(grown, block, (COPY, COPY, COPY))
        return grown

    def add_sense(self, genome: Genome) -> Genome:
        kind, block = self.pick((Eye, Balance, Touch)), self.pick(genome.blocks).id
        sense: Sense = kind(self.name(kind.type), block, *([self.place()] if kind is Eye else []))
        return replace(genome, senses=(*genome.senses, sense))

    def remove(self, genome: Genome) -> Genome:
        """A muscle, a sense, or a block that carries no other, with what is on it."""
        carriers = {b.parent for b in genome.blocks}
        ends = [b for b in genome.blocks[1:] if b.id not in carriers]
        return _without(genome, {self.pick((*genome.muscles, *genome.senses, *ends)).id})

    def cut(self, genome: Genome) -> Genome:
        """A block and all the blocks it carries."""
        gone = {self.pick(genome.blocks[1:]).id}
        for _ in genome.blocks:
            gone |= {b.id for b in genome.blocks if b.parent in gone}
        return _without(genome, gone)

    def reshape(self, genome: Genome) -> Genome:
        """Another size and other proportions altogether."""
        by = tuple(self.rng.lognormal(0, RESHAPE, 3))
        return _resize(genome, self.pick(genome.blocks), by)


Mutation = Callable[[Mutator, Genome], Genome]
SHARES: dict[Mutation, float] = {
    Mutator.tune: 52,
    Mutator.add_block: 9,
    Mutator.copy_limb: 10,
    Mutator.add_muscle: 9,
    Mutator.add_sense: 8,
    Mutator.remove: 9,
    Mutator.cut: 3,
}
OVERHAUL: dict[Mutation, float] = {
    Mutator.add_large_block: 1,
    Mutator.cut: 1,
    Mutator.reshape: 1,
}


def founder(name: str, rng: np.random.Generator, generation: int = 0) -> Genome:
    """A random body: one block, then others wherever they fit."""
    mutator = Mutator(name, rng)
    for _ in range(ATTEMPTS):
        size = tuple(round(mutator.between(*limits), 3) for limits in NEW_SIZE)
        heading = round(rng.uniform(-180, 180), 1)
        block = Block(mutator.name("block"), size)
        genome = Genome(name, (block,), generation=generation, heading=heading)
        steps = [Mutator.add_large_block] * (rng.integers(*FOUNDER_BLOCKS) - 1)
        steps += [Mutator.add_sense] * rng.integers(*FOUNDER_SENSES, endpoint=True)
        for step in steps:
            genome = genome and _attempt(mutator, step, genome)
        if genome:
            return genome
    raise InvalidGenome(f"{name}: no random body holds together")


def mutate(
    parent: Genome, child: str, rng: np.random.Generator, generation: int
) -> tuple[Genome, list[str]]:
    """A viable child of `parent`, one to three mutations away, and the names of these."""
    return _vary(parent, child, rng, generation, SHARES, lambda: 1 + rng.choice(3, p=COUNTS))


def overhaul(
    parent: Genome, child: str, rng: np.random.Generator, generation: int
) -> tuple[Genome, list[str]]:
    """A viable body made from that of `parent` by a few large changes, and the names of these."""

    def count() -> int:
        return rng.integers(*LARGE_CHANGES, endpoint=True)

    return _vary(parent, child, rng, generation, OVERHAUL, count)


def _vary(
    parent: Genome,
    child: str,
    rng: np.random.Generator,
    generation: int,
    shares: dict[Mutation, float],
    count: Callable[[], int],
) -> tuple[Genome, list[str]]:
    kinds, weights = list(shares), np.array(list(shares.values()), float)
    weights /= weights.sum()
    mutator = Mutator(child, rng)
    for _ in range(ATTEMPTS):
        drawn = rng.choice(len(kinds), size=count(), p=weights)
        genome = replace(parent, id=child, parent=parent.id, generation=generation)
        for kind in drawn:
            genome = genome and _attempt(mutator, kinds[kind], genome)
        if genome:
            return genome, [kinds[kind].__name__ for kind in drawn]
    raise InvalidGenome(f"{parent.id} has no viable child")


def _attempt(mutator: Mutator, kind: Mutation, genome: Genome) -> Genome | None:
    """Insist a little on each kind: the hard ones would otherwise become much rarer."""
    for _ in range(ATTEMPTS // 5):
        try:
            changed = kind(mutator, genome)
            check_body(changed)
        except InvalidGenome:
            continue
        return changed
    return None


def _resize(genome: Genome, block: Block, by: Vector) -> Genome:
    """Multiply the length, width and height of a block; its muscles and spring follow.

    As in animals, a muscle is as strong as its section is wide.
    """
    size = tuple(
        round(float(np.clip(old * factor, *limits)), 4)
        for old, factor, limits in zip(block.size, by, SIZE, strict=True)
    )
    growth = (math.prod(size) / math.prod(block.size)) ** (1 / 3)
    joint = block.joint
    if joint:
        spring = round(float(np.clip(joint.spring * growth**3, *SPRINGS)), 3)
        joint = replace(joint, spring=spring)
    for muscle in genome.muscles_of(block):
        force = round(float(np.clip(muscle.force * growth**2, *FORCES)), 4)
        genome = _swap(genome, muscle, replace(muscle, force=force))
    return _swap(genome, block, replace(block, size=size, joint=joint))


def _without(genome: Genome, gone: set[str]) -> Genome:
    """Blocks leave with the muscles and senses they hold."""
    smaller = replace(
        genome,
        blocks=tuple(b for b in genome.blocks if b.id not in gone),
        muscles=tuple(m for m in genome.muscles if gone.isdisjoint((m.id, m.block))),
        senses=tuple(s for s in genome.senses if gone.isdisjoint((s.id, s.block))),
    )
    if not smaller.muscles:
        raise InvalidGenome("nothing left to move")
    return smaller


def _mirrored(block: Block, across: int) -> Joint:
    """The joint of a block's mirror image: `across` is the axis of its parent that is reversed.
    Within the image, left and right are swapped."""
    joint, there, here = block.joint, np.ones(3), np.array([1, -1, 1])
    there[across] = -1
    turn = there[:, None] * rest_turn(block) * here
    straight = rest_turn(
        replace(block, joint=replace(joint, direction=tuple(turn[:, 0]), roll=0.0))
    )
    rolled = straight.T @ turn
    return replace(
        joint,
        at=tuple(float(v) for v in there * joint.at),
        direction=tuple(round(float(v), 4) for v in turn[:, 0]),
        axis=tuple(round(float(v), 4) for v in -there * joint.axis),
        roll=round(math.degrees(math.atan2(rolled[2, 1], rolled[1, 1])), 1),
    )


def _swap(genome: Genome, old, new) -> Genome:
    def swapped(parts: tuple) -> tuple:
        return tuple(new if part is old else part for part in parts)

    return replace(
        genome,
        blocks=swapped(genome.blocks),
        muscles=swapped(genome.muscles),
        senses=swapped(genome.senses),
    )
