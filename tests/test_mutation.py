import itertools

import numpy as np
import pytest

from creatures import BRANCHED, QUADRUPED
from evolving_creatures import mutation
from evolving_creatures.anatomy import middle, rest_frames, surface
from evolving_creatures.body import build_model, check_body
from evolving_creatures.genome import Genome, InvalidGenome
from evolving_creatures.mutation import SHARES, Mutator, founder, mutate, overhaul


def parts(genome: Genome) -> dict[str, type]:
    return {p.id: type(p) for p in (*genome.blocks, *genome.muscles, *genome.senses)}


def test_founders_are_varied_and_can_move():
    bodies = [founder(f"c{i}", np.random.default_rng(i)) for i in range(40)]
    for body in bodies:
        check_body(body)
        assert body.parent is None and body.senses
        # Two opposed muscles on every joint.
        assert all(len(body.muscles_of(block)) == 2 for block in body.blocks[1:])
    assert {len(b.blocks) for b in bodies} == {2, 3, 4, 5, 6}
    masses = np.array([b.mass for b in bodies])
    assert masses.max() > 5 * masses.min()


def test_lineages_stay_viable_and_varied():
    rng, seen, sizes = np.random.default_rng(0), set(), set()
    for lineage in range(6):
        genome = founder(f"f{lineage}", rng)
        for generation in range(1, 21):
            genome, applied = mutate(genome, f"c{lineage}x{generation}", rng, generation)
            seen |= set(applied)
            sizes.add(len(genome.blocks))
            assert Genome.from_json(genome.to_json()) == genome
            assert genome.generation == generation
            check_body(genome)
            assert build_model(genome).nu == len(genome.muscles) > 0
    assert seen == {kind.__name__ for kind in SHARES}
    assert max(sizes) >= 6


def test_new_blocks_are_small_copies_of_those_of_founders():
    small, large = (
        add(Mutator("c", np.random.default_rng(3)), BRANCHED)
        for add in (Mutator.add_block, Mutator.add_large_block)
    )
    bud, block = small.blocks[-1], large.blocks[-1]
    assert bud.joint.at == block.joint.at
    assert 0.05 < bud.mass / block.mass < 0.1
    for one, two in zip(small.muscles_of(bud), large.muscles_of(block), strict=True):
        assert 0.1 < one.force / two.force < 0.25
    assert small.blocks[:-1] == large.blocks[:-1] == BRANCHED.blocks


def test_a_bud_may_grow_or_shrink_with_its_muscles():
    rng, volumes = np.random.default_rng(4), []
    for lineage in range(12):
        mutator = Mutator(f"b{lineage}", rng)
        genome = mutator.add_block(BRANCHED)
        bud = genome.blocks[-1]
        for _ in range(60):
            genome = mutator.tune(genome)
        now = next(b for b in genome.blocks if b.id == bud.id)
        volumes.append(now.mass / bud.mass)
    assert max(volumes) > 3 and min(volumes) < 1


def test_a_copied_limb_brings_all_it_carries_as_a_mirror_image_or_elsewhere(monkeypatch):
    monkeypatch.setattr(mutation, "COPY", 1.0)  # easier to compare
    images = 0
    for seed in range(40):
        genome = Mutator("c", np.random.default_rng(seed)).copy_limb(QUADRUPED)
        count = len(QUADRUPED.blocks)
        assert genome.blocks[:count] == QUADRUPED.blocks
        new = genome.blocks[count:]
        # Blocks are copied in order, so those of a limb have the sizes of another one.
        holder, limbs = new[0].parent, []
        for block in QUADRUPED.blocks:
            if block.parent == holder:
                limbs.append([block, *(b for b in QUADRUPED.blocks if b.parent == block.id)])
        same = [limb for limb in limbs if [b.size for b in limb] == [b.size for b in new]]
        assert same and all(b.parent == new[0].id for b in new[1:])
        muscles = [len(QUADRUPED.muscles_of(b)) for b in same[0]]
        assert [len(genome.muscles_of(b)) for b in new] == muscles
        images += any(
            _is_mirror_image(genome, holder, {n.id: o.id for n, o in zip(new, old, strict=True)})
            for old in same
        )
    assert 15 < images < 40


def test_a_copied_limb_starts_small():
    genome = Mutator("c", np.random.default_rng(0)).copy_limb(QUADRUPED)
    new = [b for b in genome.blocks if b not in QUADRUPED.blocks]
    sizes = {b.size for b in QUADRUPED.blocks}
    assert all(tuple(round(2 * s, 4) for s in b.size) in sizes for b in new)


def _is_mirror_image(genome: Genome, holder: str, twins: dict[str, str]) -> bool:
    """Whether copied blocks sit exactly across one of the middles of the block that holds them."""
    blocks, frames = {b.id: b for b in genome.blocks}, rest_frames(genome)
    origin, turn = frames[holder]

    def corners(name: str, left: int) -> np.ndarray:
        """Seen from the middle of the holder."""
        place, facing = frames[name]
        ways = itertools.product((-1, 1), (-left, left), (-1, 1))
        spots = np.array([place + facing @ surface(blocks[name], way) for way in ways])
        return (spots - origin) @ turn - middle(blocks[holder])

    new = np.concatenate([corners(name, -1) for name in twins])
    old = np.concatenate([corners(name, 1) for name in twins.values()])
    return any(np.allclose(new, old * (1 - 2 * np.eye(3)[k]), atol=0.001) for k in range(3))


def test_a_cut_takes_all_that_the_block_carries():
    sizes = set()
    for seed in range(30):
        mutator = Mutator("c", np.random.default_rng(seed))
        try:
            smaller = mutator.cut(BRANCHED)
        except InvalidGenome:  # no muscle would be left
            continue
        sizes.add(len(smaller.blocks))
        names = {b.id for b in smaller.blocks}
        assert len(names) < len(BRANCHED.blocks)
        assert all(b.parent in names for b in smaller.blocks[1:])
        assert all(part.block in names for part in (*smaller.muscles, *smaller.senses))
    assert len(sizes) > 1  # sometimes one block, sometimes a whole limb


def test_an_overhaul_changes_a_body_much_more_than_a_mutation():
    parent = founder("c0", np.random.default_rng(5))

    def distance(change, seed):
        child, names = change(parent, "c1", np.random.default_rng(seed), 1)
        check_body(child)
        build_model(child)
        assert (child.parent, child.generation) == ("c0", 1) and names
        before, after = ({b.id: np.prod(b.size) for b in g.blocks} for g in (parent, child))
        return sum(abs(after.get(b, 0) - before.get(b, 0)) for b in before | after)

    small, large = ([distance(change, s) for s in range(40)] for change in (mutate, overhaul))
    assert np.median(large) > 5 * np.median(small)


def test_surviving_parts_keep_their_names():
    rng = np.random.default_rng(1)
    for i in range(60):
        child, applied = mutate(BRANCHED, f"c{i}", rng, 1)
        old, new = parts(BRANCHED), parts(child)
        assert all(old[name] is new[name] for name in old.keys() & new.keys())
        assert all(name.split("-")[1] == f"c{i}" for name in new.keys() - old.keys())
        if not {"remove", "cut"} & set(applied):
            assert old.keys() <= new.keys()


@pytest.mark.parametrize("seed", range(3))
def test_the_same_seed_gives_the_same_creature(seed):
    one, two = (founder("c", np.random.default_rng(seed)) for _ in range(2))
    assert one == two
    children = [mutate(one, "d", np.random.default_rng(seed), 1) for _ in range(2)]
    assert children[0] == children[1]
