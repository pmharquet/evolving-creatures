import numpy as np
import pytest

from creatures import BRANCHED
from evolving_creatures.body import build_model, check_body
from evolving_creatures.genome import Genome
from evolving_creatures.mutation import SHARES, founder, mutate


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


def test_surviving_parts_keep_their_names():
    rng = np.random.default_rng(1)
    for i in range(60):
        child, applied = mutate(BRANCHED, f"c{i}", rng, 1)
        old, new = parts(BRANCHED), parts(child)
        assert all(old[name] is new[name] for name in old.keys() & new.keys())
        assert all(name.split("-")[1] == f"c{i}" for name in new.keys() - old.keys())
        if "remove" not in applied:
            assert old.keys() <= new.keys()


@pytest.mark.parametrize("seed", range(3))
def test_the_same_seed_gives_the_same_creature(seed):
    one, two = (founder("c", np.random.default_rng(seed)) for _ in range(2))
    assert one == two
    children = [mutate(one, "d", np.random.default_rng(seed), 1) for _ in range(2)]
    assert children[0] == children[1]
