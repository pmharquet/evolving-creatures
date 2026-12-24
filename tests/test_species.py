from dataclasses import replace

import numpy as np
import pytest

from creatures import ANCESTOR, BRANCHED
from evolving_creatures import species as rules
from evolving_creatures.archive import Archive, Creature
from evolving_creatures.genome import Attachment, Reserve
from evolving_creatures.species import Ecosystem, difference


@pytest.fixture
def ecosystem(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "FAR", 3.0)  # makes the branched body another species
    with Archive(tmp_path) as archive:
        yield Ecosystem(archive)


def grown(reserves: int):
    """The ancestor plus reserves: each one moves it half a point away."""
    extra = tuple(Reserve(f"r{i}", Attachment("s1", 0.5, None)) for i in range(reserves))
    return replace(ANCESTOR, organs=(*ANCESTOR.organs, *extra))


def add(ecosystem, number, score, body=ANCESTOR, generation=1):
    genome = replace(body, id=f"c{number}", generation=generation)
    species = ecosystem.place(genome, score, generation)
    creature = Creature(number, genome, species, species is not None, score, (), {})
    ecosystem.archive.add(creature)
    ecosystem.make_room()
    return species


def test_difference_ignores_sizes_and_counts_parts():
    longer = replace(ANCESTOR, segments=(replace(ANCESTOR.segments[0], length=1.0),
                                         ANCESTOR.segments[1]))  # fmt: skip
    assert difference(ANCESTOR, longer) == 0
    assert difference(ANCESTOR, grown(3)) == 1.5
    assert difference(ANCESTOR, BRANCHED) == difference(BRANCHED, ANCESTOR) == 4.5


def test_different_bodies_found_their_own_species(ecosystem):
    assert add(ecosystem, 0, 1.0) == 1
    assert add(ecosystem, 1, 0.5, grown(5)) == 1
    assert add(ecosystem, 2, 0.5, BRANCHED) == 2
    assert add(ecosystem, 3, 0.1, BRANCHED) == 2


def test_founders_must_be_half_as_good_as_the_others(ecosystem):
    add(ecosystem, 0, 2.0)
    assert add(ecosystem, 1, 0.9, BRANCHED) is None
    assert add(ecosystem, 2, 1.1, BRANCHED) == 2


def test_the_oldest_leaves_even_when_it_is_the_best(ecosystem, monkeypatch):
    monkeypatch.setattr(rules, "POPULATION", 4)
    for number, score in enumerate([9.0, 1.0, 2.0, 3.0, 4.0]):
        add(ecosystem, number, score)
    assert [c.number for c in ecosystem.living()[1]] == [1, 2, 3, 4]
    add(ecosystem, 5, 2.0, BRANCHED)  # places are now shared by two species
    assert [c.number for c in ecosystem.living()[1]] == [3, 4]
    assert ecosystem.archive.count() == 6


def test_a_full_world_only_opens_to_better_species(ecosystem, monkeypatch):
    monkeypatch.setattr(rules, "MAX_SPECIES", 2)
    add(ecosystem, 0, 2.0)
    add(ecosystem, 1, 1.0, BRANCHED)
    assert add(ecosystem, 2, 0.9, grown(12)) is None
    assert add(ecosystem, 3, 1.1, grown(12)) == 3
    assert set(ecosystem.living()) == {1, 3}


def test_stagnant_species_lose_their_places_except_the_best(ecosystem):
    add(ecosystem, 0, 5.0, generation=0)
    add(ecosystem, 1, 4.0, BRANCHED, generation=0)
    add(ecosystem, 2, 3.5, grown(12), generation=0)
    add(ecosystem, 3, 3.6, grown(12), generation=9)
    assert ecosystem.end_stagnant(14) == []
    assert ecosystem.end_stagnant(15) == [2]
    assert set(ecosystem.living()) == {1, 3}


def test_every_species_breeds_and_the_best_are_favored(ecosystem):
    for number in range(8):
        add(ecosystem, number, float(number))
    add(ecosystem, 8, 2.0, BRANCHED)
    rng = np.random.default_rng(0)
    parents = [ecosystem.choose_parent(turn, rng) for turn in range(200)]
    assert sum(p.number == 8 for p in parents) == 100
    assert np.mean([p.score for p in parents if p.number != 8]) > 5
