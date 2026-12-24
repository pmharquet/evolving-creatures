from dataclasses import replace

import numpy as np
import pytest

from creatures import ANCESTOR
from evolving_creatures import islands as rules
from evolving_creatures.archive import Archive, Creature
from evolving_creatures.islands import Archipelago


@pytest.fixture
def archipelago(tmp_path):
    with Archive(tmp_path) as archive:
        yield Archipelago(archive, ("east", "west"))


def add(archipelago, number, score, island="east", alive=True):
    genome = replace(ANCESTOR, id=f"c{number}")
    archipelago.archive.add(Creature(number, genome, island, alive, score, (), {}))
    archipelago.make_room()


def parents(archipelago, island, count=400):
    rng = np.random.default_rng(0)
    return [archipelago.choose_parent(island, rng) for _ in range(count)]


def test_the_oldest_leaves_its_island_even_when_it_is_the_best(archipelago, monkeypatch):
    monkeypatch.setattr(rules, "POPULATION", 6)
    for number, score in enumerate([9.0, 1.0, 2.0, 3.0]):
        add(archipelago, number, score)
    add(archipelago, 4, 0.1, "west")
    living = archipelago.living()
    assert [c.number for c in living["east"]] == [1, 2, 3]
    assert [c.number for c in living["west"]] == [4]  # however weak
    assert archipelago.archive.count() == 5


def test_creatures_breed_at_home_and_the_best_are_favored(archipelago, monkeypatch):
    for number in range(16):
        add(archipelago, number, float(number), "east" if number < 8 else "west")
    monkeypatch.setattr(rules, "MIGRATION", 0.0)
    chosen = parents(archipelago, "east")
    assert {c.island for c in chosen} == {"east"} and np.mean([c.score for c in chosen]) > 5


def test_a_few_parents_come_from_other_islands(archipelago):
    for number in range(16):
        add(archipelago, number, 1.0, "east" if number < 8 else "west")
    abroad = sum(c.island == "west" for c in parents(archipelago, "east", 2000))
    assert abroad == pytest.approx(2000 * rules.MIGRATION, rel=0.3)


def test_an_empty_island_gets_settled(archipelago):
    add(archipelago, 0, 1.0)
    add(archipelago, 1, 5.0, "west", alive=False)
    assert {c.number for c in parents(archipelago, "west", 20)} == {0}
