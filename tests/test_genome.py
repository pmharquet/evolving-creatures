import dataclasses

import pytest

from creatures import BRANCHED, SIMPLE
from evolving_creatures.genome import (
    MAX_BLOCKS,
    Balance,
    Block,
    Eye,
    Genome,
    InvalidGenome,
    Joint,
    Muscle,
    Touch,
)


def chain(count: int, **kwargs) -> Genome:
    joint = Joint((1, 0, 0), (1, 0, 0), (0, 0, 1))
    blocks = [Block("b0", (0.2, 0.1, 0.1))]
    blocks += [Block(f"b{i}", (0.2, 0.1, 0.1), f"b{i - 1}", joint) for i in range(1, count)]
    return Genome("chain", tuple(blocks), **kwargs)


@pytest.mark.parametrize("genome", [SIMPLE, BRANCHED], ids=lambda g: g.id)
def test_json_round_trip(genome):
    assert Genome.from_json(genome.to_json()) == genome


def test_weight_and_energy_come_from_size_and_strength():
    bare = chain(2)
    strong = chain(2, muscles=(Muscle("m", "b1", 0.5, 0.5, 0, 1000.0),))
    assert bare.mass == pytest.approx(2 * 200 * 0.2 * 0.1 * 0.1)
    assert strong.mass - bare.mass == pytest.approx(0.5)
    assert strong.energy - bare.energy == pytest.approx(250)
    # Both bones carry half of the muscle that joins them.
    assert [strong.weight(b) for b in strong.blocks] == pytest.approx([0.65, 0.65])


def test_every_part_costs_power():
    parts = Eye("e", "b0", (1, 0, 0)), Balance("b", "b0"), Touch("t", "b1")
    assert chain(2, senses=parts).power - chain(2).power == pytest.approx(0.65)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(blocks=chain(MAX_BLOCKS).blocks + (Block("x", (0.1,) * 3, "b0", Joint(
            (0, 1, 0), (0, 1, 0), (0, 0, 1))),)), "wrong number"),
        (dict(blocks=(Block("b0", (1.0, 0.4, 0.4)),)), "too heavy"),
        (dict(blocks=(Block("b0", (0.0, 0.1, 0.1)),)), "no volume"),
        (dict(blocks=chain(2).blocks[::-1]), "root"),
        (dict(blocks=(chain(1).blocks[0], Block("b", (0.1,) * 3, "b0", Joint(
            (0.5, 0, 0), (1, 0, 0), (0, 0, 1))))), "not on the surface"),
        (dict(senses=(Touch("b0", "b0"),)), "share an id"),
        (dict(senses=(Touch("t", "gone"),)), "attached to nothing"),
        (dict(senses=(Touch("t", "b0"), Touch("u", "b0"))), "two touch senses"),
        (dict(senses=(Eye("e", "b0", (0, 0, 0)),)), "not on the surface"),
        (dict(senses=tuple(Eye(f"e{i}", "b0", (1, 0, 0)) for i in range(5))), "too many eyes"),
        (dict(muscles=(Muscle("m", "b0", 0, 1, 0, 9),)), "no joint"),
        (dict(muscles=(Muscle("m", "b1", 0, 1.2, 0, 9),)), "off its bone"),
    ],
)  # fmt: skip
def test_invalid_bodies_are_rejected(change, message):
    with pytest.raises(InvalidGenome, match=message):
        dataclasses.replace(chain(2), **change)


def test_unknown_senses_are_rejected():
    text = chain(2).to_json().replace('"senses": []', '"senses": [{"id": "w", "type": "ear"}]')
    with pytest.raises(InvalidGenome, match="unknown sense: ear"):
        Genome.from_json(text)
