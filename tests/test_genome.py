import dataclasses
from pathlib import Path

import pytest

from evolving_creatures.genome import (
    Attachment,
    Brain,
    Genome,
    InvalidGenome,
    Joint,
    Muscle,
    Reserve,
    Segment,
)

ANCESTOR = Path(__file__).parent.parent / "creatures" / "ancestor.json"


def chain(count: int, **kwargs) -> Genome:
    segments = [Segment("s0", 0.2, 0.03)]
    segments += [
        Segment(f"s{i}", 0.2, 0.03, f"s{i - 1}", Joint(axis=(0, 0, 1))) for i in range(1, count)
    ]
    return Genome("chain", tuple(segments), **kwargs)


def test_ancestor_is_two_half_kilo_segments_with_one_muscle_and_one_spring():
    ancestor = Genome.load(ANCESTOR)
    assert [s.mass for s in ancestor.segments] == pytest.approx([0.5, 0.5], abs=0.01)
    assert len(ancestor.muscles) == len(ancestor.organs) == 1
    assert ancestor.segments[1].joint.spring > 0


def test_json_round_trip():
    on, inside = Attachment("s1", 0.5, 90), Attachment("s1", 0.5, None)
    muscle = Muscle("m", Attachment("s0", 0.5), on, 50.0)
    organs = (muscle, Brain("b", inside), Reserve("r", inside))
    genome = chain(3, organs=organs, parent="old", generation=4, heading=20.0)
    assert Genome.from_json(genome.to_json()) == genome


def test_organs_change_energy_power_and_mass():
    on = Attachment("s0", 0.5, None)
    bare, full = chain(2), chain(2, organs=(Brain("b", on), Reserve("r", on)))
    assert (bare.energy, full.energy) == (500, 1000)
    assert full.power - bare.power == pytest.approx(0.5)
    assert full.mass - bare.mass == pytest.approx(0.4)
    assert [b.id for b in full.brains] == ["b"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(segments=chain(12).segments + (Segment("x", 1, 0.1, "s0", Joint((0, 0, 1))),)),
         "wrong number"),
        (dict(segments=(Segment("s0", 2.0, 0.3),)), "too heavy"),
        (dict(segments=chain(2).segments[::-1]), "root"),
        (dict(organs=(Brain("s0", Attachment("s0", 0, None)),)), "share an id"),
        (dict(organs=(Brain("b", Attachment("gone", 0, None)),)), "attached to nothing"),
        (dict(organs=(Muscle("m", Attachment("s0", 0), Attachment("s0", 1), 9),)), "no joint"),
        (dict(organs=(Brain("b", Attachment("s0", 0.5, 90)),)), "must be inside"),
        (dict(organs=(Muscle("m", Attachment("s0", 0, None), Attachment("s1", 1), 9),)), "skin"),
        (dict(organs=tuple(Brain(f"b{i}", Attachment("s0", 0, None)) for i in range(9))), "brains"),
    ],
)  # fmt: skip
def test_invalid_bodies_are_rejected(change, message):
    with pytest.raises(InvalidGenome, match=message):
        dataclasses.replace(chain(2), **change)


def test_unknown_organs_are_rejected():
    text = chain(2).to_json().replace('"organs": []', '"organs": [{"id": "w", "type": "wing"}]')
    with pytest.raises(InvalidGenome, match="unknown organ: wing"):
        Genome.from_json(text)
