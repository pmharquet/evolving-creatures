from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from creatures import SIMPLE
from evolving_creatures import life
from evolving_creatures.training import Score


@pytest.mark.parametrize(
    ("reached", "kept"),
    [
        ({"inherited": 2.0, "blank": 1.0}, "inherited"),
        ({"inherited": 0.0, "blank": 3.0}, "blank"),
        ({"moved": 2.0, "inherited": 1.0, "blank": 0.0}, "moved"),
        ({"moved": 0.0, "inherited": 1.0, "blank": 0.0}, "inherited"),
    ],
)
def test_the_better_life_is_kept(tmp_path, monkeypatch, reached, kept):
    saved = []

    def live(genome, decisions, seed, parent, kinds, moved):
        name = "moved" if moved else "inherited" if parent else "blank"
        assert decisions == {"moved": 20, "inherited": 20, "blank": 50}[name]
        return SimpleNamespace(name=name, save=lambda path: saved.append(name))

    def evaluate(genome, brain, seed, record, kinds):
        assert not record
        traces = torch.full((life.FINE_DECISIONS, 4), reached[brain.name])
        lengths = torch.full((4,), life.FINE_DECISIONS)
        return Score(traces, lengths, torch.ones(4), 0)

    monkeypatch.setattr(life, "live", live)
    monkeypatch.setattr(life, "evaluate", evaluate)
    monkeypatch.setattr(life.Brain, "load", lambda path: "the parent's brain")
    order = life.Order(SIMPLE, tmp_path / "b", Path("p"), 20, 0, 0, afresh=50)
    outcome = life.rear(replace(order, moved="moved" in reached))
    assert outcome.score == max(reached.values()) and saved == [kept]
    assert outcome.details["lives"] == list(reached.values())
