from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from creatures import SIMPLE
from evolving_creatures import life
from evolving_creatures.training import Score


@pytest.mark.parametrize(
    ("inherited", "blank", "kept"), [(2.0, 1.0, "inherited"), (0.0, 3.0, "blank")]
)
def test_the_better_of_two_lives_is_kept(tmp_path, monkeypatch, inherited, blank, kept):
    saved, reached = [], {"inherited": inherited, "blank": blank}

    def live(genome, decisions, seed, parent, kinds):
        name = "inherited" if parent else "blank"
        assert decisions == {"inherited": 20, "blank": 50}[name]
        return SimpleNamespace(name=name, save=lambda path: saved.append(name))

    def evaluate(genome, brain, seed, record, kinds):
        assert not record
        traces = torch.full((life.FINE_DECISIONS, 4), reached[brain.name])
        lengths = torch.full((4,), life.FINE_DECISIONS)
        return Score(traces, lengths, torch.ones(4), 0)

    monkeypatch.setattr(life, "live", live)
    monkeypatch.setattr(life, "evaluate", evaluate)
    monkeypatch.setattr(life.Brain, "load", lambda path: "the parent's brain")
    outcome = life.rear(life.Order(SIMPLE, tmp_path / "b", Path("p"), 20, 0, 0, afresh=50))
    assert outcome.score == max(inherited, blank) and saved == [kept]
    assert outcome.details["lives"] == [inherited, blank]
