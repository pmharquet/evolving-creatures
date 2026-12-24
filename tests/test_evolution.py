import json
from dataclasses import replace
from functools import partial

import pytest
import torch

from creatures import ANCESTOR
from evolving_creatures import evolution, life
from evolving_creatures.archive import Archive
from evolving_creatures.brain import Brain
from evolving_creatures.course import COLUMNS, ROWS
from evolving_creatures.evolution import Evolution, Settings
from evolving_creatures.recording import Replay

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

GROUNDS = {"plain": ("flat",), "stairs": ("steps",)}
TINY = Settings(children=3, together=1, blank_life=200_000, inherited_life=100_000, islands=GROUNDS)


def test_a_run_can_be_interrupted_and_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(evolution, "ANCESTORS", 2)
    monkeypatch.setattr(life, "evaluate", partial(life.evaluate, decisions=250))
    monkeypatch.setattr(life, "FINE_DECISIONS", 100)
    real, calls = evolution.rear, []

    def failing(order):
        calls.append(order.genome.id)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(order)

    monkeypatch.setattr(evolution, "rear", failing)
    lines = []
    with Archive(tmp_path) as archive, pytest.raises(KeyboardInterrupt):
        Evolution(archive, ANCESTOR, TINY).run(1, lines.append)
    with Archive(tmp_path) as archive:
        Evolution(archive, ANCESTOR, TINY).run(1, lines.append)
        creatures = archive.creatures()
        assert [c.number for c in creatures] == [0, 1, 2, 3, 4]
        assert calls == ["c0", "c1", "c2", "c3", "c3", "c4"]
        history = [json.loads(line) for line in lines]
        assert [h["generation"] for h in history] == [0, 1] and archive.get("history") == history
        for creature in creatures[2:]:
            assert creature.genome.parent is not None and creature.mutations
            if creature.alive:
                assert Brain.load(archive.brain_path(creature.id)).wiring.outputs
        assert [c.island for c in creatures] == ["plain", "stairs", "plain", "stairs", "plain"]
        best = history[-1]["islands"]["stairs"]
        shown = Replay.load(archive.replay_path(best["champion"]))
        assert set(shown.header["course"]["kinds"]) == {"steps"}
        assert shown.heights.shape == (ROWS, COLUMNS) and shown.water.shape == (COLUMNS,)
        assert shown.header["score"]["distance"] == pytest.approx(best["best"], abs=0.02)

    with Archive(tmp_path) as archive:
        Evolution(archive, ANCESTOR, replace(TINY, together=2))  # another machine may resume
    with Archive(tmp_path) as archive, pytest.raises(SystemExit, match="other settings"):
        Evolution(archive, ANCESTOR, Settings(seed=1))
