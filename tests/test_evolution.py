import json
from dataclasses import replace
from functools import partial

import pytest
import torch

from evolving_creatures import evolution, life, training
from evolving_creatures.archive import Archive
from evolving_creatures.brain import Brain
from evolving_creatures.course import COLUMNS, ROWS
from evolving_creatures.evolution import Evolution, Settings, species
from evolving_creatures.recording import Replay

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

TINY = Settings(
    population=2, together=1, blank_life=200_000, inherited_life=100_000, ground=("steps",)
)


def test_a_run_can_be_interrupted_and_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(life, "evaluate", partial(life.evaluate, decisions=250))
    monkeypatch.setattr(life, "FINE_DECISIONS", 100)
    monkeypatch.setattr(training, "WORLDS", 512)
    real, calls = evolution.rear, []

    def failing(order):
        calls.append(order.genome.id)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(order)

    monkeypatch.setattr(evolution, "rear", failing)
    lines = []
    with Archive(tmp_path) as archive, pytest.raises(KeyboardInterrupt):
        Evolution(archive, TINY).run(1, lines.append)
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["born"] == 3 and progress["generations"] == 1
    assert progress["seconds_left"] > 0
    with Archive(tmp_path) as archive:
        Evolution(archive, TINY).run(1, lines.append)
        progress = json.loads((tmp_path / "progress.json").read_text())
        assert progress["born"] == 4 and progress["seconds_left"] == 0
        creatures = archive.creatures()
        assert [c.number for c in creatures] == [0, 1, 2, 3]
        assert calls == ["c0", "c1", "c2", "c3", "c3"]
        history = [json.loads(line) for line in lines]
        assert [h["generation"] for h in history] == [0, 1] and archive.get("history") == history
        for creature in creatures[2:]:
            assert creature.genome.parent in ("c0", "c1", "c2") and creature.mutations
            assert archive.founder(creature.id) in ("c0", "c1")
            if creature.alive:
                assert Brain.load(archive.brain_path(creature.id)).wiring.outputs
        assert len(archive.population()) <= TINY.population
        kinds = {(c.genome.generation, species(c.genome)) for c in creatures}
        for kind in kinds:  # the first one born, then any that did better
            alike = [c for c in creatures if (c.genome.generation, species(c.genome)) == kind]
            best_alike = max(alike, key=lambda c: c.score)
            for creature in (alike[0], best_alike):
                assert archive.replay_path(creature.id).exists()
        best = history[-1]
        shown = Replay.load(archive.replay_path(best["champion"]))
        assert set(shown.header["course"]["kinds"]) == {"steps"}
        assert shown.heights.shape == (ROWS, COLUMNS) and shown.water.shape == (COLUMNS,)
        assert shown.header["score"]["distance"] == pytest.approx(best["best"], abs=0.02)

    with Archive(tmp_path) as archive:
        Evolution(archive, replace(TINY, together=2))  # another machine may resume
    with Archive(tmp_path) as archive, pytest.raises(SystemExit, match="other settings"):
        Evolution(archive, Settings(seed=1))
