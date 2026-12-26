import json
import random
from dataclasses import replace
from functools import partial

import pytest
import torch

from evolving_creatures import evolution, life, training
from evolving_creatures.archive import Archive
from evolving_creatures.brain import Brain
from evolving_creatures.course import COLUMNS, ROWS
from evolving_creatures.evolution import Evolution, Settings, groups, is_newcomer, species
from evolving_creatures.life import Outcome
from evolving_creatures.recording import Replay

TINY = Settings(
    population=2, newcomers=0, together=1, blank_life=200_000, inherited_life=100_000,
    ground=("steps",),
)  # fmt: skip


@pytest.fixture
def fast(monkeypatch):
    """Creatures get a score without living. Children do better than their parents."""
    orders = {}

    def rear(order):
        name = order.genome.id
        orders[name] = order
        older = order.parent and orders[order.parent.stem].genome.id
        score = random.Random(name).random() + (scores[older] if older else 0.0)
        scores[name] = score
        return Outcome(score, None, {})

    scores = {}
    monkeypatch.setattr(evolution, "rear", rear)
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    return orders


def test_newcomers_compete_only_with_their_wave(tmp_path, fast):
    settings = Settings(population=16, together=1)
    with Archive(tmp_path) as archive:
        run = Evolution(archive, settings)
        seen = []

        def look(_):
            now, after = (
                [{c.id for c in group} for group in groups(archive.population(), when, settings)]
                for when in (len(seen), len(seen) + 1)
            )
            seen.append((*now, after[0]))

        run.run(7, look)
        creatures = {c.id: c for c in archive.creatures()}
    newcomers = {
        c.id for c in creatures.values()
        if is_newcomer(c.number, c.genome.generation, settings)
    }  # fmt: skip
    assert len(newcomers) == 7 * 4
    for name in newcomers:
        creature = creatures[name]
        first = (creature.genome.generation - 1) % 3 == 0
        # The first of a wave start from a blank brain, the others learn from one of the wave.
        assert (fast[name].parent is None) == first
        if not first:
            wave = (creature.genome.generation - 1) // 3
            parent = creatures[creature.genome.parent]
            assert parent.id in newcomers and (parent.genome.generation - 1) // 3 == wave
    starting = [creatures[n] for n in newcomers if fast[n].parent is None]
    assert sum(c.genome.parent is None for c in starting) == len(starting) / 2
    for generation, (outside, shelter, next_outside) in enumerate(seen):
        assert len(outside) == 16 and len(shelter) == (4 if generation else 0)
        for name in outside - newcomers:
            parent = creatures[name].genome.parent
            # Those who are still apart have no children outside.
            assert parent is None or parent not in shelter
        # A whole wave joins the others after three generations, not before.
        joining = shelter if generation in (3, 6) else set()
        assert next_outside == outside | joining


def test_the_shelter_survives_an_interruption(tmp_path, fast):
    settings = Settings(population=8, together=1)
    whole, parts = [], []
    with Archive(tmp_path / "whole") as archive:
        Evolution(archive, settings).run(5, whole.append)
        expected = [(c.id, c.genome, c.alive) for c in archive.creatures()]
    for generations in (1, 2, 4, 5):
        with Archive(tmp_path / "parts") as archive:
            Evolution(archive, settings).run(generations, parts.append)
            found = [(c.id, c.genome, c.alive) for c in archive.creatures()]
    assert found == expected


def test_a_run_can_start_from_creatures_of_other_runs(tmp_path, monkeypatch):
    orders = []
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    monkeypatch.setattr(evolution, "rear", lambda order: orders.append(order) or Outcome(1, None))
    bodies, brains, places = [], [], []
    for run, name in (("plain", "c1"), ("hills", "c4")):
        with Archive(tmp_path / run) as archive:
            Evolution(archive, Settings(population=3, newcomers=0, together=1)).run(1)
            archive.brain_path(name).touch()
            bodies += [c.genome for c in archive.creatures("id = ?", name)]
            brains.append(archive.brain_path(name))
            places.append((tmp_path / run / name).as_posix())
    orders.clear()
    settings = Settings(population=6, newcomers=0, together=1, starters=tuple(places))
    with Archive(tmp_path / "meadow") as archive:
        Evolution(archive, settings).run(0)
        born = archive.creatures()
        assert [archive.founder(c.id) for c in born] == ["c0", "c1"] * 3
    assert [order.parent for order in orders] == brains * 3 and all(o.moved for o in orders)
    for starter, body in zip(born[:2], bodies, strict=True):
        same = ("blocks", "muscles", "senses", "heading")
        assert all(getattr(starter.genome, part) == getattr(body, part) for part in same)
    assert [bool(c.mutations) for c in born] == [False] * 2 + [True] * 4
    with Archive(tmp_path / "other") as archive, pytest.raises(SystemExit, match="c9"):
        Evolution(archive, replace(settings, starters=(f"{tmp_path}/plain/c9",))).run(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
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
        assert shown.heights.shape == (ROWS, COLUMNS) and shown.water.shape == (ROWS, COLUMNS)
        assert shown.header["score"]["distance"] == pytest.approx(best["best"], abs=0.02)

    with Archive(tmp_path) as archive:
        Evolution(archive, replace(TINY, together=2))  # another machine may resume
    with Archive(tmp_path) as archive, pytest.raises(SystemExit, match="other settings"):
        Evolution(archive, Settings(seed=1))
