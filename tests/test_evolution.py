import json
import math
import random
import statistics
from collections import Counter
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from creatures import QUADRUPED, SIMPLE
from evolving_creatures import evolution, life, training
from evolving_creatures.archive import Archive, Creature
from evolving_creatures.brain import Brain
from evolving_creatures.course import COLUMNS, ROWS
from evolving_creatures.evolution import (
    Evolution,
    Settings,
    choose_parent,
    is_newcomer,
    species,
    standings,
)
from evolving_creatures.life import Outcome
from evolving_creatures.recording import Replay

TINY = Settings(
    population=2, newcomers=0, together=1, life=100_000, ground=("steps",)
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
        return Outcome(score, None, {"way": {"plain": random.Random(name).random()}})

    scores = {}
    monkeypatch.setattr(evolution, "rear", rear)
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    return orders


def creature(number, score, place, **details):
    """One that lives at a given place between two ways of living."""
    body = replace(SIMPLE, id=f"c{number}")
    return Creature(number, body, True, score, (), {"way": {"plain": place}} | details)


def test_a_creature_is_only_judged_against_better_ones_that_live_like_it():
    walkers = [creature(k, 3.0 - 0.1 * k, 0.01 * k) for k in range(5)]
    climber, worse_climber = creature(5, 0.5, 1.0), creature(6, 0.4, 0.99)
    idle = creature(7, 0.0, 9.0)
    worth = standings([*walkers, climber, worse_climber, idle])
    assert worth[0] == math.inf  # the best of all has no rival
    assert worth[1] == pytest.approx(2.9 * 0.01)
    assert worth[4] == pytest.approx(2.6 * 0.02)  # the three nearest: at 0.01, 0.02 and 0.03
    assert worth[5] == pytest.approx(0.5 * 0.97)  # a poor score, but nobody climbs better
    assert worth[6] == pytest.approx(0.4 * (0.01 + 0.95 + 0.96) / 3)
    assert worth[7] == 0  # unlike any other, but it achieves nothing
    # Of two equal twins, the younger stays.
    older, younger = standings([creature(0, 1.0, 0.5), creature(1, 1.0, 0.5)])
    assert older == 0 and younger == math.inf


def test_a_creature_with_another_skeleton_has_its_own_rivals():
    crowd = [creature(k, 3.0 - 0.1 * k, 0.01 * k) for k in range(5)]
    odd = replace(crowd[4], number=5, genome=replace(QUADRUPED, id="c5"))
    alike, other = standings([*crowd, odd])[4:]
    assert other > 20 * alike


def test_parents_are_drawn_from_the_half_that_brings_the_most():
    living = [creature(k, 1.0 - 0.1 * k, 0.1 * k * (k > 3)) for k in range(8)]
    rng = np.random.default_rng(0)
    chosen = Counter(choose_parent(living, rng).number for _ in range(400))
    # The best, then the best of those that live unlike it.
    assert set(chosen) == {0, 4, 5, 6}
    assert min(chosen.values()) > 60


def test_several_ways_of_living_last(tmp_path, monkeypatch):
    """Three families, each with its own way: the best at one never drives out the others."""

    def rear(order):
        number = int(order.genome.id[1:])
        family = lines.setdefault(
            order.genome.id, lines[order.parent.stem] if order.parent else number % 3
        )
        luck = random.Random(number)
        score = (family + 1) * (1 + number / 100) * luck.uniform(0.8, 1.0)
        return Outcome(score, None, {"way": {"plain": family + luck.uniform(-0.1, 0.1)}})

    lines = {}
    monkeypatch.setattr(evolution, "rear", rear)
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    with Archive(tmp_path) as archive:
        Evolution(archive, Settings(population=12, newcomers=0, together=1)).run(10)
        living = archive.population()
    assert len(living) == 12
    assert min(Counter(lines[c.id] for c in living).values()) >= 2
    assert statistics.mean(c.genome.generation for c in living) > 7  # and each one renews


def test_several_skeletons_last_even_when_all_live_alike(tmp_path, monkeypatch):
    def rear(order):
        name = order.genome.id
        lines[name] = lines[order.parent.stem] if order.parent else int(name[1:])
        score = (1 + lines[name] % 4) * random.Random(name).uniform(0.8, 1.0)
        return Outcome(score, None, {"way": {"plain": 0.5}})

    lines = {}
    monkeypatch.setattr(evolution, "rear", rear)
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    with Archive(tmp_path) as archive:
        Evolution(archive, Settings(population=12, newcomers=0, together=1)).run(10)
        left = {lines[c.id] for c in archive.population()}
    assert len(left) >= 5  # judged by their way alone, one or two are left


def test_newcomers_start_from_a_blank_brain(tmp_path, fast):
    settings = Settings(population=16, together=1)
    with Archive(tmp_path) as archive:
        Evolution(archive, settings).run(3)
        born = archive.creatures("generation > 0")
        assert len(archive.population()) == 16
    new = [c for c in born if is_newcomer(c.number, c.genome.generation, settings)]
    assert len(new) == len(born) / 4
    assert {c.id for c in born if fast[c.id].parent is None} == {c.id for c in new}
    assert sum(c.genome.parent is None for c in new) == len(new) / 2


def test_an_interruption_changes_nothing(tmp_path, fast):
    settings = Settings(population=8, together=1)
    whole, parts = [], []
    with Archive(tmp_path / "whole" / "run") as archive:
        Evolution(archive, settings).run(5, whole.append)
        expected = [(c.id, c.genome, c.alive) for c in archive.creatures()]
    for generations in (1, 2, 4, 5):
        with Archive(tmp_path / "parts" / "run") as archive:
            Evolution(archive, settings).run(generations, parts.append)
            found = [(c.id, c.genome, c.alive) for c in archive.creatures()]
    assert found == expected


def test_a_run_can_start_from_creatures_of_other_runs(tmp_path, monkeypatch):
    orders, alike = [], Outcome(1, None, {"way": {"plain": 0.0}})
    monkeypatch.setattr(evolution, "film", lambda *_: None)
    monkeypatch.setattr(evolution, "rear", lambda order: orders.append(order) or alike)
    bodies, brains, places = [], [], []
    for run, name in (("up", "c1"), ("meadow", "c4")):
        with Archive(tmp_path / run) as archive:
            Evolution(archive, Settings(population=3, newcomers=0, together=1, ground=(run,))).run(
                1
            )
            archive.brain_path(name).touch()
            bodies += [c.genome for c in archive.creatures("id = ?", name)]
            brains.append(archive.brain_path(name))
            places.append((tmp_path / run / name).as_posix())
    orders.clear()
    settings = Settings(
        population=6, newcomers=0, together=1, starters=tuple(places), ground=("meadow",)
    )
    with Archive(tmp_path / "next") as archive:
        Evolution(archive, settings).run(0)
        born = archive.creatures()
        assert [archive.founder(c.id) for c in born] == ["c0", "c1"] * 3
    assert [order.parent for order in orders] == brains * 3
    assert [order.moved for order in orders] == [True, False] * 3  # only the first changed scenery
    for starter, body in zip(born[:2], bodies, strict=True):
        same = ("blocks", "muscles", "senses", "heading")
        assert all(getattr(starter.genome, part) == getattr(body, part) for part in same)
    assert [bool(c.mutations) for c in born] == [False] * 2 + [True] * 4
    old = {part.id for body in bodies for part in (*body.blocks, *body.muscles, *body.senses)}
    for c in born:  # what this run invents is never named like a part of another run
        parts = (*c.genome.blocks, *c.genome.muscles, *c.genome.senses)
        assert all(part.id in old or f"-next-{c.id}-" in part.id for part in parts)
    with Archive(tmp_path / "other") as archive, pytest.raises(SystemExit, match="c9"):
        Evolution(archive, replace(settings, starters=(f"{tmp_path}/up/c9",))).run(0)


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
