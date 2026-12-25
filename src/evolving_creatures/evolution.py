"""Evolve bodies, generation after generation.

uv run python -m evolving_creatures.evolution runs/hills --ground rough up down

Interrupt it at any time and run the same command again: it resumes where it stopped.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

from .archive import Archive, Creature
from .course import KINDS
from .genome import Genome
from .life import Order, Outcome, film, rear
from .mutation import founder, mutate

TOURNAMENT = 4


@dataclass(frozen=True)
class Settings:
    seed: int = 0
    population: int = 64  # living creatures, and births in each generation
    together: int = 3  # creatures reared at the same time, each in its own process
    blank_life: int = 6_000_000  # decisions
    inherited_life: int = 3_000_000
    inherit: bool = True
    ground: tuple[str, ...] = ()  # kinds of blocks of the courses; none for an endless plane


class Evolution:
    def __init__(self, archive: Archive, settings: Settings):
        chosen = json.loads(json.dumps(asdict(settings)))  # as the archive gives it back
        saved = archive.get("settings", chosen)
        # The number of children reared together depends on the machine, not on the experiment.
        if saved | {"together": settings.together} != chosen:
            raise SystemExit(f"{archive.folder} was started with other settings: {saved}")
        archive.put("settings", chosen)
        self.archive, self.settings = archive, settings
        self.pool: ProcessPoolExecutor | None = None
        self.births: list[tuple[float, int]] = []  # when, and how many so far

    def run(self, generations: int, report=print) -> None:
        self.generations = generations
        self.tell_progress()
        history = self.archive.get("history", [])
        for generation in range(len(history), generations + 1):
            start = time.perf_counter()
            self.breed(generation)
            summary = self.summary(generation)
            summary["seconds"] = round(time.perf_counter() - start)
            self.film_the_best()
            history.append(summary)
            self.archive.put("history", history)
            report(json.dumps(summary))

    def breed(self, generation: int) -> None:
        """Rear a generation, minus those already archived before a restart."""
        size = self.settings.population
        numbers = range(generation * size, (generation + 1) * size)
        archived = {c.number for c in self.archive.creatures("generation = ?", generation)}
        waiting = [number for number in numbers if number not in archived]
        for batch in batched(waiting, self.settings.together):
            conceived = [self.conceive(number, generation) for number in batch]
            outcomes = self.rear_all([order for order, _ in conceived])
            for number, (order, mutations), outcome in zip(batch, conceived, outcomes, strict=True):
                self.welcome(number, order, mutations, outcome)
                self.make_room()
            self.tell_progress()

    def tell_progress(self) -> None:
        """Leave a note for the viewer: how far the run has got, and how long is left."""
        size, now, born = self.settings.population, time.perf_counter(), self.archive.count()
        self.births = [b for b in self.births if b[1] >= born - size] + [(now, born)]
        (start, before), left = self.births[0], (self.generations + 1) * size - born
        pace = (now - start) / (born - before) if born > before else None  # since a restart
        progress = {
            "born": born,
            "population": size,
            "generations": self.generations,
            "seconds_left": None if pace is None else round(pace * max(0, left)),
        }
        with suppress(OSError):  # a note is not worth stopping a run
            (self.archive.folder / "progress.json").write_text(json.dumps(progress))

    def rear_all(self, orders: list[Order]) -> Iterable[Outcome]:
        """Rear creatures side by side: one alone leaves the GPU idle most of the time."""
        if self.settings.together == 1:
            return map(rear, orders)
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                self.settings.together, get_context("spawn"), initializer=_quiet
            )
        return self.pool.map(rear, orders)

    def conceive(self, number: int, generation: int) -> tuple[Order, list[str]]:
        """A random body in the first generation, then a mutated child."""
        settings, name = self.settings, f"c{number}"
        siblings = self.archive.creatures("generation = ? AND alive", generation)
        rng = np.random.default_rng([settings.seed, number])
        parent = self.choose_parent(rng) if generation else None
        if parent:
            genome, mutations = mutate(parent.genome, name, rng, generation)
        else:
            genome, mutations = founder(name, rng), []
        order = Order(
            genome=genome,
            brain=self.archive.brain_path(name),
            parent=None,
            decisions=settings.blank_life,
            seed=settings.seed * 1_000_000 + number,
            course=generation,
            to_beat=max((c.score for c in self.archive.population()), default=0.0),
            kinds=settings.ground,
            # The viewer shows the best of each species in each generation, as soon as it is born.
            film=self.archive.replay_path(name),
            film_above=max(
                (c.score for c in siblings if species(c.genome) == species(genome)),
                default=float("-inf"),
            ),
        )
        if parent and settings.inherit:
            order = replace(
                order,
                parent=self.archive.brain_path(parent.id),
                decisions=settings.inherited_life,
                # A gait made for other muscles often jams the new body for good.
                afresh=0 if _muscles(genome) == _muscles(parent.genome) else settings.blank_life,
            )
        return order, mutations

    def choose_parent(self, rng: np.random.Generator) -> Creature:
        """The best of a few living creatures drawn at random."""
        living = self.archive.population()
        drawn = rng.choice(len(living), size=min(TOURNAMENT, len(living)), replace=False)
        return max((living[k] for k in drawn), key=lambda c: c.score)

    def make_room(self) -> None:
        """Retire the oldest, however good they are: luck fades, and lineages must renew."""
        living = self.archive.population()
        crowd = max(0, len(living) - self.settings.population)
        self.archive.retire([c.number for c in living[:crowd]])

    def welcome(self, number: int, order: Order, mutations: list[str], outcome: Outcome) -> None:
        """Archive a newborn, and give it a place unless it cheated."""
        details, alive = dict(outcome.details), outcome.rejected is None
        if not alive:
            details["rejected"] = outcome.rejected
        score, changes = outcome.score, tuple(mutations)
        self.archive.add(Creature(number, order.genome, alive, score, changes, details))

    def film_the_best(self) -> None:
        """A replay of the best creature alive, unless it was already filmed at birth."""
        best = max(self.archive.population(), key=lambda c: c.score)
        path = self.archive.replay_path(best.id)
        if not path.exists():
            brain, course = self.archive.brain_path(best.id), best.genome.generation
            film(best.genome, brain, course, path, self.settings.ground)

    def summary(self, generation: int) -> dict:
        population = self.archive.population()
        best = max(population, key=lambda c: c.score)
        born = self.archive.creatures("generation = ?", generation)
        reasons = [c.details["rejected"].split(":")[0] for c in born if "rejected" in c.details]
        return {
            "generation": generation,
            "median": round(statistics.median(c.score for c in population), 2),
            "best": round(best.score, 2),
            "champion": best.id,
            "families": len({self.archive.founder(c.id) for c in population}),
            "blocks": round(statistics.mean(len(c.genome.blocks) for c in population), 1),
            "mass": round(statistics.mean(c.genome.mass for c in population), 1),
            "rejected": dict(Counter(reasons)),
        }


def species(genome: Genome) -> frozenset[str]:
    """Creatures that inherited the same blocks are of one species: gaining or losing a block
    starts another. This only tells the viewer what to show; evolution never looks at it."""
    return frozenset(block.id for block in genome.blocks)


def _muscles(genome: Genome) -> set[str]:
    return {muscle.id for muscle in genome.muscles}


def _quiet() -> None:
    wp.config.log_level = wp.LOG_WARNING


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=Settings.population)
    parser.add_argument("--together", type=int, default=Settings.together)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blank", action="store_true", help="train every child from scratch")
    parser.add_argument(
        "--ground", nargs="+", choices=("endless", *KINDS), metavar="KIND",
        default=["endless"],
        help=f"what the courses are made of ({', '.join(KINDS)}), or endless for a flat plane",
    )  # fmt: skip
    args = parser.parse_args()
    _quiet()
    settings = Settings(
        seed=args.seed,
        population=args.population,
        together=args.together,
        inherit=not args.blank,
        ground=tuple(kind for kind in args.ground if kind != "endless"),
    )
    with Archive(args.folder) as archive:
        Evolution(archive, settings).run(args.generations, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
