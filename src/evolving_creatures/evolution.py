"""Evolve bodies, generation after generation.

uv run python -m evolving_creatures.evolution runs/flat --generations 20

Interrupt it at any time and run the same command again: it resumes where it stopped.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

from .archive import Archive, Creature
from .course import KINDS
from .genome import Genome
from .islands import ISLANDS, Archipelago
from .life import Order, Outcome, film, rear
from .mutation import mutate

ANCESTORS = 8  # brains trained from scratch for the ancestor, as generation 0


@dataclass(frozen=True)
class Settings:
    seed: int = 0
    children: int = 64  # per generation
    together: int = 3  # children reared at the same time, each in its own process
    blank_life: int = 5_000_000  # decisions
    inherited_life: int = 2_000_000
    inherit: bool = True
    # Blocks of the courses of each island; none for endless flat ground.
    islands: dict[str, tuple[str, ...]] = field(default_factory=ISLANDS.copy)


class Evolution:
    def __init__(self, archive: Archive, ancestor: Genome, settings: Settings):
        chosen = json.loads(json.dumps(asdict(settings)))  # as the archive gives it back
        saved = archive.get("settings", chosen)
        # The number of children reared together depends on the machine, not on the experiment.
        if saved | {"together": settings.together} != chosen:
            raise SystemExit(f"{archive.folder} was started with other settings: {saved}")
        archive.put("settings", chosen)
        self.archive, self.ancestor, self.settings = archive, ancestor, settings
        self.archipelago = Archipelago(archive, tuple(settings.islands))
        self.pool: ProcessPoolExecutor | None = None

    def run(self, generations: int, report=print) -> None:
        history = self.archive.get("history", [])
        for generation in range(len(history), generations + 1):
            start = time.perf_counter()
            self.breed(generation)
            self.film_the_best()
            summary = self.summary(generation)
            summary["seconds"] = round(time.perf_counter() - start)
            history.append(summary)
            self.archive.put("history", history)
            report(json.dumps(summary))

    def breed(self, generation: int) -> None:
        """Rear the generation's children, minus those already archived before a restart."""
        size = self.settings.children
        first = 0 if generation == 0 else ANCESTORS + (generation - 1) * size
        numbers = range(first, first + (size if generation else ANCESTORS))
        archived = {c.number for c in self.archive.creatures("generation = ?", generation)}
        waiting = [number for number in numbers if number not in archived]
        for batch in batched(waiting, self.settings.together):
            conceived = [self.conceive(number, generation) for number in batch]
            outcomes = self.rear_all([order for order, _ in conceived])
            for number, (order, mutations), outcome in zip(batch, conceived, outcomes, strict=True):
                self.welcome(number, order, mutations, outcome)
                self.archipelago.make_room()

    def home(self, number: int) -> str:
        """Children are born on each island in turn."""
        return tuple(self.settings.islands)[number % len(self.settings.islands)]

    def rear_all(self, orders: list[Order]) -> Iterable[Outcome]:
        """Rear children side by side: one alone leaves the GPU idle most of the time."""
        if self.settings.together == 1:
            return map(rear, orders)
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                self.settings.together, get_context("spawn"), initializer=_quiet
            )
        return self.pool.map(rear, orders)

    def conceive(self, number: int, generation: int) -> tuple[Order, list[str]]:
        settings, island = self.settings, self.home(number)
        order = Order(
            genome=replace(self.ancestor, id=f"c{number}"),
            brain=self.archive.brain_path(f"c{number}"),
            parent=None,
            decisions=settings.blank_life,
            seed=settings.seed * 1_000_000 + number,
            course=generation,
            kinds=tuple(settings.islands[island]),
        )
        if generation == 0:
            return order, []
        rng = np.random.default_rng([settings.seed, number])
        parent = self.archipelago.choose_parent(island, rng)
        genome, mutations = mutate(parent.genome, f"c{number}", rng, generation)
        rivals = self.archipelago.living()[island]
        record = max((c.score for c in rivals), default=0.0)
        order = replace(order, genome=genome, to_beat=record)
        if settings.inherit:
            order = replace(
                order,
                parent=self.archive.brain_path(parent.id),
                decisions=settings.inherited_life,
                # A gait made for other muscles often jams the new body for good.
                afresh=0 if _muscles(genome) == _muscles(parent.genome) else settings.blank_life,
            )
        return order, mutations

    def welcome(self, number: int, order: Order, mutations: list[str], outcome: Outcome) -> None:
        """Archive a child, and give it a place unless it cheated."""
        details, alive = dict(outcome.details), outcome.rejected is None
        if not alive:
            details["rejected"] = outcome.rejected
        island, score = self.home(number), outcome.score
        self.archive.add(
            Creature(number, order.genome, island, alive, score, tuple(mutations), details)
        )

    def film_the_best(self) -> None:
        """Replays of the best of each island, for the viewer."""
        for island, members in self._inhabited().items():
            best = max(members, key=lambda c: c.score)
            path = self.archive.replay_path(best.id)
            if not path.exists():
                brain, course = self.archive.brain_path(best.id), best.genome.generation
                film(best.genome, brain, course, path, tuple(self.settings.islands[island]))

    def summary(self, generation: int) -> dict:
        population = self.archive.population()
        born = self.archive.creatures("generation = ?", generation)
        reasons = [c.details["rejected"].split(":")[0] for c in born if "rejected" in c.details]
        return {
            "generation": generation,
            "islands": {name: _standing(members) for name, members in self._inhabited().items()},
            "segments": round(statistics.mean(len(c.genome.segments) for c in population), 1),
            "mass": round(statistics.mean(c.genome.mass for c in population), 1),
            "rejected": dict(Counter(reasons)),
        }

    def _inhabited(self) -> dict[str, list[Creature]]:
        return {name: members for name, members in self.archipelago.living().items() if members}


def _standing(members: list[Creature]) -> dict:
    best = max(members, key=lambda c: c.score)
    return {
        "median": round(statistics.median(c.score for c in members), 2),
        "best": round(best.score, 2),
        "champion": best.id,
    }


def _muscles(genome: Genome) -> set[str]:
    return {muscle.id for muscle in genome.muscles}


def _quiet() -> None:
    wp.config.log_level = wp.LOG_WARNING


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ancestor", type=Path, default=Path("creatures/ancestor.json"))
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--children", type=int, default=Settings.children)
    parser.add_argument("--together", type=int, default=Settings.together)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blank", action="store_true", help="train every child from scratch")
    parser.add_argument(
        "--ground", nargs="+", choices=("endless", *KINDS), metavar="KIND",
        help="a single island instead of the archipelago: the blocks of its courses "
        f"({', '.join(KINDS)}), or endless for a flat plane",
    )  # fmt: skip
    args = parser.parse_args()
    _quiet()
    islands = dict(ISLANDS)
    if args.ground:
        kinds = tuple(kind for kind in args.ground if kind != "endless")
        islands = {"+".join(args.ground): kinds}
    settings = Settings(
        seed=args.seed,
        children=args.children,
        together=args.together,
        inherit=not args.blank,
        islands=islands,
    )
    with Archive(args.folder) as archive:
        evolution = Evolution(archive, Genome.load(args.ancestor), settings)
        evolution.run(args.generations, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
