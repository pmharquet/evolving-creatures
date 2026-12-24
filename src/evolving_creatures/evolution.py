"""Evolve bodies, generation after generation.

uv run python -m evolving_creatures.evolution runs/flat --generations 20

Interrupt it at any time and run the same command again: it resumes where it stopped.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import warp as wp

from .archive import Archive, Creature
from .genome import Genome
from .life import Order, film, rear
from .mutation import mutate
from .species import Ecosystem

ANCESTORS = 8  # brains trained from scratch for the ancestor, as generation 0


@dataclass(frozen=True)
class Settings:
    seed: int = 0
    children: int = 64  # per generation
    blank_life: int = 5_000_000  # decisions
    inherited_life: int = 2_000_000
    inherit: bool = True


class Evolution:
    def __init__(self, archive: Archive, ancestor: Genome, settings: Settings):
        saved = archive.get("settings")
        if saved not in (None, asdict(settings)):
            raise SystemExit(f"{archive.folder} was started with other settings: {saved}")
        archive.put("settings", asdict(settings))
        self.archive, self.ancestor, self.settings = archive, ancestor, settings
        self.ecosystem = Ecosystem(archive)

    def run(self, generations: int, report=print) -> None:
        history = self.archive.get("history", [])
        for generation in range(len(history), generations + 1):
            start = time.perf_counter()
            self.breed(generation)
            ended = self.ecosystem.end_stagnant(generation)
            self.film_the_best()
            summary = self.summary(generation)
            summary |= {"ended": ended, "seconds": round(time.perf_counter() - start)}
            history.append(summary)
            self.archive.put("history", history)
            report(json.dumps(summary))

    def breed(self, generation: int) -> None:
        """Rear the generation's children, minus those already archived before a restart."""
        size = self.settings.children
        first = 0 if generation == 0 else ANCESTORS + (generation - 1) * size
        numbers = range(first, first + (size if generation else ANCESTORS))
        archived = {c.number for c in self.archive.creatures("generation = ?", generation)}
        for number in numbers:
            if number not in archived:
                self.welcome(number, *self.conceive(number, generation))

    def conceive(self, number: int, generation: int) -> tuple[Order, list[str]]:
        settings = self.settings
        order = Order(
            genome=replace(self.ancestor, id=f"c{number}"),
            brain=self.archive.brain_path(f"c{number}"),
            parent=None,
            decisions=settings.blank_life,
            seed=settings.seed * 1_000_000 + number,
            course=generation,
        )
        if generation == 0:
            return order, []
        rng = np.random.default_rng([settings.seed, number])
        parent = self.ecosystem.choose_parent(number, rng)
        genome, mutations = mutate(parent.genome, f"c{number}", rng, generation)
        rivals = self.ecosystem.living()[parent.species]
        order = replace(order, genome=genome, to_beat=max(c.score for c in rivals))
        if settings.inherit:
            order = replace(
                order,
                parent=self.archive.brain_path(parent.id),
                decisions=settings.inherited_life,
            )
        return order, mutations

    def welcome(self, number: int, order: Order, mutations: list[str]) -> None:
        """Rear a child, archive it, and give it a place if it deserves one."""
        genome, outcome, species = order.genome, rear(order), None
        if outcome.rejected is None:
            species = self.ecosystem.place(genome, outcome.score, genome.generation)
        details = dict(outcome.details)
        if species is None:
            details["rejected"] = outcome.rejected or "not good enough to found a species"
        alive = species is not None
        self.archive.add(
            Creature(number, genome, species, alive, outcome.score, tuple(mutations), details)
        )
        self.ecosystem.make_room()

    def film_the_best(self) -> None:
        """Replays of the best of each species, for the viewer."""
        for members in self.ecosystem.living().values():
            best = max(members, key=lambda c: c.score)
            path = self.archive.replay_path(best.id)
            if not path.exists():
                film(best.genome, self.archive.brain_path(best.id), best.genome.generation, path)

    def summary(self, generation: int) -> dict:
        population = self.archive.population()
        born = self.archive.creatures("generation = ?", generation)
        scores = [c.score for c in population]
        champion = max(population, key=lambda c: c.score)
        reasons = [c.details["rejected"].split(":")[0] for c in born if "rejected" in c.details]
        return {
            "generation": generation,
            "median": round(statistics.median(scores), 2),
            "best": round(champion.score, 2),
            "champion": champion.id,
            "species": {s: len(m) for s, m in self.ecosystem.living().items()},
            "segments": round(statistics.mean(len(c.genome.segments) for c in population), 1),
            "mass": round(statistics.mean(c.genome.mass for c in population), 1),
            "rejected": dict(Counter(reasons)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ancestor", type=Path, default=Path("creatures/ancestor.json"))
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--children", type=int, default=Settings.children)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blank", action="store_true", help="train every child from scratch")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    settings = Settings(seed=args.seed, children=args.children, inherit=not args.blank)
    with Archive(args.folder) as archive:
        evolution = Evolution(archive, Genome.load(args.ancestor), settings)
        evolution.run(args.generations, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
