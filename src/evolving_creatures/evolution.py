"""Evolve bodies, generation after generation.

uv run python -m evolving_creatures.evolution runs/hills --ground rough up down

Interrupt it at any time and run the same command again: it resumes where it stopped.

A new kind of body is always worse at first than one refined for generations. So one birth in four
belongs to a wave of newcomers, which compete only with each other for three generations. Then they
leave this shelter, and a new wave starts.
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
from functools import cached_property
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

from .archive import Archive, Creature
from .course import KINDS
from .genome import Genome
from .life import Order, Outcome, film, rear
from .meadow import MEADOW
from .mutation import founder, mutate, overhaul

TOURNAMENT = 4

Teacher = tuple[Genome, Path]  # the creature that hands down its brain, and where this brain is


@dataclass(frozen=True)
class Settings:
    seed: int = 0
    population: int = 64  # births in each generation, and living creatures out of the shelter
    newcomers: int = 4  # one birth in this many is for the shelter; 0 for no shelter
    sheltered: int = 3  # generations that a wave of newcomers stays apart
    together: int = 3  # creatures reared at the same time, each in its own process
    blank_life: int = 6_000_000  # decisions
    inherited_life: int = 3_000_000
    inherit: bool = True
    ground: tuple[str, ...] = ()  # kinds of blocks of the courses, or meadow; none for a plane
    starters: tuple[str, ...] = ()  # creatures of other runs to start from; none for random bodies


class Evolution:
    def __init__(self, archive: Archive, settings: Settings):
        chosen = json.loads(json.dumps(asdict(settings)))  # as the archive gives it back
        saved = {"starters": []} | archive.get("settings", chosen)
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
                self.make_room(number, generation)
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
        """What to rear, and the mutations that led to it."""
        settings, name = self.settings, f"c{number}"
        siblings = self.archive.creatures("generation = ? AND alive", generation)
        rng = np.random.default_rng([settings.seed, number])
        genome, mutations, teacher = self.shape(number, generation, rng)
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
        if teacher and settings.inherit:
            body, brain = teacher
            order = replace(
                order,
                parent=brain,
                moved=not generation,  # only creatures of other runs teach the first generation
                decisions=settings.inherited_life,
                # A gait made for other muscles often jams the new body for good.
                afresh=0 if _muscles(genome) == _muscles(body) else settings.blank_life,
            )
        return order, mutations

    def shape(
        self, number: int, generation: int, rng: np.random.Generator
    ) -> tuple[Genome, list[str], Teacher | None]:
        """A body, the mutations that led to it, and who hands down its brain."""
        name, settings = f"c{number}", self.settings
        if not generation and self.starters:
            # Each starter as it is, then its children, as many for each.
            turn, first = divmod(number, len(self.starters))
            starter = self.starters[first]
            changed = mutate(starter[0], name, rng, generation) if turn else (starter[0], [])
            return *changed, starter
        if not generation:
            return founder(name, rng), [], None
        rivals = self.rivals(number, generation)
        wave_starts = (generation - 1) % settings.sheltered == 0 or not rivals
        if not (is_newcomer(number, generation, settings) and wave_starts):
            parent = choose_parent(rivals, rng)
            teacher = parent.genome, self.archive.brain_path(parent.id)
            return *mutate(parent.genome, name, rng, generation), teacher
        # Half of a wave is random. The other half are living bodies, changed beyond recognition.
        # All start with a blank brain, so that bodies are compared, not what ancestors learned.
        if number // settings.newcomers % 2:
            return founder(name, rng, generation), [], None
        model = choose_parent(groups(self.archive.population(), generation, settings)[0], rng)
        return *overhaul(model.genome, name, rng, generation), None

    @cached_property
    def starters(self) -> list[Teacher]:
        """Creatures of other runs, as the first ones of this run."""
        found = []
        for k, place in enumerate(map(Path, self.settings.starters)):
            brain = place.parent / "brains" / f"{place.name}.pt"
            if not brain.exists():
                raise SystemExit(f"no creature to start from: {place}")
            with Archive(place.parent) as other:
                (creature,) = other.creatures("id = ?", place.name)
            found.append((replace(creature.genome, id=f"c{k}", parent=None, generation=0), brain))
        return found

    def rivals(self, number: int, generation: int) -> list[Creature]:
        """The living creatures that a newborn competes with."""
        outside, shelter = groups(self.archive.population(), generation, self.settings)
        return shelter if is_newcomer(number, generation, self.settings) else outside

    def make_room(self, number: int, generation: int) -> None:
        """Retire the oldest rivals of a newborn, however good they are: luck fades, and lineages
        must renew."""
        room, rivals = self.settings.population, self.rivals(number, generation)
        if is_newcomer(number, generation, self.settings):
            room //= self.settings.newcomers
        crowd = max(0, len(rivals) - room)
        self.archive.retire([c.number for c in rivals[:crowd]])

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
        population, shelter = groups(self.archive.population(), generation, self.settings)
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
        } | self.shelter_summary(shelter)

    def shelter_summary(self, shelter: list[Creature]) -> dict:
        if not shelter:
            return {}
        best = max(shelter, key=lambda c: c.score)
        return {
            "shelter": {
                "median": round(statistics.median(c.score for c in shelter), 2),
                "best": round(best.score, 2),
                "champion": best.id,
            }
        }


def is_newcomer(number: int, generation: int, settings: Settings) -> bool:
    """Whether a creature is born in the shelter. Spread over the generation, one in each group."""
    share = settings.newcomers
    return bool(generation and share) and number % share == share - 1


def groups(
    living: list[Creature], generation: int, settings: Settings
) -> tuple[list[Creature], list[Creature]]:
    """Those out of the shelter, and the wave of newcomers that is still inside."""
    outside, shelter = [], []
    for creature in living:
        born = creature.genome.generation
        inside = is_newcomer(creature.number, born, settings) and (
            (born - 1) // settings.sheltered == (generation - 1) // settings.sheltered
        )
        (shelter if inside else outside).append(creature)
    return outside, shelter


def choose_parent(rivals: list[Creature], rng: np.random.Generator) -> Creature:
    """The best of a few creatures drawn at random."""
    drawn = rng.choice(len(rivals), size=min(TOURNAMENT, len(rivals)), replace=False)
    return max((rivals[k] for k in drawn), key=lambda c: c.score)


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
    parser.add_argument(
        "--newcomers", type=int, default=Settings.newcomers,
        help="one birth in this many is for the shelter; 0 for no shelter",
    )  # fmt: skip
    parser.add_argument("--together", type=int, default=Settings.together)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blank", action="store_true", help="train every child from scratch")
    parser.add_argument(
        "--ground", nargs="+", choices=("endless", MEADOW, *KINDS), metavar="KIND",
        default=["endless"],
        help=f"what the courses are made of ({', '.join(KINDS)}), endless for a flat plane, or "
        "meadow for a place to find food in",
    )  # fmt: skip
    parser.add_argument(
        "--from", nargs="+", default=[], metavar="RUN/ID", dest="starters",
        help="start from these creatures of other runs, with their brains, not from random bodies",
    )  # fmt: skip
    args = parser.parse_args()
    if MEADOW in args.ground and len(args.ground) > 1:
        parser.error("a meadow cannot be mixed with other kinds of ground")
    if len(args.starters) > args.population:
        parser.error("more creatures to start from than births in a generation")
    _quiet()
    settings = Settings(
        seed=args.seed,
        population=args.population,
        newcomers=args.newcomers,
        together=args.together,
        inherit=not args.blank,
        ground=tuple(kind for kind in args.ground if kind != "endless"),
        starters=tuple(Path(place).as_posix() for place in args.starters),
    )
    with Archive(args.folder) as archive:
        Evolution(archive, settings).run(args.generations, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
