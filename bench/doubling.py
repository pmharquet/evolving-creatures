"""Has the median score doubled, on starts that played no part in the selection?

uv run python bench/doubling.py runs/flat

Selection keeps lucky scores, so the brains of generation 0 and of the living population are
scored again on new starts. Newcomers still in the shelter are counted apart. The best three also
run with physics five times finer.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import warp as wp

from evolving_creatures.archive import Archive
from evolving_creatures.body import PHYSICS_STEP
from evolving_creatures.brain import Brain
from evolving_creatures.evolution import Settings, groups
from evolving_creatures.genome import Genome
from evolving_creatures.life import FINE_DECISIONS, FINE_STEP
from evolving_creatures.training import EVALUATION_SEED, evaluate

NEW_STARTS = EVALUATION_SEED + 9999  # no generation ever gets there


def again(genome: Genome, brain: Path, kinds: tuple[str, ...]) -> float:
    wp.config.log_level = wp.LOG_WARNING
    return round(evaluate(genome, Brain.load(brain), NEW_STARTS, kinds=kinds).distance, 2)


def short(genome: Genome, brain: Path, kinds: tuple[str, ...], step: float) -> float:
    wp.config.log_level = wp.LOG_WARNING
    score = evaluate(
        genome, Brain.load(brain), NEW_STARTS, decisions=FINE_DECISIONS, step=step, kinds=kinds
    )
    return round(score.distance, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--together", type=int, default=3)
    args = parser.parse_args()

    with Archive(args.folder) as archive:
        # Runs made before the shelter do not mention it.
        settings, living = (
            Settings(**{"newcomers": 0} | archive.get("settings")),
            archive.population(),
        )
        now, shelter = groups(living, max(c.genome.generation for c in living), settings)
        compared = {"start": archive.creatures("generation = 0"), "now": now}
        if shelter:
            compared["shelter"] = shelter
        kinds = tuple(settings.ground)
        brains = {c.id: archive.brain_path(c.id) for group in compared.values() for c in group}
    best = sorted(now, key=lambda c: -c.score)[:3]
    with ProcessPoolExecutor(args.together, get_context("spawn")) as pool:
        waiting = {
            name: [pool.submit(again, c.genome, brains[c.id], kinds) for c in group]
            for name, group in compared.items()
        }
        steps = {
            c.id: [
                pool.submit(short, c.genome, brains[c.id], kinds, step)
                for step in (PHYSICS_STEP, FINE_STEP)
            ]
            for c in best
        }
        scores = {name: [run.result() for run in runs] for name, runs in waiting.items()}
        finer = {name: [run.result() for run in runs] for name, runs in steps.items()}

    medians = {name: round(statistics.median(v), 2) for name, v in scores.items()}
    selected = {n: round(statistics.median(c.score for c in g), 2) for n, g in compared.items()}
    result = {
        "medians when selected": selected,
        "medians on new starts": medians,
        "ratio": round(medians["now"] / medians["start"], 2),
        "20 s at 5 ms and 1 ms": finer,
    } | {name: sorted(values) for name, values in scores.items()}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
