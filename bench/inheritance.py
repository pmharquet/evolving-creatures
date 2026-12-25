"""Does evolution owe its progress to inherited brains, or to better bodies and longer training?

uv run python bench/inheritance.py runs/flat --children 40

Archived children are reared again from scratch, once with the budget of an inheriting child and
once with that of a founder, in the scenery and on the starts where they were scored.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

from evolving_creatures.archive import Archive
from evolving_creatures.evolution import Settings
from evolving_creatures.genome import Genome
from evolving_creatures.training import EVALUATION_SEED, evaluate, live


def reach(genome: Genome, decisions: int, seed: int, kinds: tuple[str, ...]) -> float:
    """Median distance after a life that starts with a blank brain."""
    wp.config.log_level = wp.LOG_WARNING
    brain = live(genome, decisions, seed, kinds=kinds)
    return evaluate(genome, brain, EVALUATION_SEED + genome.generation, kinds=kinds).distance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--children", type=int, default=40)
    args = parser.parse_args()

    with Archive(args.folder) as archive:
        settings = Settings(**archive.get("settings"))
        born = [c for c in archive.creatures("generation > 0") if None not in c.details["lives"]]
    chosen = np.random.default_rng(0).choice(len(born), size=args.children, replace=False)
    children = [born[i] for i in sorted(chosen)]
    budgets = {"blank, same budget": settings.inherited_life, "blank, longer": settings.blank_life}
    with ProcessPoolExecutor(settings.together, get_context("spawn")) as pool:
        waiting = {
            name: [
                pool.submit(reach, c.genome, decisions, c.number, tuple(settings.ground))
                for c in children
            ]
            for name, decisions in budgets.items()
        }
        scores = {"inherited": [c.details["lives"][0] for c in children]}
        scores |= {name: [life.result() for life in lives] for name, lives in waiting.items()}

    result = {"medians": {n: round(statistics.median(v), 2) for n, v in scores.items()}}
    for name in budgets:
        pairs = list(zip(scores["inherited"], scores[name], strict=True))
        result[f"inherited beats {name}"] = f"{sum(a > b for a, b in pairs)} of {len(pairs)}"
    print(json.dumps(result))


if __name__ == "__main__":
    main()
