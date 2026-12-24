"""Does evolution owe its progress to inherited brains, to better bodies, or to longer training?

uv run python bench/inheritance.py runs/flat --children 40

- Archived children are reared again from scratch, once with the budget of an inheriting child
  and once with 2.5 times more, on the courses where they were scored.
- The ancestor, never mutated, is trained for as long as the brains now alive, which add up the
  lives of a whole lineage.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import warp as wp

from evolving_creatures.archive import Archive, Creature
from evolving_creatures.evolution import Settings
from evolving_creatures.genome import Genome
from evolving_creatures.training import EVALUATION_SEED, evaluate, live


def reach(genome: Genome, decisions: int, seed: int, course: int) -> float:
    """Median distance after a life that starts with a blank brain."""
    wp.config.log_level = wp.LOG_WARNING
    return evaluate(genome, live(genome, decisions, seed), EVALUATION_SEED + course).distance


def schooling(creature: Creature | None, family: dict[str, Creature], settings: Settings) -> int:
    """Decisions behind a brain, from the last blank start of its lineage."""
    total = 0
    while creature:
        lives = creature.details["lives"]
        inherited, *afresh = (float("-inf") if life is None else life for life in lives)
        if creature.genome.parent is None or any(life > inherited for life in afresh):
            return total + settings.blank_life
        total += settings.inherited_life
        creature = family.get(creature.genome.parent)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--children", type=int, default=40)
    parser.add_argument("--controls", type=int, default=6)
    args = parser.parse_args()

    with Archive(args.folder) as archive:
        settings = Settings(**archive.get("settings"))
        ancestor = archive.creatures("number = 0")[0].genome
        born = [c for c in archive.creatures("generation > 0") if None not in c.details["lives"]]
        last = max(c.genome.generation for c in born)
        family = {c.id: c for c in archive.creatures()}
        lineage = statistics.median_low(
            schooling(c, family, settings) for c in archive.population()
        )
    chosen = np.random.default_rng(0).choice(len(born), size=args.children, replace=False)
    children = [born[i] for i in sorted(chosen)]
    budgets = {"blank, same budget": settings.inherited_life, "blank, longer": settings.blank_life}
    with ProcessPoolExecutor(settings.together, get_context("spawn")) as pool:
        waiting = {
            name: [
                pool.submit(reach, c.genome, decisions, c.number, c.genome.generation)
                for c in children
            ]
            for name, decisions in budgets.items()
        }
        controls = [pool.submit(reach, ancestor, lineage, s, last) for s in range(args.controls)]
        scores = {"inherited": [c.details["lives"][0] for c in children]}
        scores |= {name: [life.result() for life in lives] for name, lives in waiting.items()}
        unchanged = [round(life.result(), 2) for life in controls]

    result = {"medians": {n: round(statistics.median(v), 2) for n, v in scores.items()}}
    for name in budgets:
        pairs = list(zip(scores["inherited"], scores[name], strict=True))
        result[f"inherited beats {name}"] = f"{sum(a > b for a, b in pairs)} of {len(pairs)}"
    result["ancestor trained as long as a lineage"] = {"decisions": lineage, "scores": unchanged}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
