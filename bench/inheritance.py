"""Does inheriting a brain help? Rear archived children again, but from scratch.

uv run python bench/inheritance.py runs/flat --children 40

The same bodies are trained with a blank brain, once with the budget the inheriting child had
and once with 2.5 times more. Everything else is identical, down to the evaluation courses.
"""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import warp as wp

from evolving_creatures.archive import Archive
from evolving_creatures.evolution import Settings
from evolving_creatures.training import EVALUATION_SEED, evaluate, live


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--children", type=int, default=40)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING

    with Archive(args.folder) as archive:
        settings = Settings(**archive.get("settings"))
        born = [c for c in archive.creatures("parent IS NOT NULL") if c.score is not None]
    chosen = np.random.default_rng(0).choice(len(born), size=args.children, replace=False)
    budgets = {"same": settings.inherited_life, "longer": settings.blank_life}
    scores = {"inherited": [], **{name: [] for name in budgets}}
    for i in sorted(chosen):
        child = born[i]
        scores["inherited"].append(child.score)
        for name, decisions in budgets.items():
            brain = live(child.genome, decisions, seed=child.number)
            course = EVALUATION_SEED + child.genome.generation
            scores[name].append(evaluate(child.genome, brain, course).distance)
        print(child.id, {name: round(values[-1], 2) for name, values in scores.items()}, flush=True)

    result = {"medians": {n: round(statistics.median(v), 2) for n, v in scores.items()}}
    for name in budgets:
        pairs = list(zip(scores["inherited"], scores[name], strict=True))
        result[f"inheritance beats {name}"] = f"{sum(a > b for a, b in pairs)} of {len(pairs)}"
    print(json.dumps(result))


if __name__ == "__main__":
    main()
