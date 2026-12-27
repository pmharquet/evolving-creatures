"""Does a child do better with its parent's brain than with a blank one?

uv run python bench/inheritance.py runs/flat --children 32

Some children are reared again from scratch, for as long, in the scenery and on the starts where
they were scored. Those whose muscles changed are told apart, since the scores of the two groups
have little in common, which made the median of a mixed sample mostly a matter of luck.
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
from evolving_creatures.genome import Genome
from evolving_creatures.training import evaluate, live


def reach(genome: Genome, decisions: int, seed: int, kinds: tuple[str, ...]) -> float:
    """Median distance after a life that starts with a blank brain."""
    wp.config.log_level = wp.LOG_WARNING
    brain = live(genome, decisions, seed, kinds=kinds)
    return evaluate(genome, brain, kinds=kinds).value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--children", type=int, default=32, help="in each of the two groups")
    args = parser.parse_args()

    with Archive(args.folder) as archive:
        settings = archive.get("settings")
        kinds = tuple(settings["ground"])
        muscles = {c.id: {m.id for m in c.genome.muscles} for c in archive.creatures()}
        born = [c for c in archive.creatures("generation > 0") if c.score is not None]
    groups = {"muscles changed": [], "same muscles": []}
    for c in born:
        same = muscles[c.id] == muscles[c.genome.parent]
        groups["same muscles" if same else "muscles changed"].append(c)
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor(settings["together"], get_context("spawn")) as pool:
        waiting = {}
        for name, children in groups.items():
            size = min(args.children, len(children))
            chosen = [children[i] for i in rng.choice(len(children), size=size, replace=False)]
            waiting[name] = [
                (c.score, pool.submit(reach, c.genome, settings["life"], c.number, kinds))
                for c in chosen
            ]
        pairs = {
            name: [(score, life.result()) for score, life in lives]
            for name, lives in waiting.items()
        }
    print(json.dumps({name: compare(lives) for name, lives in pairs.items()}))


def compare(pairs: list) -> dict:
    """Of (inherited, blank) distances."""
    inherited, blank = zip(*pairs, strict=True)
    return {
        "children": len(pairs),
        "inherited": round(statistics.median(inherited), 2),
        "blank": round(statistics.median(blank), 2),
        "inherited is better": sum(a > b for a, b in pairs),
    }


if __name__ == "__main__":
    main()
