"""Does a child do better with its parent's brain than with a blank one?

uv run python bench/inheritance.py runs/flat --children 32

Children whose muscles changed lived both lives, so the archive already has the answer. Among the
others, some are reared again from scratch, for as long as a founder, in the scenery and on the
starts where they were scored. The two groups are told apart since their scores have little in
common, which made the median of a mixed sample mostly a matter of luck.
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
    parser.add_argument("--children", type=int, default=32)
    args = parser.parse_args()

    with Archive(args.folder) as archive:
        settings = Settings(**archive.get("settings"))
        born = [c for c in archive.creatures("generation > 0") if None not in c.details["lives"]]
    lives = [c.details["lives"] for c in born]
    both = [pair for pair in lives if len(pair) == 2]
    same = [c for c, life in zip(born, lives, strict=True) if len(life) == 1]
    size = min(args.children, len(same))
    chosen = np.random.default_rng(0).choice(len(same), size=size, replace=False)
    with ProcessPoolExecutor(settings.together, get_context("spawn")) as pool:
        waiting = [
            pool.submit(reach, c.genome, settings.blank_life, c.number, tuple(settings.ground))
            for c in (same[i] for i in chosen)
        ]
        again = [life.result() for life in waiting]
    pairs = [(same[i].details["lives"][0], blank) for i, blank in zip(chosen, again, strict=True)]
    print(json.dumps({"muscles changed": compare(both), "same muscles": compare(pairs)}))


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
