"""Train blank brains for one creature and score them.

uv run python -m evolving_creatures.train creatures/ancestor.json --seeds 0 1 2
"""

import argparse
import json
import time
from pathlib import Path

import torch
import warp as wp

from .genome import Genome
from .recording import make_replay
from .replay import replay
from .training import EVALUATION_SEED, evaluate, live

BLANK_LIFE = 5_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genome", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--decisions", type=int, default=BLANK_LIFE)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING
    genome = Genome.load(args.genome)
    for seed in args.seeds:
        start = time.perf_counter()
        brain = live(genome, args.decisions, seed)
        trained = time.perf_counter()
        score = evaluate(genome, brain, record=True)
        result = {
            "creature": genome.id,
            "seed": seed,
            "distance": round(score.distance, 2),
            "worst_tenth": round(score.distances.quantile(0.1).item(), 2),
            "forward_share": round(score.forward_share, 3),
            "steady_share": round(score.steady_share, 3),
            "seconds_lived": round(score.lengths.float().mean().item() * 0.02, 1),
            "joules_spent": round(score.energy.mean().item()),
            "training_seconds": round(trained - start, 1),
            "evaluation_seconds": round(time.perf_counter() - trained, 1),
        }
        folder = args.output / f"{genome.id}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(brain.state_dict(), folder / "brain.pt")
        run = score.median_run
        frames = score.frames[: score.lengths[run], run].cpu().numpy()
        shown = {"distance": score.distance, "runs": len(score.distances)}
        make_replay(genome, frames, EVALUATION_SEED, shown).save(folder / "median.replay")
        (folder / "genome.json").write_text(genome.to_json(), encoding="utf-8")
        # Plain MuJoCo with a five times finer step: a gait that only works in the
        # training physics would fall apart here.
        fine = [replay(genome, brain, 20, step=0.001, seed=s) for s in range(3)]
        result["fine_step_meters_in_20_s"] = [round(d, 2) for d in fine]
        (folder / "score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
