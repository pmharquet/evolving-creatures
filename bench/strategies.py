"""How many lasting species does a run have, and do they get by in different ways?

uv run python bench/strategies.py runs/courses

A species lasts if it kept its places for at least 10 generations and still has them. Two
species have different strategies if their bodies differ by a limb or a muscle, and if at
least two of these differ by half or more between their best members: strokes per second,
speed, joules per meter, share of the time segments touch the ground.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from evolving_creatures.archive import Archive, Creature
from evolving_creatures.brain import Brain
from evolving_creatures.genome import Genome
from evolving_creatures.sim import DECISION_TIME, rotate
from evolving_creatures.species import structure
from evolving_creatures.terrain import Terrain
from evolving_creatures.training import EVALUATION_SEED, Score, courses, evaluate

LASTING = 10  # generations
CONTRAST = 1.5
FRESH_COURSES = 9_999  # never used by any generation
TOUCHING = 0.005  # m


def gait(genome: Genome, score: Score, ground: Terrain) -> dict[str, float]:
    decisions, runs, _ = score.frames.shape
    n = len(genome.segments)
    alive = torch.arange(decisions, device="cuda")[:, None] < score.lengths
    poses = score.frames[:, :, : 7 * n].view(decisions, runs, n, 7)
    lengths = torch.tensor([s.length for s in genome.segments], device="cuda")
    radii = torch.tensor([s.radius for s in genome.segments], device="cuda")
    along = torch.zeros_like(poses[..., :3])
    along[..., 0] = lengths
    lane = torch.arange(runs, device="cuda")[None, :, None].expand(decisions, -1, n)
    touching = torch.zeros(decisions, runs, n, dtype=torch.bool, device="cuda")
    for end in (poses[..., :3], poses[..., :3] + rotate(poses[..., 3:7], along)):
        gap = end[..., 2] - ground.ground(lane, end[..., 0], end[..., 1]) - radii
        touching |= gap < TOUCHING

    # Strokes: the main rhythm of the muscles, over every run and muscle.
    muscles = score.frames[:, :, 7 * n : 7 * n + len(genome.muscles)]
    window = int(score.lengths.min())
    waves = muscles[:window] - muscles[:window].mean(0)
    power = torch.fft.rfft(waves, dim=0).abs().square().sum((1, 2))
    rhythm = torch.fft.rfftfreq(window, DECISION_TIME)[power[1:].argmax().item() + 1]
    seconds = score.lengths * DECISION_TIME
    return {
        "strokes per second": round(rhythm.item(), 2),
        "speed": round((score.distances / seconds).median().item(), 3),
        "joules per meter": round((score.energy / score.distances.clamp(min=0.01)).median().item()),
        "touching": round(touching[alive].float().mean().item(), 2),
    }


def study(best: Creature, brain: Brain, kinds: tuple[str, ...]) -> dict:
    seed = EVALUATION_SEED + FRESH_COURSES
    drawn = courses(seed, kinds)
    score = evaluate(best.genome, brain, seed, record=True, kinds=kinds)
    first = np.array([course.kinds[0] for course in drawn])
    reach = {
        kind: round(score.distances[torch.from_numpy(first == kind).cuda()].median().item(), 2)
        for kind in kinds
        if (first == kind).any()
    }
    return {
        "distance": round(score.distance, 2),
        "body": {k: v for k, v in sorted(_counts(best.genome).items()) if v},
        "gait": gait(best.genome, score, Terrain(drawn)),
        "distance by first block": reach,
    }


def _counts(genome: Genome) -> dict[str, int]:
    parts = structure(genome)
    return {k: round(v if k in ("segment", "limb") else 2 * v) for k, v in parts.items()}


def different(a: dict, b: dict) -> bool:
    bodies = any(a["body"].get(k, 0) != b["body"].get(k, 0) for k in ("limb", "muscle"))
    contrasts = 0
    for key, value in a["gait"].items():
        low, high = sorted((max(value, 1e-3), max(b["gait"][key], 1e-3)))
        contrasts += high >= CONTRAST * low
    return bodies and contrasts >= 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    with Archive(args.folder) as archive:
        kinds = tuple(archive.get("settings")["kinds"])
        last = len(archive.get("history")) - 1
        found = {}
        for species in archive.species():
            members = [c for c in archive.population() if c.species == species.id]
            if species.ended is not None or last - species.born < LASTING or not members:
                continue
            best = max(members, key=lambda c: c.score)
            brain = Brain.load(archive.brain_path(best.id))
            found[species.id] = {"since": species.born, "best": best.id} | study(best, brain, kinds)
            print(species.id, json.dumps(found[species.id]), flush=True)
    # The largest group in which every pair differs.
    groups = (
        group
        for size in range(len(found), 0, -1)
        for group in itertools.combinations(found, size)
        if all(different(found[a], found[b]) for a, b in itertools.combinations(group, 2))
    )
    group = next(groups, ())
    print(json.dumps({"lasting": len(found), "different strategies": len(group), "species": group}))


if __name__ == "__main__":
    main()
