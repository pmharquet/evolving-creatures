"""Do islands grow lasting species, that get by in different ways and do best at home?

uv run python bench/strategies.py runs/islands

The best of each island is studied. Its species lasts if its ancestors have lived there for at
least 10 generations: a lineage that a migrant replaced starts again from zero. Two species have
different strategies if their bodies differ by a limb or a muscle, and if at least two of these
differ by half or more: strokes per second, speed, joules per meter, share of the time segments
touch the ground. All run the same courses, made of every kind of block, so that the ground
cannot explain a difference. Then each one visits every island, as biologists do with plants.
"""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
import warp as wp

from evolving_creatures.archive import Archive, Creature
from evolving_creatures.brain import Brain
from evolving_creatures.course import KINDS
from evolving_creatures.genome import Genome
from evolving_creatures.sim import DECISION_TIME, rotate
from evolving_creatures.terrain import Terrain
from evolving_creatures.training import EVALUATION_SEED, Score, courses, evaluate

LASTING = 10  # generations
CONTRAST = 1.5
FRESH = EVALUATION_SEED + 9_999  # courses never used by any generation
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


def study(genome: Genome, brain: Path) -> dict:
    wp.config.log_level = wp.LOG_WARNING
    score = evaluate(genome, Brain.load(brain), FRESH, record=True, kinds=KINDS)
    parents = {s.parent for s in genome.segments}
    body = Counter(segment=len(genome.segments), limb=0)
    body["limb"] = sum(s.id not in parents for s in genome.segments)
    body.update(organ.type for organ in genome.organs)
    return {
        "distance on every kind of ground": round(score.distance, 2),
        "body": dict(sorted(body.items())),
        "gait": gait(genome, score, Terrain(courses(FRESH, KINDS))),
    }


def visit(genome: Genome, brain: Path, kinds: tuple[str, ...]) -> float:
    wp.config.log_level = wp.LOG_WARNING
    return round(evaluate(genome, Brain.load(brain), FRESH, kinds=kinds).distance, 2)


def settled(creature: Creature, family: dict[str, Creature]) -> int:
    """Generation since which its line of ancestors has lived on its island."""
    parent = family.get(creature.genome.parent)
    while parent and parent.island == creature.island:
        creature, parent = parent, family.get(parent.genome.parent)
    return creature.genome.generation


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
    parser.add_argument("--together", type=int, default=3)
    args = parser.parse_args()
    with Archive(args.folder) as archive:
        islands = {k: tuple(v) for k, v in archive.get("settings")["islands"].items()}
        last = len(archive.get("history")) - 1
        family = {c.id: c for c in archive.creatures()}
        best: dict[str, Creature] = {}
        for creature in sorted(archive.population(), key=lambda c: c.score):
            best[creature.island] = creature
        brains = {c.id: archive.brain_path(c.id) for c in best.values()}

    with ProcessPoolExecutor(args.together, get_context("spawn")) as pool:
        studies = {i: pool.submit(study, c.genome, brains[c.id]) for i, c in best.items()}
        visits = {
            i: {to: pool.submit(visit, c.genome, brains[c.id], islands[to]) for to in islands}
            for i, c in best.items()
        }
        found = {}
        for island, creature in best.items():
            since = settled(creature, family)
            reach = {to: run.result() for to, run in visits[island].items()}
            found[island] = {"best": creature.id, "since": since, "distance by island": reach}
            found[island] |= studies[island].result()
            print(island, json.dumps(found[island]), flush=True)

    lasting = [i for i, species in found.items() if last - species["since"] >= LASTING]
    # The largest group in which every pair differs.
    groups = (
        group
        for size in range(len(lasting), 0, -1)
        for group in itertools.combinations(lasting, size)
        if all(different(found[a], found[b]) for a, b in itertools.combinations(group, 2))
    )
    group = next(groups, ())
    at_home = [
        i for i in found
        if found[i]["distance by island"][i]
        == max(other["distance by island"][i] for other in found.values())
    ]  # fmt: skip
    print(
        json.dumps(
            {
                "generation": last,
                "lasting": lasting,
                "different strategies": len(group),
                "species": group,
                "best on their own island": at_home,
            }
        )
    )


if __name__ == "__main__":
    main()
