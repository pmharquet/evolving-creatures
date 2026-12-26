"""One creature's life, from birth to score."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .brain import Brain
from .genome import Genome
from .recording import make_replay
from .training import EVALUATION_SEED, Score, courses, evaluate, live

# A record is only trusted if a five times finer physics confirms it.
FINE_STEP = 0.001
FINE_DECISIONS = 1000  # 20 s
FINE_SHARE = 0.5  # of the score that must survive
NOTICEABLE = 0.5  # m or meals; below this, both scores are noise
MAX_MEAN_SPEED = 10.0  # m/s; no honest body of this size goes faster


@dataclass(frozen=True)
class Order:
    """All it takes to rear a creature."""

    genome: Genome
    brain: Path  # where to save what it learned
    parent: Path | None  # brain to inherit, or None to start from scratch
    decisions: int
    seed: int
    course: int  # shared by a whole generation
    to_beat: float = float("inf")  # best score of its living rivals
    kinds: tuple[str, ...] = ()  # blocks of the courses, or a meadow; none for endless flat ground
    moved: bool = False  # the parent lived in another scenery: two lives, and the better is kept
    afresh: int = 0  # decisions of a second life, from scratch; the better one is kept
    film: Path | None = None  # where to save a typical run, if it is worth showing
    film_above: float = float("-inf")  # the score that makes it so


@dataclass(frozen=True)
class Outcome:
    score: float | None
    rejected: str | None
    details: dict = field(default_factory=dict)


def rear(order: Order) -> Outcome:
    start = time.perf_counter()
    genome, training = order.genome, 0.0
    parent = Brain.load(order.parent) if order.parent else None
    lives = [(parent, order.decisions, False)] + [(None, order.afresh, False)] * (order.afresh > 0)
    if order.moved:
        # Most do better once they learn again what senses usually say, but some lose their gait.
        lives.insert(0, (parent, order.decisions, True))
    course, ends = EVALUATION_SEED + order.course, []
    for teacher, decisions, moved in lives:
        born = time.perf_counter()
        brain = live(genome, decisions, order.seed, teacher, kinds=order.kinds, moved=moved)
        training += time.perf_counter() - born
        score = evaluate(genome, brain, course, record=bool(order.film), kinds=order.kinds)
        ends.append((score, brain))
    score, brain = max(ends, key=lambda end: (not end[0].broken, end[0].value))
    details = {
        "lives": [None if s.broken else round(s.value, 2) for s, _ in ends],
        "worst_tenth": round(score.results.quantile(0.1).item(), 3),
        "steady_share": round(score.steady_share, 3),
        "seconds_lived": round(score.lengths.float().mean().item() * 0.02, 1),
        "joules_spent": round(score.energy.mean().item()),
        "training_seconds": round(training, 1),
    }
    reason = _suspicion(genome, brain, score, order)
    details["total_seconds"] = round(time.perf_counter() - start, 1)
    if reason is None:
        brain.save(order.brain)
        if order.film and score.value > order.film_above:
            save_typical(genome, score, course, order.film, order.kinds)
    torch.cuda.empty_cache()  # bodies differ, so their buffers are rarely reusable
    return Outcome(round(score.value, 4), reason, details)


def _suspicion(genome: Genome, brain: Brain, score: Score, order: Order) -> str | None:
    """Why this creature cannot be trusted, if it cannot."""
    if score.broken:
        return "unstable physics"
    speeds = score.results / (score.lengths * 0.02)
    if not score.meals and speeds.max() > MAX_MEAN_SPEED:
        return "unrealistic speed"
    if score.value > order.to_beat:
        coarse = score.after(FINE_DECISIONS)
        seed = EVALUATION_SEED + order.course
        fine = evaluate(
            genome, brain, seed, decisions=FINE_DECISIONS, step=FINE_STEP, kinds=order.kinds
        ).value
        if fine < FINE_SHARE * coarse and coarse > NOTICEABLE:
            return f"finer physics disagrees: {fine:.2f} instead of {coarse:.2f} in 20 s"
    return None


def film(
    genome: Genome, brain: Path, course: int, output: Path, kinds: tuple[str, ...] = ()
) -> None:
    """Save the run closest to the creature's score."""
    seed = EVALUATION_SEED + course
    score = evaluate(genome, Brain.load(brain), seed, record=True, kinds=kinds)
    save_typical(genome, score, seed, output, kinds)


def save_typical(
    genome: Genome, score: Score, seed: int, output: Path, kinds: tuple[str, ...] = ()
) -> None:
    run, unit = score.typical_run, "meals" if score.meals else "distance"
    frames, eaten = score.recorder.run(run, score.lengths[run].item())
    shown = {unit: score.value, "runs": len(score.results)}
    # Evaluation runs one creature on each course.
    course = courses(seed, kinds)[run] if kinds else None
    make_replay(genome, frames, seed, shown, course, eaten).save(output)
