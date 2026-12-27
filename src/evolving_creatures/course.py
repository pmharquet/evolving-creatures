"""Procedural courses: a corridor of 10 m blocks, harder and harder, drawn from a seed.

Each block starts with a flat landing, then holds one kind of ground. Heights are in meters,
x is the distance along the corridor and y points left, both zero where creatures are born.
"""

from dataclasses import dataclass, field

import numpy as np

BLOCK = 10.0
LANDING = 2.0  # m of flat ground at the start of each block
BLOCKS = 12
FULL_DIFFICULTY = 3  # blocks after which nothing gets harder; few creatures leave the first
BEHIND = 5.0  # m of ground behind the first block
AHEAD = 5.0  # and after the last one
CORRIDOR = 4.0  # m, wall to wall
CELL = 0.1

COLUMNS = round((BEHIND + BLOCK * BLOCKS + AHEAD) / CELL) + 1
ROWS = round((CORRIDOR + 1.0) / CELL) + 1  # half a meter more on each side of the walls
X = np.linspace(-BEHIND, BLOCK * BLOCKS + AHEAD, COLUMNS)

KINDS = ("flat", "rough", "up", "down", "steps", "pool")
DRY = -1e3  # water level where there is none


@dataclass(frozen=True)
class Course:
    seed: int
    kinds: tuple[str, ...]
    difficulties: tuple[float, ...]  # from 0 to 1
    heights: np.ndarray  # (row, column)
    water: np.ndarray  # surface level, by (row, column) too
    grip: np.ndarray  # friction by block
    corner: tuple[float, float] = (-BEHIND, -(ROWS - 1) / 2 * CELL)  # x and y of the first cell
    # m between two walls across x, then across y, if there are any
    walls: tuple[float | None, float | None] = (None, CORRIDOR)
    food: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # places


def make_course(seed: int, kinds: tuple[str, ...] = KINDS) -> Course:
    rng = np.random.default_rng([seed, 4])
    heights = np.zeros((ROWS, COLUMNS), np.float32)
    water, grip = np.full_like(heights, DRY), np.ones(BLOCKS, np.float32)
    drawn = tuple(kinds[rng.integers(len(kinds))] for _ in range(BLOCKS))
    difficulties = tuple(
        float(min(1.0, (i + rng.random()) / FULL_DIFFICULTY)) for i in range(BLOCKS)
    )
    level = 0.0
    for i, (kind, hard) in enumerate(zip(drawn, difficulties, strict=True)):
        first = round((BEHIND + BLOCK * i) / CELL)
        inside = slice(first, first + round(BLOCK / CELL) + 1)
        along = X[inside] - BLOCK * i - LANDING  # negative on the landing
        length, rise = BLOCK - LANDING, np.zeros_like(along)
        if kind == "flat":
            grip[i] = 1.0 - 0.8 * hard
        elif kind in ("up", "down"):
            slope = np.tan(np.radians(3 + 22 * hard)) * (1 if kind == "up" else -1)
            rise = slope * along.clip(0, length)
        elif kind == "steps":
            height = (0.02 + 0.18 * hard) * (1 if rng.random() < 0.5 else -1)
            rise = height * np.ceil(along.clip(0, length) - 1e-6)
        elif kind == "pool":
            size, depth = 3 + 4.5 * hard, 0.15 + 0.85 * hard
            edge = np.minimum(along - 0.2, 0.2 + size - along)  # banks at 45 degrees
            rise = -edge.clip(0, depth)
            water[:, inside][:, rise < 0] = level - 0.03
        heights[:, inside] = level + rise
        if kind == "rough":
            heights[:, inside] += _bumps(rng, along, 0.02 + 0.18 * hard)
        level += float(rise[-1])
        heights[:, inside.stop :] = level
    return Course(seed, drawn, difficulties, heights, water, grip)


def _bumps(rng: np.random.Generator, along: np.ndarray, height: float) -> np.ndarray:
    """Smooth random bumps about 60 cm apart, fading out at both ends of the block."""
    coarse = rng.random((ROWS // 3 + 2, len(along) // 3 + 2))
    rows, columns = np.arange(ROWS) / 3, np.arange(len(along)) / 3
    r, c = rows.astype(int), columns.astype(int)
    fr, fc = (rows - r)[:, None], (columns - c)[None]
    fr, fc = fr * fr * (3 - 2 * fr), fc * fc * (3 - 2 * fc)
    low = coarse[r][:, c] * (1 - fc) + coarse[r][:, c + 1] * fc
    high = coarse[r + 1][:, c] * (1 - fc) + coarse[r + 1][:, c + 1] * fc
    fade = np.minimum(along, BLOCK - LANDING - along).clip(0, 0.5) / 0.5
    return height * (low * (1 - fr) + high * fr) * fade
