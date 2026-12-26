"""A round meadow to live in: a plain, a hill and a pond, each with as much food as the others.

Nothing says where to go. Food is far apart on the plain, close together on top of the hill and in
the pond: each place asks for something else, and pays differently. Heights are in meters, and
creatures are born in the middle, at x = y = 0.
"""

import numpy as np

from .course import CELL, DRY, Course

MEADOW = "meadow"  # its name among the kinds of ground
RADIUS = 8.0  # m, up to a steep rim that nothing needs to climb
RIM = 1.0  # m, how high
AWAY = 4.5  # m from the middle to the top of the hill, and to the deepest of the pond
APART = 105.0  # degrees between both, at least
FOOT, TOP = 3.4, 1.0  # m; radius of the hill, and of its flat top
SLOPES = (10.0, 25.0)  # degrees
POND = 2.0  # m; radius, banks included
DEPTHS = (0.3, 1.0)  # m
EACH = 12  # pieces of food in each place
FOOD_RADIUS = 0.1  # m
SPARSE, DENSE = 1.0, 0.35  # m between two pieces, on the plain and elsewhere
CRADLE = 0.8  # m around the birth place without food

SIDE = 2 * round((RADIUS + RIM) / CELL) + 1
AXIS = (np.arange(SIDE) - SIDE // 2) * CELL


def make_meadow(seed: int) -> Course:
    rng = np.random.default_rng([seed, 5])
    steep, deep = rng.random(2)
    slope = np.tan(np.radians(SLOPES[0] + steep * (SLOPES[1] - SLOPES[0])))
    depth = DEPTHS[0] + deep * (DEPTHS[1] - DEPTHS[0])
    first = rng.uniform(0, 2 * np.pi)
    second = first + np.radians(rng.uniform(APART, 360 - APART))
    hill, pond = (AWAY * np.array([np.cos(a), np.sin(a)]) for a in (first, second))

    x, y = np.meshgrid(AXIS, AXIS)
    rise = slope * (FOOT - np.hypot(x - hill[0], y - hill[1]).clip(TOP, FOOT))
    bank = POND - np.hypot(x - pond[0], y - pond[1])
    rim = (2 * (np.hypot(x, y) - RADIUS)).clip(0, RIM)
    heights = (rise + rim - bank.clip(0, depth)).astype(np.float32)
    water = np.where(bank > 0, -0.03, DRY).astype(np.float32)

    def on_the_plain(p):
        far = np.hypot(*(p - hill)) > FOOT and np.hypot(*(p - pond)) > POND + FOOD_RADIUS
        return far and np.hypot(*p) > CRADLE

    plain = _scatter(rng, np.zeros(2), RADIUS - 0.4, SPARSE, on_the_plain)
    top, middle = (_scatter(rng, center, TOP - 0.1, DENSE) for center in (hill, pond))
    food = np.concatenate(
        [
            np.column_stack([plain, np.full(EACH, FOOD_RADIUS)]),
            np.column_stack([top, np.full(EACH, slope * (FOOT - TOP) + FOOD_RADIUS)]),
            np.column_stack([middle, np.full(EACH, -depth / 2)]),  # it floats halfway down
        ]
    ).astype(np.float32)
    return Course(
        seed,
        ("plain", "hill", "pond"),
        (0.0, float(steep), float(deep)),
        heights,
        water,
        np.ones(1, np.float32),
        corner=(float(AXIS[0]), float(AXIS[0])),
        walls=None,
        food=food,
    )


def _scatter(rng, center, radius: float, spacing: float, allowed=lambda p: True) -> np.ndarray:
    """Random places in a disc, none closer to another than `spacing`."""
    places: list[np.ndarray] = []
    while len(places) < EACH:
        angle, away = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.random())
        p = center + away * np.array([np.cos(angle), np.sin(angle)])
        if allowed(p) and all(np.hypot(*(p - q)) >= spacing for q in places):
            places.append(p)
    return np.array(places)
