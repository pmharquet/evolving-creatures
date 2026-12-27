"""A meadow to live in: a plain, a hill and a pond, each with as much food as the others.

Nothing says where to go. The pond is the hill upside down: as wide, with banks as gentle, so that a
body able to climb one can leave the other. Food is spread over all of each, and none is enough for
a life: creatures have to travel. Heights are in meters, and creatures are born in the middle, at
x = y = 0. It is cut off square, and walls stand all around.
"""

import numpy as np

from .course import CELL, DRY, Course

MEADOW = "meadow"  # its name among the kinds of ground
EDGE = 8.0  # m from the middle to each wall
AWAY = 4.5  # m from the middle to the top of the hill, and to the deepest of the pond
APART = 105.0  # degrees between both, at least
FOOT, TOP = 3.4, 1.0  # m; radius of the hill, and of its flat top; the same for the pond
SLOPES = (10.0, 25.0)  # degrees; at 45, no creature ever left the pond
SURFACE = -0.03  # m; of the water
PLACES = ("plain", "hill", "pond")
EACH = 12  # pieces of food in each place, in this order
FOOD_RADIUS = 0.1  # m
APART_FOOD = 1.0  # m between two pieces
CRADLE = 0.8  # m around the birth place without food

SIDE = 2 * round(EDGE / CELL) + 1
AXIS = (np.arange(SIDE) - SIDE // 2) * CELL


def make_meadow(seed: int) -> Course:
    rng = np.random.default_rng([seed, 5])
    steep, deep = rng.random(2)
    up, down = (np.tan(np.radians(SLOPES[0] + s * (SLOPES[1] - SLOPES[0]))) for s in (steep, deep))
    first = rng.uniform(0, 2 * np.pi)
    second = first + np.radians(rng.uniform(APART, 360 - APART))
    hill, pond = (AWAY * np.array([np.cos(a), np.sin(a)]) for a in (first, second))

    def inside(center, x, y):
        """How far from the edge of a place, no more than its flat middle: 0 out of it."""
        return FOOT - np.hypot(x - center[0], y - center[1]).clip(TOP, FOOT)

    x, y = np.meshgrid(AXIS, AXIS)
    bank = inside(pond, x, y)
    heights = (up * inside(hill, x, y) - down * bank).astype(np.float32)
    water = np.where(bank > 0, SURFACE, DRY).astype(np.float32)

    def in_the_open(p):
        return np.hypot(*p) > CRADLE

    def on_the_plain(p):
        return in_the_open(p) and not inside(hill, *p) and not inside(pond, *p)

    plain = _scatter(rng, np.zeros(2), EDGE - 0.4, on_the_plain)
    slope, middle = (_scatter(rng, c, FOOT - 2 * FOOD_RADIUS, in_the_open) for c in (hill, pond))
    depth = down * inside(pond, *middle.T)
    # At any height, from the bottom to the surface: some is only for those who rise to it.
    sunk = rng.uniform(
        np.minimum(FOOD_RADIUS, depth / 2), np.maximum(depth - FOOD_RADIUS, depth / 2)
    )
    food = np.concatenate(
        [
            np.column_stack([plain, np.full(EACH, FOOD_RADIUS)]),
            np.column_stack([slope, up * inside(hill, *slope.T) + FOOD_RADIUS]),
            np.column_stack([middle, -sunk]),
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
        walls=(2 * EDGE, 2 * EDGE),
        food=food,
    )


def _scatter(rng, center, radius: float, allowed) -> np.ndarray:
    """Random places in a disc, none too close to another."""
    places: list[np.ndarray] = []
    while len(places) < EACH:
        angle, away = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.random())
        p = center + away * np.array([np.cos(angle), np.sin(angle)])
        if allowed(p) and all(np.hypot(*(p - q)) >= APART_FOOD for q in places):
            places.append(p)
    return np.array(places)
