import numpy as np
import pytest

from evolving_creatures.course import CELL
from evolving_creatures.meadow import (
    APART,
    APART_FOOD,
    AWAY,
    CRADLE,
    EACH,
    EDGE,
    FOOD_RADIUS,
    FOOT,
    SLOPES,
    TOP,
    make_meadow,
)

SEEDS = range(30)


def height(meadow, x: float, y: float) -> float:
    """Of the ground at the closest cell."""
    column, row = (round((v - c) / CELL) for v, c in zip((x, y), meadow.corner, strict=True))
    return float(meadow.heights[row, column])


def test_a_seed_always_gives_the_same_meadow():
    one, same, other = make_meadow(3), make_meadow(3), make_meadow(4)
    np.testing.assert_array_equal(one.heights, same.heights)
    np.testing.assert_array_equal(one.food, same.food)
    assert not np.array_equal(one.food, other.food)


@pytest.mark.parametrize("seed", SEEDS)
def test_each_place_has_as_much_food_and_holds_it_where_it_can_be_eaten(seed):
    meadow = make_meadow(seed)
    plain, top, pond = np.split(meadow.food, 3)
    assert len(plain) == len(top) == len(pond) == EACH
    for x, y, z in plain:
        assert height(meadow, x, y) == pytest.approx(0, abs=0.02)  # the closest cell may rise
        assert z == pytest.approx(FOOD_RADIUS)
        assert np.hypot(x, y) > CRADLE
    for x, y, z in top:
        assert z - height(meadow, x, y) == pytest.approx(FOOD_RADIUS, abs=0.03)
    for x, y, z in pond:
        assert height(meadow, x, y) - 0.03 < z < 0
    for place in (plain, top, pond):
        gaps = np.hypot(*(place[:, None, :2] - place[None, :, :2]).T)
        assert gaps[~np.eye(EACH, dtype=bool)].min() >= APART_FOOD - 1e-4


@pytest.mark.parametrize("seed", SEEDS)
def test_a_pond_can_be_left_by_whoever_climbs_the_hill(seed):
    meadow = make_meadow(seed)
    for steps in np.gradient(meadow.heights, CELL):
        assert np.degrees(np.arctan(np.abs(steps).max())) <= SLOPES[1] + 0.1
    assert -FOOT <= meadow.heights.min() < -0.4


def test_the_hill_and_the_pond_stand_apart_at_the_same_distance():
    for seed in SEEDS:
        meadow = make_meadow(seed)
        hill, water = (
            meadow.corner + CELL * np.argwhere(place)[:, ::-1].mean(0)
            for place in (meadow.heights > 0.01, meadow.heights < -0.01)
        )
        assert np.hypot(*hill) == pytest.approx(AWAY, abs=0.1)
        assert np.hypot(*water) == pytest.approx(AWAY, abs=0.1)
        between = np.degrees(np.arctan2(*hill[::-1]) - np.arctan2(*water[::-1])) % 360
        assert APART - 2 < between < 362 - APART
        slope = np.degrees(np.arctan(meadow.heights.max() / (FOOT - TOP)))
        assert SLOPES[0] - 0.1 <= slope <= SLOPES[1] + 0.1
        assert height(meadow, 0, 0) == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_the_meadow_is_level_up_to_its_walls(seed):
    meadow = make_meadow(seed)
    assert meadow.walls == (2 * EDGE, 2 * EDGE)
    assert meadow.corner == pytest.approx((-EDGE, -EDGE))
    border = [meadow.heights[side] for side in ([0, -1], (slice(None), [0, -1]))]
    assert all((heights == 0).all() for heights in border)
