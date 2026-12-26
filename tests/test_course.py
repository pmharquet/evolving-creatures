import numpy as np
import pytest

from evolving_creatures.course import (
    BEHIND,
    BLOCK,
    BLOCKS,
    CELL,
    DRY,
    FULL_DIFFICULTY,
    KINDS,
    LANDING,
    make_course,
)


def profile(kind: str, block: int, seed: int = 0) -> np.ndarray:
    """Heights along the middle of one block."""
    first = round((BEHIND + BLOCK * block) / CELL)
    heights = make_course(seed, (kind,)).heights
    return heights[heights.shape[0] // 2, first : first + round(BLOCK / CELL) + 1]


def test_a_seed_always_gives_the_same_course():
    one, same, other = make_course(3), make_course(3), make_course(4)
    np.testing.assert_array_equal(one.heights, same.heights)
    assert one.kinds == same.kinds and one.kinds != other.kinds


def test_difficulty_grows_with_distance():
    levels = np.mean([make_course(s).difficulties for s in range(50)], axis=0)
    assert np.all(np.diff(levels[: FULL_DIFFICULTY + 1]) > 0)
    assert np.all(levels[FULL_DIFFICULTY:] == 1)


@pytest.mark.parametrize("kind", KINDS)
def test_blocks_start_with_a_landing_and_join_up(kind):
    course = make_course(1, (kind,))
    for block in range(BLOCKS):
        landing = profile(kind, block, seed=1)[: round(LANDING / CELL)]
        assert np.ptp(landing) < 1e-6
    # Nothing steeper than a bank of water or one step.
    assert np.abs(np.diff(course.heights, axis=1)).max() <= 0.2 + 1e-5


def test_each_kind_has_its_own_ground():
    last = FULL_DIFFICULTY
    assert np.ptp(profile("flat", last)) == 0
    assert 0.1 < np.ptp(profile("rough", last)) <= 0.2
    assert profile("up", last)[-1] - profile("up", last)[0] == pytest.approx(3.73, abs=0.05)
    assert profile("down", last)[-1] - profile("down", last)[0] == pytest.approx(-3.73, abs=0.05)
    assert abs(profile("steps", last)[-1] - profile("steps", last)[0]) == pytest.approx(1.6)
    assert np.ptp(profile("pool", last)) == pytest.approx(1.0, abs=0.01)
    assert make_course(0, ("flat",)).grip[last] == pytest.approx(0.2)


def test_only_pools_hold_water_and_it_covers_their_floor():
    for seed in range(20):
        course = make_course(seed)
        for block, kind in enumerate(course.kinds):
            first = round((BEHIND + BLOCK * block) / CELL)
            inside = slice(first + 1, first + round(BLOCK / CELL))
            wet = course.water[0, inside] > DRY
            assert wet.any() == (kind == "pool")
            floor = course.heights[:, inside][:, wet]
            assert np.all(
                floor.min(axis=1, initial=np.inf)
                <= course.water[0, inside][wet].max(initial=np.inf)
            )
