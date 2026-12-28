from dataclasses import replace

import numpy as np
import pytest
import torch

from creatures import BRANCHED, QUADRUPED
from evolving_creatures.course import make_course
from evolving_creatures.meadow import EACH, PLACES, make_meadow
from evolving_creatures.mutation import Mutator, founder
from evolving_creatures.ways import Observer, apart, gap

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def test_the_gap_between_two_ways_is_a_distance():
    one, other = {"a": 0.0, "b": 1.0}, {"b": 0.6, "a": 0.3}
    assert gap(one, one) == 0 and gap(one, other) == gap(other, one) == pytest.approx(0.5)


def test_bodies_are_apart_by_the_blocks_they_do_not_share():
    stranger = founder("c", np.random.default_rng(0))
    assert apart(QUADRUPED, QUADRUPED) == 0
    assert apart(QUADRUPED, stranger) == apart(stranger, QUADRUPED) == 1
    trunk, *legs = QUADRUPED.blocks
    longer = replace(QUADRUPED, blocks=(replace(trunk, size=(0.9, *trunk.size[1:])), *legs))
    shared = sum(block.size[0] for block in QUADRUPED.blocks)
    assert apart(QUADRUPED, longer) == pytest.approx(0.45 / (shared + 0.45))
    for seed in range(10):
        stub = Mutator("c", np.random.default_rng(seed)).add_block(QUADRUPED)
        assert 0 < apart(QUADRUPED, stub) < 0.15


@pytest.fixture(params=["plane", "steps", "meadow"])
def env(request):
    from evolving_creatures.env import World
    from evolving_creatures.foraging import Foraging
    from evolving_creatures.terrain import Terrain

    if request.param == "plane":
        return World(BRANCHED, 4, 0)
    if request.param == "steps":
        return World(BRANCHED, 4, 0, terrain=Terrain([make_course(1, ("steps",))]))
    return Foraging(BRANCHED, 4, 0, terrain=Terrain([make_meadow(1), make_meadow(2)]))


def live(env, strength: float, decisions: int = 150) -> dict[str, float]:
    observer, everyone = Observer(env), torch.ones(4, dtype=torch.bool, device="cuda")
    for t in range(decisions):
        if t % 10 == 0:  # muscles average out faster changes
            pulls = strength * torch.randn(4, env.actions, device="cuda") - 2.0
        env.step(pulls)
        observer.watch(everyone)
    return observer.way()


def test_a_body_that_lies_still_and_one_that_struggles_live_differently(env):
    still, wild = live(env, 0.0), live(env, 20.0)
    assert set(still) >= {"on the ground", "upright", "quick", "rolling"}
    assert all(0 <= value <= 1 for way in (still, wild) for value in way.values())
    assert still["quick"] < wild["quick"]
    assert still["on the ground"] > 0.5 and still["rolling"] < 0.2
    assert (set(PLACES) <= set(still)) == hasattr(env, "eaten")


def test_where_food_is_found_counts_only_while_alive():
    from evolving_creatures.foraging import Foraging
    from evolving_creatures.terrain import Terrain

    env = Foraging(BRANCHED, 4, 0, terrain=Terrain([make_meadow(1)]))
    observer = Observer(env)
    alive = torch.tensor([True, True, True, False], device="cuda")
    env.eaten[:, EACH : 2 * EACH] = 1  # all the food of the hill
    observer.watch(alive)
    way = observer.way()
    assert way["hill"] == pytest.approx(3 * EACH / (3 * EACH + 24), abs=1e-3)
    assert way["plain"] == pytest.approx(1 - way["hill"], abs=1e-3) and way["pond"] == 0
