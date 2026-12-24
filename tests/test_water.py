from dataclasses import replace

import pytest
import torch

from creatures import ANCESTOR
from evolving_creatures.course import make_course
from evolving_creatures.env import World
from evolving_creatures.genome import Attachment, Fin, Float
from evolving_creatures.sim import DECISION_TIME
from evolving_creatures.terrain import Terrain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def dive(*organs, seconds: float = 4.0, push: float = 0.0) -> tuple[torch.Tensor, World]:
    """Height above the floor of a limp creature let go in the middle of 2 m of water."""
    course = make_course(0, ("flat",))
    course.water[:] = 2.0
    env = World(
        replace(ANCESTOR, organs=(*ANCESTOR.organs, *organs)), 8, 0, terrain=Terrain([course])
    )
    env.sim.qpos[:, 2] += 1.0
    env.sim.qvel[:, 0] = push
    heights = []
    for _ in range(round(seconds / DECISION_TIME)):
        env.step(torch.full((8, 1), -10.0, device="cuda"))
        heights.append(env.sim.center_of_mass[:, 2].median())
    assert env.unstable == 0 and env.saturated == 0
    return torch.stack(heights), env


def test_bare_bodies_sink_slowly_and_floats_bring_them_up():
    bare, _ = dive()
    floating, _ = dive(
        Float("a", Attachment("s1", 0.5, None)), Float("b", Attachment("s2", 0.5, None))
    )
    assert bare[-1] < bare[0] - 0.3
    assert (bare[1:] - bare[:-1]).min() / DECISION_TIME > -1.0  # m/s, against 4.5 in the air
    assert floating[-1] > 1.8


def test_water_slows_down_and_fins_slow_down_more():
    _, bare = dive(seconds=0.5, push=2.0)
    fins = [
        Fin(f"f{i}", Attachment(s, 0.5, side)) for i, (s, side) in enumerate([("s1", 0), ("s2", 0)])
    ]
    _, finned = dive(*fins, seconds=0.5, push=2.0)
    speeds = [env.speed.median().item() for env in (bare, finned)]
    assert 0 < speeds[1] < speeds[0] < 1.5


def test_no_force_out_of_the_water():
    course = make_course(0, ("flat",))
    env = World(ANCESTOR, 4, 0, terrain=Terrain([course]))
    env.step(torch.zeros(4, 1, device="cuda"))
    assert env.sim.data.xfrc_applied.numpy().max() == 0
