import numpy as np
import pytest
import torch

from creatures import SIMPLE
from evolving_creatures.course import make_course
from evolving_creatures.env import World
from evolving_creatures.genome import Block, Genome, Joint, Muscle
from evolving_creatures.sim import DECISION_TIME
from evolving_creatures.terrain import Terrain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def dive(genome: Genome, seconds: float = 4.0, push: float = 0.0) -> tuple[torch.Tensor, World]:
    """Height above the floor of a limp creature let go in the middle of 2 m of water."""
    course = make_course(0, ("flat",))
    course.water[:] = 2.0
    env = World(genome, 8, 0, terrain=Terrain([course]))
    env.sim.qpos[:, 2] += 1.0
    env.sim.qvel[:, 0] = push
    heights = []
    for _ in range(round(seconds / DECISION_TIME)):
        env.step(torch.full((8, env.actions), -10.0, device="cuda"))
        heights.append(env.sim.center_of_mass[:, 2].median())
    assert env.unstable == 0 and env.saturated == 0
    return torch.stack(heights), env


def paddle(size: tuple[float, float, float], turned: float = 0.0) -> Genome:
    """A block that hangs from a small one."""
    joint = Joint((0, 0, -1), (0, 0, -1), (0, 1, 0), turned, -20, 20, 50.0)
    blocks = Block("a", (0.1, 0.05, 0.05)), Block("b", size, "a", joint)
    return Genome("paddle", blocks, (Muscle("m", "b", 0.5, 0.5, 0, 100.0),))


def test_bodies_sink_slowly():
    heights, _ = dive(SIMPLE)
    fall = heights[1:] - heights[:-1]
    assert heights[-1] < heights[0] - 0.05
    assert fall.min() / DECISION_TIME > -1.0  # m/s, against 4.5 in the air


def test_a_flat_block_is_a_fin():
    """The same block stops short when it shows its wide face, and slips through edge first."""
    flat = (0.3, 0.3, 0.03)
    speeds = [dive(paddle(flat, turned), 0.4, 2.0)[1].speed.median() for turned in (0.0, 90.0)]
    face, edge = (speed.item() for speed in speeds)
    assert 0 <= face < 0.5 * edge
    assert edge < 2.0


def test_no_force_out_of_the_water():
    env = World(SIMPLE, 4, 0, terrain=Terrain([make_course(0, ("flat",))]))
    env.step(torch.zeros(4, 2, device="cuda"))
    assert np.abs(env.sim.data.xfrc_applied.numpy()).max() == 0
