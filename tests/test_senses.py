import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest
import torch

from creatures import BRANCHED, SIMPLE
from evolving_creatures.course import make_course
from evolving_creatures.env import World
from evolving_creatures.eyes import FAN, RAYS
from evolving_creatures.genome import Balance, Eye, Touch
from evolving_creatures.replay import _outer_senses
from evolving_creatures.terrain import Terrain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def limp(env: World, decisions: int) -> World:
    for _ in range(decisions):
        env.step(torch.full((env.worlds, env.actions), -10.0, device="cuda"))
    return env


def feel(env: World, name: str) -> torch.Tensor:
    found = [i for i, n in enumerate(env.wiring.senses) if n.startswith(name)]
    return env.sense()[:, found].cpu()


def test_resting_senses():
    # Hung from the end of a body that lies flat, and turned any way in its own frame.
    senses = Balance("up", "b"), Touch("ta", "a"), Touch("tb", "b"), Eye("sky", "a", (0, 0, 1))
    env = World(replace(SIMPLE, senses=senses), 4, 0)
    first = env.wiring.senses.index("sky.distance.0")
    assert torch.all(env.sense()[:, first:] == 0)  # newborns feel nothing yet
    limp(env, 100)

    turn = env.sim.site_quaternion[:, env.model.site("up").id]
    assert (turn[:, 0].abs() < 0.9999).any()  # it does not lie exactly as it was built
    torch.testing.assert_close(feel(env, "up.up").norm(dim=1), torch.ones(4))
    torch.testing.assert_close(feel(env, "up.push"), feel(env, "up.up"), atol=0.05, rtol=0)  # 1 g
    assert feel(env, "up.turn").abs().max() < 0.05
    assert (feel(env, "up.up") * feel(env, "up.ahead")).sum(1).abs().max() < 1e-5
    newtons = feel(env, "ta.newtons").exp() + feel(env, "tb.newtons").exp() - 2
    torch.testing.assert_close(newtons, torch.full((4, 1), SIMPLE.mass * 9.81), atol=0, rtol=0.1)
    assert feel(env, "sky.distance").abs().max() == 0


def test_an_eye_measures_the_ground():
    """In the side of a level block, half of the fan points down at known angles."""
    env = World(replace(SIMPLE, senses=(Eye("e", "a", (0, 1, 0), 90.0),)), 2, 0)
    limp(env, 1)
    env.sim.body_quaternion[:, env.model.body("a").id] = torch.tensor([1.0, 0, 0, 0]).cuda()
    distance, wet = env.look()
    assert distance.shape == (2, 1, RAYS) and not wet.any()
    height = env.sim.body_position[0, env.model.body("a").id, 2].item()
    slopes = np.sin(np.radians(np.linspace(-FAN / 2, FAN / 2, RAYS)))
    expected = np.clip(height / np.maximum(np.abs(slopes), 1e-6), 0, 5.0)
    seen = distance[0, 0].cpu().numpy()
    half = seen < 5.0
    assert half.sum() == RAYS // 2
    np.testing.assert_allclose(seen[half], expected[half], rtol=1e-3)


def test_a_replay_senses_what_the_simulator_senses():
    """Trained brains must feel the same in plain MuJoCo, where their gait is checked."""
    env = limp(World(BRANCHED, 1, 0), 60)
    model, data = env.model, mujoco.MjData(env.model)
    data.qpos[:], data.qvel[:] = env.sim.qpos[0].cpu(), env.sim.qvel[0].cpu()
    data.act[:] = env.sim.act[0].cpu()
    mujoco.mj_forward(model, data)
    names = [n for n in env.wiring.senses if n in env.sense_names]
    mine = env.sense()[0, -len(names) :].cpu().numpy()
    theirs = _outer_senses(BRANCHED, model, data)
    assert len(mine) == len(theirs) == len(names)
    for name, a, b in zip(names, mine, theirs, strict=True):
        if not name.endswith(("newtons", "push.x", "push.y", "push.z")):  # contacts differ a bit
            assert a == pytest.approx(b, abs=0.02), name


def test_grip_and_walls():
    """On the slippery end of a course a push lasts; sideways, walls stop it."""
    course = make_course(0, ("flat",))
    env = limp(World(SIMPLE, 2, 0, terrain=Terrain([course, course])), 1)
    env.sim.qvel[:, 1] = 6.0
    furthest = 0.0
    for _ in range(100):
        limp(env, 1)
        furthest = max(furthest, env.sim.body_position[:, 1:, 1].max().item())
    assert 1.0 < furthest < 2.1 and math.isfinite(furthest)

    slides = []
    for block in (0, 9):
        env = World(SIMPLE, 2, 0, terrain=Terrain([course, course]))
        env.births[:, 0, 0] = block * 10 + 3.0
        env.restart(torch.ones(2, dtype=torch.bool, device="cuda"))
        limp(env, 30)
        env.sim.qvel[:, 0] += 2.0
        slides.append(limp(env, 45).distance.median().item())
    assert slides[1] > 1.5 * slides[0] > 0
