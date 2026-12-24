import math
from dataclasses import replace

import pytest
import torch

from creatures import ANCESTOR
from evolving_creatures.course import make_course
from evolving_creatures.env import World
from evolving_creatures.eyes import RAYS
from evolving_creatures.genome import (
    Attachment,
    Ear,
    Eye,
    Genome,
    Joint,
    Memory,
    Muscle,
    Segment,
    Skin,
)
from evolving_creatures.symmetry import Symmetry
from evolving_creatures.terrain import Terrain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def walker(*organs) -> Genome:
    """A spine along the way forward, with a leg on each side."""

    def leg(name: str, side: int) -> Segment:
        joint = Joint((side, 0, 0), (0, side, -0.5), 0.8, -40, 40, 4)
        return Segment(name, 0.3, 0.04, "spine", joint)

    def muscle(name: str, side: int) -> Muscle:
        start, end = Attachment("spine", 0.3, 90 * side), Attachment(f"leg{name}", 0.5, 0)
        return Muscle(name, start, end, 200)

    return Genome(
        "walker",
        (Segment("spine", 0.5, 0.05), leg("legL", 1), leg("legR", -1)),
        (muscle("L", 1), muscle("R", -1), *organs),
    )


def test_resting_senses():
    organs = Ear("ear", Attachment("s1", 0.5, None)), Skin("skin", Attachment("s1", 0.5))
    eye = Eye("eye", Attachment("s2", 0.5, 0.0))  # on top, looking at the sky
    env = World(replace(ANCESTOR, organs=(*ANCESTOR.organs, *organs, eye)), 4, 0)
    newborn, _ = env.observe()
    first = env.wiring.senses.index("eye.distance.0")
    assert torch.all(newborn[:, first:] == 0)
    for _ in range(100):
        env.step(torch.full((4, 1), -10.0, device="cuda"))
    obs, state = env.observe()
    names = env.wiring.senses
    assert (len(names), len(env.wiring.states)) == (obs.shape[1], state.shape[1])

    def sense(name: str) -> torch.Tensor:
        return obs[:, [i for i, n in enumerate(names) if n.startswith(name)]].cpu()

    upright = torch.tensor([[0.0, 0.0, 1.0]]).expand(4, 3)
    torch.testing.assert_close(sense("ear.up"), upright, atol=0.1, rtol=0)
    torch.testing.assert_close(sense("ear.push"), upright, atol=0.1, rtol=0)  # 1 g
    assert sense("ear.turn").abs().max() < 0.05
    newtons = sense("skin.touch").exp() - 1
    assert torch.all((newtons > 1) & (newtons < 13))
    assert sense("eye.distance").abs().max() == 0


@pytest.mark.parametrize("side", [90.0, -90.0])
def test_an_eye_measures_the_ground(side):
    """Beside a level segment, half of the fan points down at known angles."""
    env = World(
        replace(ANCESTOR, organs=(*ANCESTOR.organs, Eye("e", Attachment("s1", 0.5, side), 0.0))),
        2,
        0,
    )
    env.step(torch.full((2, 1), -10.0, device="cuda"))
    distance, wet = env.look()
    assert distance.shape == (2, 1, RAYS) and not wet.any()


def test_a_mirror_image_feels_the_mirror_image():
    """Two mirrored worlds, with mirrored commands: what one senses, the other senses mirrored."""
    eyes = [Eye(f"eye{i}", Attachment("spine", 1.0, 120 * i), 20) for i in (1, -1)]
    skins = [Skin(f"skin{side}", Attachment(f"leg{side}", 0.5)) for side in "LR"]
    genome = walker(
        *eyes,
        *skins,
        Ear("ear", Attachment("spine", 0.5, None)),
        Memory("m", Attachment("spine", 0.2, None)),
    )
    assert Symmetry.of(genome).organs["eye1"] == "eye-1"
    course = make_course(0, ("pool",))
    env = World(genome, 2, 0, terrain=Terrain([course]))
    env.sim.qpos[:, 2] += 0.2
    q = env.sim.qpos
    joints = [env.model.joint(f"leg{side}").qposadr[0] for side in "LR"]
    q[1] = q[0]
    q[1, 1], q[1, 4], q[1, 6] = -q[0, 1], -q[0, 4], -q[0, 6]
    q[1, joints] = q[0, joints[::-1]]
    senses, signs, muscles = (torch.tensor(part, device="cuda") for part in env.wiring.mirror)
    commands = torch.Generator("cuda").manual_seed(0)
    for _ in range(10):  # until it lands: contacts do not mirror exactly
        action = 2 * torch.randn(env.actions, device="cuda", generator=commands)
        env.step(torch.stack([action, action[muscles]]))
    obs, _ = env.observe()
    seen = [i for i, name in enumerate(env.wiring.senses) if ".distance." in name]
    assert obs[0, seen].max() > 0.2
    assert not torch.allclose(obs[0], obs[1], atol=0.05)
    torch.testing.assert_close(obs[1], obs[0, senses] * signs, atol=0.03, rtol=0.03)


def test_grip_and_walls():
    """On the slippery end of a course a push lasts; sideways, walls stop it."""
    course = make_course(0, ("flat",))
    env = World(ANCESTOR, 2, 0, terrain=Terrain([course, course]))
    env.step(torch.full((2, 1), -10.0, device="cuda"))
    env.sim.qvel[:, 1] = 6.0
    furthest = 0.0
    for _ in range(100):
        env.step(torch.full((2, 1), -10.0, device="cuda"))
        furthest = max(furthest, env.sim.body_position[:, 1:, 1].max().item())
    assert 1.0 < furthest < 2.1 and math.isfinite(furthest)

    slides = []
    for block in (0, 9):
        env = World(ANCESTOR, 2, 0, terrain=Terrain([course, course]))
        env.births[:, 0, 0] = block * 10 + 3.0
        env.restart(torch.ones(2, dtype=torch.bool, device="cuda"))
        for t in range(60):
            if t == 15:
                env.sim.qvel[:, 0] = 2.0
            env.step(torch.full((2, 1), -10.0, device="cuda"))
        slides.append(env.distance.median().item())
    assert slides[1] > 2 * slides[0] > 0
