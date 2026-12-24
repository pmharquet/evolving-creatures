from pathlib import Path

import pytest
import torch

from evolving_creatures.genome import Genome
from evolving_creatures.training import WINDOW, Score

ANCESTOR = Path(__file__).parent.parent / "creatures" / "ancestor.json"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def test_score_ignores_the_time_after_death():
    steps = torch.arange(1, 4 * WINDOW + 1) / WINDOW
    walker = steps  # one meter per window, to the end
    dead = steps.clamp(max=2)  # stops for good after two windows
    backward = -steps
    lengths = torch.tensor([4 * WINDOW, 2 * WINDOW, 4 * WINDOW])
    score = Score(torch.stack([walker, dead, backward], dim=1), lengths, torch.zeros(3))
    assert score.distance == 2
    assert score.forward_share == pytest.approx(2 / 3)
    assert score.steady_share == pytest.approx(6 / 10)


@gpu
def test_a_resting_creature_only_spends_its_fixed_power():
    from evolving_creatures.env import FlatGround

    genome = Genome.load(ANCESTOR)
    env = FlatGround(genome, worlds=4, seed=0)
    relaxed = torch.full((4, 1), -50.0, device="cuda")
    for _ in range(100):
        env.step(relaxed)
    before = env.energy.clone()
    for _ in range(50):
        env.step(relaxed)
    spent = (before - env.energy).cpu()
    torch.testing.assert_close(spent, torch.full((4,), genome.power), atol=0.02, rtol=0)


@gpu
def test_life_ends_at_zero_joules_and_restart_touches_only_that_world():
    from evolving_creatures.env import FlatGround

    env = FlatGround(Genome.load(ANCESTOR), worlds=2, seed=0)
    hard = torch.full((2, 1), 50.0, device="cuda")
    for _ in range(30):
        env.step(hard)
    env.energy[0] = 0.001
    _, done = env.step(hard)
    assert done.tolist() == [True, False]
    kept = env.energy[1].item()
    env.restart(done)
    assert env.energy[0] == env.capacity and env.energy[1] == kept
    env.step(hard)
    assert env.distance[0] == 0 and env.distance[1] != 0
