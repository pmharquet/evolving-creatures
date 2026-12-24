"""The phase 2 criterion: what the viewer draws is what was simulated."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from evolving_creatures.genome import (
    Attachment,
    Brain,
    Genome,
    Joint,
    Muscle,
    Reserve,
    Segment,
)
from evolving_creatures.recording import Recorder, make_replay

ROOT = Path(__file__).parent.parent
VIEWERS = [p for p in (ROOT / "viewer" / "target").glob("*/viewer*") if p.suffix in ("", ".exe")]
DECISIONS = 300


def branched() -> Genome:
    """Different lengths, joints in several directions, muscles out of segment order."""
    return Genome(
        "branched",
        (
            Segment("trunk", 0.5, 0.05),
            Segment("left", 0.3, 0.03, "trunk", Joint((1, 0, 0), (0, 1, -0.5), at=0.2)),
            Segment("right", 0.25, 0.04, "trunk", Joint((1, 0, 0), (0, -1, -0.5), at=0.8)),
            Segment("foot", 0.2, 0.03, "left", Joint((0, 1, 0), (0.3, 0, -1))),
        ),
        (
            Muscle("m2", Attachment("left", 0.5, 180), Attachment("foot", 0.5, 90), 60.0),
            Reserve("r", Attachment("trunk", 0.5)),
            Muscle("m1", Attachment("trunk", 0.8, 0), Attachment("right", 0.6, 0), 120.0),
            Brain("b", Attachment("trunk", 0.1)),
        ),
        heading=30.0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.skipif(not VIEWERS, reason="build the viewer first: cargo build in viewer/")
@pytest.mark.parametrize("body", ["ancestor", "branched"])
def test_the_viewer_draws_what_was_simulated(body, tmp_path):
    from evolving_creatures.env import FlatGround

    genome = branched() if body == "branched" else Genome.load(ROOT / "creatures/ancestor.json")
    env = FlatGround(genome, worlds=2, seed=1)
    recorder, simulated = Recorder(env, DECISIONS), []
    bodies = [env.model.body(s.id).id for s in genome.segments]
    ends = [env.model.site(f"{m.id}:{e}").id for m in genome.muscles for e in ("start", "end")]
    for t in range(DECISIONS):
        env.step(4.0 * torch.randn(2, env.actions, device="cuda"))
        recorder.capture(t)
        # Read straight from MuJoCo Warp, muscle ends included, not from the recording.
        d = env.sim.data
        poses = np.concatenate([d.xpos.numpy()[1, bodies], d.xquat.numpy()[1, bodies]], axis=1)
        sites = d.site_xpos.numpy()[1, ends]
        simulated.append(np.concatenate([poses, sites, d.subtree_com.numpy()[1, 1]], axis=None))
    simulated = np.array(simulated)
    assert np.ptp(simulated, axis=0).max() > 0.05, "nothing moved, so nothing was checked"

    frames = recorder.frames[:, 1].cpu().numpy()
    replay, drawn = tmp_path / "run.replay", tmp_path / "poses.bin"
    make_replay(genome, frames, seed=1, score={"distance": 0.0, "runs": 1}).save(replay)
    viewer = max(VIEWERS, key=lambda p: p.stat().st_mtime)
    subprocess.run([viewer, replay, "--poses", drawn], check=True, timeout=60)
    drawn = np.fromfile(drawn, "<f4").reshape(simulated.shape)

    for i in range(len(genome.segments)):  # q and -q are the same rotation
        q = slice(7 * i + 3, 7 * i + 7)
        drawn[:, q] *= np.sign((drawn[:, q] * simulated[:, q]).sum(1, keepdims=True))
    np.testing.assert_allclose(drawn, simulated, atol=2e-6)
