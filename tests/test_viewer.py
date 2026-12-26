"""The phase 2 criterion: what the viewer draws is what was simulated."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from creatures import BRANCHED, SIMPLE
from evolving_creatures.course import make_course
from evolving_creatures.meadow import make_meadow
from evolving_creatures.recording import Recorder, make_replay

ROOT = Path(__file__).parent.parent
VIEWERS = [p for p in (ROOT / "viewer" / "target").glob("*/viewer*") if p.suffix in ("", ".exe")]
DECISIONS = 300


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.skipif(not VIEWERS, reason="build the viewer first: cargo build in viewer/")
@pytest.mark.parametrize(
    ("genome", "make"),
    [(SIMPLE, None), (BRANCHED, make_course), (BRANCHED, make_meadow)],
    ids=["plane", "course", "meadow"],
)
def test_the_viewer_draws_what_was_simulated(genome, make, tmp_path):
    from evolving_creatures.env import World
    from evolving_creatures.terrain import Terrain

    course = make(1) if make else None
    env = World(genome, worlds=2, seed=1, terrain=Terrain([course]) if course else None)
    shift = env.origin[1].cpu().numpy()  # replays are in the frame of the course
    recorder, simulated = Recorder(env, DECISIONS), []
    bodies = [env.model.body(b.id).id for b in genome.blocks]
    stops = [env.model.site(f"{m.id}:{i}").id for m in genome.muscles for i in range(4)]
    for t in range(DECISIONS):
        env.step(4.0 * torch.randn(2, env.actions, device="cuda"))
        recorder.capture(t)
        # Read straight from MuJoCo Warp, muscle paths included, not from the recording.
        d = env.sim.data
        places = d.xpos.numpy()[1, bodies] + shift
        poses = np.concatenate([places, d.xquat.numpy()[1, bodies]], axis=1)
        sites = (d.site_xpos.numpy()[1, stops] + shift).reshape(-1, 4, 3)
        # Muscles are drawn as curves, which keep both ends and the middle of the crossing.
        sites = np.stack([sites[:, 0], sites[:, 1:3].mean(1), sites[:, 3]], axis=1)
        center = d.subtree_com.numpy()[1, 1] + shift
        simulated.append(np.concatenate([poses, sites, center], axis=None))
    simulated = np.array(simulated)
    assert np.ptp(simulated, axis=0).max() > 0.05, "nothing moved, so nothing was checked"

    frames = recorder.frames[:, 1].cpu().numpy()
    replay, drawn = tmp_path / "run.replay", tmp_path / "poses.bin"
    make_replay(genome, frames, seed=1, score={"distance": 0.0, "runs": 1}, course=course).save(
        replay
    )
    viewer = max(VIEWERS, key=lambda p: p.stat().st_mtime)
    subprocess.run([viewer, replay, "--poses", drawn], check=True, timeout=60)
    drawn = np.fromfile(drawn, "<f4").reshape(simulated.shape)

    for i in range(len(genome.blocks)):  # q and -q are the same rotation
        q = slice(7 * i + 3, 7 * i + 7)
        drawn[:, q] *= np.sign((drawn[:, q] * simulated[:, q]).sum(1, keepdims=True))
    np.testing.assert_allclose(drawn, simulated, atol=2e-6)
