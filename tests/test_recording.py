from pathlib import Path

import numpy as np
import pytest
import torch

from evolving_creatures.genome import Genome
from evolving_creatures.recording import Recorder, Replay, frame_size, make_replay

ANCESTOR = Genome.load(Path(__file__).parent.parent / "creatures" / "ancestor.json")


def test_a_saved_replay_comes_back_bit_for_bit(tmp_path):
    frames = np.random.default_rng(0).normal(size=(7, frame_size(ANCESTOR))).astype(np.float32)
    saved = make_replay(ANCESTOR, frames, seed=3, score={"distance": 1.5})
    saved.save(tmp_path / "a.replay")
    loaded = Replay.load(tmp_path / "a.replay")
    assert loaded.header == saved.header
    assert loaded.frames.tobytes() == frames.tobytes()


def test_other_files_are_refused(tmp_path):
    (tmp_path / "a.replay").write_bytes(b"something else")
    with pytest.raises(ValueError, match="not a replay"):
        Replay.load(tmp_path / "a.replay")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_frames_hold_what_the_simulator_reports():
    from evolving_creatures.env import FlatGround

    env = FlatGround(ANCESTOR, worlds=3, seed=0)
    recorder = Recorder(env, decisions=2)
    for t in range(2):
        env.step(torch.full((3, 1), 3.0, device="cuda"))
        recorder.capture(t)
    frame = recorder.frames[1, 2]
    d = env.sim.data
    np.testing.assert_array_equal(frame[7:10].cpu(), d.xpos.numpy()[2, 2])
    np.testing.assert_array_equal(frame[10:14].cpu(), d.xquat.numpy()[2, 2])
    assert frame[14] == env.sim.act[2, 0]
    assert frame[15] == env.energy[2]
    np.testing.assert_array_equal(frame[16:19].cpu(), d.subtree_com.numpy()[2, 1])
