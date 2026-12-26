import numpy as np
import pytest
import torch

from creatures import BRANCHED
from evolving_creatures.recording import Recorder, Replay, frame_size, make_replay


def test_a_saved_replay_comes_back_bit_for_bit(tmp_path):
    frames = np.random.default_rng(0).normal(size=(7, frame_size(BRANCHED))).astype(np.float32)
    saved = make_replay(BRANCHED, frames, seed=3, score={"distance": 1.5})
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
    from evolving_creatures.env import World

    env = World(BRANCHED, worlds=3, seed=0)
    recorder = Recorder(env, decisions=2)
    for t in range(2):
        env.step(torch.full((3, 3), 3.0, device="cuda"))
        recorder.capture(t)
    frame, d = recorder.frames[1, 2].cpu(), env.sim.data
    for i, block in enumerate(BRANCHED.blocks):  # whatever order the simulator keeps them in
        body, pose = env.model.body(block.id).id, frame[7 * i : 7 * i + 7]
        np.testing.assert_array_equal(pose[:3], d.xpos.numpy()[2, body])
        np.testing.assert_array_equal(pose[3:], d.xquat.numpy()[2, body])
    for i, muscle in enumerate(BRANCHED.muscles):
        assert frame[28 + i] == env.sim.act[2, env.model.actuator(muscle.id).id]
    assert frame[31] == env.energy[2]
    np.testing.assert_array_equal(frame[32:35], d.subtree_com.numpy()[2, 1])
    distance, wet = env.look()
    np.testing.assert_array_equal(frame[35:43], distance[2, 0].cpu())
    np.testing.assert_array_equal(frame[43:], wet[2, 0].cpu())
