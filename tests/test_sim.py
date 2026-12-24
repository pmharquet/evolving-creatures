import mujoco
import numpy as np
import pytest
import torch

from evolving_creatures.sim import SUBSTEPS, BatchSim, rotate

XML = """<mujoco>
  <option timestep="0.005" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size="0 0 1"/>
    <body pos="0 0 1"><freejoint/>
      <geom type="capsule" size="0.05" fromto="0 0 0 0.4 0 0" mass="0.5"/>
      <site name="eye" pos="0.4 0 0"/>
    </body>
  </worldbody>
</mujoco>"""


def test_rotate_matches_mujoco():
    rng = np.random.default_rng(0)
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    vector, expected = rng.normal(size=3), np.zeros(3)
    mujoco.mju_rotVecQuat(expected, vector, quaternion)
    got = rotate(torch.tensor(quaternion), torch.tensor(vector)).numpy()
    np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_batch_follows_mujoco_and_resets_only_the_masked_world():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    sim = BatchSim(model, worlds=2, contacts=8, constraints=32)
    spin = [0.3, -0.2, 0.1, 1.0, 2.0, 3.0]
    data.qvel[:] = spin
    sim.qvel[:] = torch.tensor(spin, device="cuda")
    for _ in range(10):
        sim.step()
        mujoco.mj_step(model, data, SUBSTEPS)
    mujoco.mj_kinematics(model, data)

    np.testing.assert_allclose(sim.qpos[0].cpu(), data.qpos, atol=1e-3)
    forward = torch.tensor([1.0, 0.0, 0.0], device="cuda")
    # Site poses date from the start of the last physics step, hence the loose bound.
    seen = rotate(sim.site_quaternion[0, 0], forward).cpu()
    np.testing.assert_allclose(seen, data.site_xmat[0].reshape(3, 3)[:, 0], atol=0.03)

    before = sim.qpos.clone()
    start = torch.zeros_like(before)
    sim.reset(torch.tensor([True, False], device="cuda"), start)
    assert torch.equal(sim.qpos[0], start[0])
    assert torch.equal(sim.qpos[1], before[1])
    assert not sim.qvel[0].any() and sim.qvel[1].any()
