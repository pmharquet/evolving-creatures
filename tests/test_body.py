import mujoco
import numpy as np
import pytest

from evolving_creatures.body import build_model, start_height
from evolving_creatures.genome import Attachment, Genome, Joint, Muscle, Reserve, Segment


def bent(**joint) -> Genome:
    """Two segments, the second pointing left, with a muscle inside the bend."""
    joint = {"axis": (0, 0, 1), "direction": (0, 1, 0), **joint}
    return Genome(
        "bent",
        (Segment("a", 0.4, 0.05), Segment("b", 0.3, 0.04, "a", Joint(**joint))),
        (
            Muscle("m", Attachment("a", 0.6, 90), Attachment("b", 0.4, 90), 100.0),
            Reserve("r", Attachment("a", 0.5, None)),
        ),
    )


def settle(model: mujoco.MjModel, control: float, seconds: float = 2.0) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[2], data.ctrl[:] = start_height(model), control
    mujoco.mj_step(model, data, round(seconds / model.opt.timestep))
    return data


def test_model_weighs_what_the_genome_says():
    genome = bent()
    assert build_model(genome).body_mass.sum() == pytest.approx(genome.mass)


@pytest.mark.parametrize("direction", [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0.6, 0, -0.8)])
def test_child_points_where_its_joint_says(direction):
    model = build_model(bent(direction=direction))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.body("b").xmat.reshape(3, 3)[:, 0], direction, atol=1e-6)
    np.testing.assert_allclose(data.body("b").xpos, [0.4, 0, 0], atol=1e-6)


def test_joint_axis_is_written_in_the_parent_frame():
    model = build_model(bent(axis=(1, 0, 0)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.joint("b").xaxis, [1, 0, 0], atol=1e-6)


def test_muscle_closes_the_joint_and_the_spring_reopens_it():
    model = build_model(bent())
    pulled = settle(model, control=1.0)
    assert np.degrees(pulled.qpos[7]) > 20
    pulled.ctrl[:] = 0
    mujoco.mj_step(model, pulled, 400)
    assert abs(np.degrees(pulled.qpos[7])) < 10


def test_a_straight_body_does_not_roll_for_free():
    model = build_model(Genome("log", (Segment("a", 0.8, 0.05),)))
    data = mujoco.MjData(model)
    data.qpos[2], data.qvel[1], data.qvel[3] = 0.05, 1.0, -1.0 / 0.05
    mujoco.mj_step(model, data, 4000)
    assert abs(data.qpos[1]) < 3


def test_friction_is_the_same_in_every_direction():
    """A limp body pushed at 2 m/s slides v^2 / 2g, whichever way it lies."""
    stops = []
    for angle in np.radians([0, 20, 45]):
        model = build_model(bent(min=-1, max=1, spring=40))
        model.opt.iterations, model.opt.ls_iterations = 100, 50
        data = mujoco.MjData(model)
        data.qpos[2] = start_height(model)
        data.qpos[3:7] = np.cos(angle / 2), 0, 0, np.sin(angle / 2)
        mujoco.mj_step(model, data, 200)
        data.qvel[:2] = 2.0, 0.0
        start = data.subtree_com[1, 0]
        mujoco.mj_step(model, data, 200)
        stops.append(data.subtree_com[1, 0] - start)
    np.testing.assert_allclose(stops, 0.2, atol=0.02)
