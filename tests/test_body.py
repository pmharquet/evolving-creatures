import mujoco
import numpy as np
import pytest

from creatures import BRANCHED, QUADRUPED, SIMPLE
from evolving_creatures.anatomy import GAP, bones, corners, middle, path, rest_frames
from evolving_creatures.body import build_model, check_body, start_height
from evolving_creatures.genome import Block, Genome, InvalidGenome, Joint, Muscle
from evolving_creatures.mutation import founder

FOUNDERS = [founder(f"f{i}", np.random.default_rng(i)) for i in range(6)]


def bent(**joint) -> Genome:
    """Two blocks, the second pointing left, with a muscle inside the bend."""
    joint = {"at": (1, 0, 0), "axis": (0, 0, 1), "direction": (1, 0.7, 0), "spring": 2.0, **joint}
    blocks = Block("a", (0.4, 0.1, 0.1)), Block("b", (0.3, 0.08, 0.08), "a", Joint(**joint))
    return Genome("bent", blocks, (Muscle("m", "b", 0.6, 0.6, 0, 150.0),))


def settle(model: mujoco.MjModel, height: float, control: float) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[2], data.ctrl[:] = height, control
    mujoco.mj_step(model, data, 400)
    return data


def at_rest(genome: Genome) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_model(genome)
    data = mujoco.MjData(model)
    half = np.radians(genome.heading) / 2
    data.qpos[:7] = 0, 0, 0, np.cos(half), 0, 0, np.sin(half)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize("genome", [SIMPLE, BRANCHED, QUADRUPED, *FOUNDERS], ids=lambda g: g.id)
def test_the_simulator_builds_what_the_genome_says(genome):
    model, data = at_rest(genome)
    assert model.body_mass.sum() == pytest.approx(genome.mass)
    frames = rest_frames(genome)
    for block in genome.blocks:
        origin, turn = frames[block.id]
        np.testing.assert_allclose(data.body(block.id).xpos, origin, atol=1e-5)
        np.testing.assert_allclose(data.body(block.id).xmat.reshape(3, 3), turn, atol=1e-5)
        np.testing.assert_allclose(2 * model.geom(block.id).size, block.size, rtol=1e-6)
    lowest = min(corners(genome)[:, 2])
    assert start_height(genome) + lowest == pytest.approx(0.05)


@pytest.mark.parametrize("genome", [SIMPLE, BRANCHED, QUADRUPED, *FOUNDERS], ids=lambda g: g.id)
def test_bones_and_muscles_stay_in_the_flesh(genome):
    blocks = {b.id: b for b in genome.blocks}

    def outside(block: str, point: np.ndarray) -> float:
        depth = np.abs(point - middle(blocks[block])) - np.array(blocks[block].size) / 2
        return depth.max()

    for block, start, end in bones(genome):
        assert max(outside(block, start), outside(block, end)) <= GAP + 1e-9
    for muscle in genome.muscles:
        route = path(genome, muscle)
        parent = blocks[muscle.block].parent
        assert [block for block, _ in route] == [parent, parent, muscle.block, muscle.block]
        assert all(outside(block, point) < 0 for block, point in route)


def test_joint_axis_is_written_in_the_parent_frame():
    _, data = at_rest(bent(axis=(1, 0, 0), roll=40.0))
    np.testing.assert_allclose(data.joint("b").xaxis, [1, 0, 0], atol=1e-5)


def test_muscle_closes_the_joint_and_the_spring_reopens_it():
    genome = bent()
    model = build_model(genome)
    pulled = settle(model, start_height(genome), control=1.0)
    assert np.degrees(pulled.qpos[7]) > 20
    pulled.ctrl[:] = 0
    mujoco.mj_step(model, pulled, 400)
    assert abs(np.degrees(pulled.qpos[7])) < 10


def test_opposed_muscles_turn_the_joint_both_ways():
    model = build_model(SIMPLE)
    model.opt.gravity[:] = 0
    turned = []
    for control in ([1, 0], [0, 1]):
        data = mujoco.MjData(model)
        data.qpos[2], data.ctrl[:] = 5, control
        mujoco.mj_step(model, data, 200)
        turned.append(np.degrees(data.qpos[7]))
    assert min(turned) < -20 and max(turned) > 20


def test_a_body_does_not_roll_for_free():
    model = build_model(Genome("log", (Block("a", (0.8, 0.1, 0.1)),)))
    data = mujoco.MjData(model)
    data.qpos[2], data.qvel[1], data.qvel[3] = 0.05, 1.0, -1.0 / 0.05
    mujoco.mj_step(model, data, 4000)
    assert abs(data.qpos[1]) < 1


def test_friction_is_the_same_in_every_direction():
    """A limp body pushed at 2 m/s slides v^2 / 2g, whichever way it lies."""
    genome, stops = Genome("slab", (Block("a", (0.4, 0.3, 0.05)),)), []
    for angle in np.radians([0, 20, 45]):
        model = build_model(genome)
        model.opt.iterations, model.opt.ls_iterations = 100, 50
        data = mujoco.MjData(model)
        data.qpos[2] = 0.026
        data.qpos[3:7] = np.cos(angle / 2), 0, 0, np.sin(angle / 2)
        mujoco.mj_step(model, data, 200)
        data.qvel[:2] = 2.0, 0.0
        start = data.subtree_com[1, 0]
        mujoco.mj_step(model, data, 200)
        stops.append(data.subtree_com[1, 0] - start)
    np.testing.assert_allclose(stops, 0.2, atol=0.02)


def test_bodies_that_pass_through_themselves_are_refused():
    check_body(bent())
    with pytest.raises(InvalidGenome, match="folds"):
        check_body(bent(min=-170, max=170))
    with pytest.raises(InvalidGenome, match="folds"):
        check_body(bent(direction=(-1, 0.1, 0), min=-5, max=5))
    one, turn = bent(), Joint((1, 0.2, 0), (1, 0.8, 0), (0, 0, 1))
    twin = Block("c", (0.3, 0.08, 0.08), "a", turn)
    with pytest.raises(InvalidGenome, match="overlap"):
        check_body(Genome("t", (*one.blocks, twin), one.muscles))
