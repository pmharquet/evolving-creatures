import numpy as np
import pytest
import torch

from creatures import BRANCHED, QUADRUPED
from evolving_creatures.brain import Brain, Wiring, blank, inherit
from evolving_creatures.mutation import mutate

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

PARENT = Wiring(
    senses=("a.angle", "b.angle", "energy"),
    states=("a.angle", "b.angle", "energy", "age"),
    outputs=("m1", "m2"),
)


def trained(wiring: Wiring) -> Brain:
    """A brain whose every number is distinctive."""
    model = blank(wiring)
    with torch.no_grad():
        for tensor in model.state_dict().values():
            tensor.normal_()
        for norm in (model.obs_norm, model.state_norm):
            norm.var.abs_().add_(0.5)
            norm.count.fill_(2e6)
        model.log_std.fill_(-0.5)
    return Brain.of(model, wiring)


def look(wiring: Wiring, names: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([names[s] for s in wiring], dim=1)


def test_an_unchanged_body_gets_the_same_brain(tmp_path):
    parent = trained(PARENT)
    parent.save(tmp_path / "brain.pt")
    child = inherit(Brain.load(tmp_path / "brain.pt"), PARENT)
    x = torch.randn(50, 3)
    torch.testing.assert_close(child.act(x), parent.model().act(x))


def test_new_parts_change_nothing_at_first():
    parent = trained(PARENT)
    wiring = Wiring(
        senses=("new.angle", "b.angle", "a.angle", "energy", "new.length"),
        states=("new.angle", "b.angle", "a.angle", "energy", "new.length", "age"),
        outputs=("m2", "new", "m1"),
    )
    child = inherit(parent, wiring)
    values = {n: torch.randn(50) for n in wiring.states}
    before = parent.model().act(look(PARENT.senses, values))
    after = child.act(look(wiring.senses, values))
    torch.testing.assert_close(after[:, [2, 0]], before)
    torch.testing.assert_close(after[:, 1], torch.full((50,), -2.0))
    torch.testing.assert_close(
        child.value(look(wiring.states, values)), parent.model().value(look(PARENT.states, values))
    )


def test_a_copied_muscle_follows_the_commands_of_its_twin():
    parent = trained(PARENT)
    wiring = Wiring(
        ("copy.angle", *PARENT.senses), ("copy.angle", *PARENT.states), ("m1", "c", "d")
    )
    # The second is the copy of a copy born with it.
    child = inherit(parent, wiring, twins={"c": "m2", "d": "c", "m1": "gone"})
    x = torch.randn(50, 4)
    before = parent.model().act(x[:, 1:])
    torch.testing.assert_close(child.act(x), before[:, [0, 1, 1]])
    assert child.log_std[1] == parent.model().log_std[1]


def test_lost_parts_take_their_connections_away():
    parent = trained(PARENT)
    child = inherit(parent, Wiring(("b.angle",), ("b.angle", "age"), ("m2",)))
    old, new = parent.model().actor, child.actor
    torch.testing.assert_close(new[0].weight, old[0].weight[:, [1]])
    torch.testing.assert_close(new[4].weight, old[4].weight[[1]])


def test_birth_does_not_change_how_a_child_reads_the_senses_it_inherits():
    parent, new = trained(PARENT), "new.length"
    wiring = Wiring((*PARENT.senses, new), (*PARENT.states, new), PARENT.outputs)
    child, x = inherit(parent, wiring), torch.randn(50, 4)
    before = child.act(x)
    child.obs_norm.update(3 + 0.1 * torch.randn(10_000, 4))
    torch.testing.assert_close(child.act(x), before)
    assert child.obs_norm.mean[3] == pytest.approx(3, abs=0.01)  # a new sense learns its own
    assert child.obs_norm.var[3] == pytest.approx(0.01, rel=0.1)


def test_a_creature_learns_again_what_senses_say_in_another_scenery():
    child = inherit(trained(PARENT), PARENT, moved=True)
    child.obs_norm.update(3 + 0.1 * torch.randn(3_000_000, 3))
    torch.testing.assert_close(child.obs_norm.mean, torch.full((3,), 3.0), atol=0.3, rtol=0)


def test_new_statistics_do_not_change_actions():
    model, x = trained(PARENT).model(), torch.randn(200, 3) + 1
    before = model.act(x)
    model.renormalize(x)
    torch.testing.assert_close(model.act(x), before, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(model.obs_norm(x).mean(0), torch.zeros(3), atol=1e-4, rtol=0)


@gpu
def test_a_blank_brain_is_born_with_a_reflex_that_moves():
    from evolving_creatures.env import World
    from evolving_creatures.training import evaluate, find_reflex

    torch.manual_seed(0)
    env = World(QUADRUPED, worlds=2048, seed=0)
    model = blank(env.wiring).cuda()
    assert find_reflex(env, model) < 3_000_000
    score = evaluate(QUADRUPED, Brain.of(model, env.wiring), decisions=500)
    # Ten draws gave 0.11 to 0.45 m; the same seed alone gives 0.23 to 0.33 m, as GPU sums vary.
    assert score.value > 0.15 and score.forward_share > 0.6


@gpu
def test_wiring_names_follow_the_simulator():
    from evolving_creatures.env import World

    env = World(BRANCHED, worlds=1, seed=0)
    obs, state = env.observe()
    wiring = env.wiring
    assert (len(wiring.senses), len(wiring.states)) == (obs.shape[1], state.shape[1])
    assert len(set(wiring.states)) == len(wiring.states)
    assert wiring.outputs == ("m2", "m1", "m3")
    for joint in ("left", "right", "foot"):
        address = env.model.joint(joint).qposadr[0]
        assert obs[0, wiring.senses.index(f"{joint}.angle")] == env.sim.qpos[0, address]


@gpu
def test_a_child_with_one_more_sense_moves_as_its_parent_did():
    """The whole chain at once: mutation, wiring, inheritance and simulation."""
    from evolving_creatures.env import World

    rng = np.random.default_rng(0)
    child = next(c for c, kinds in iter(lambda: mutate(BRANCHED, "c", rng, 1), None)
                 if kinds == ["add_sense"])  # fmt: skip
    brain, orders = trained(World(BRANCHED, 1, 0).wiring), []
    for genome in (BRANCHED, child):
        env = World(genome, worlds=4, seed=0)
        model = (brain.model() if genome is BRANCHED else inherit(brain, env.wiring)).cuda()
        for _ in range(5):
            action = model.act(env.sense())
            env.step(action)
        orders.append(action)
    torch.testing.assert_close(orders[0], orders[1], atol=0.05, rtol=0.02)
