from dataclasses import replace

import numpy as np
import pytest
import torch

from creatures import ANCESTOR, BRANCHED
from evolving_creatures.brain import Brain, Wiring, blank, inherit, keep_mirror
from evolving_creatures.genome import Attachment
from evolving_creatures.genome import Brain as BrainOrgan
from evolving_creatures.mutation import Mutator, _attempt
from evolving_creatures.symmetry import Symmetry

PARENT = Wiring(
    senses=("a.angle", "b.angle", "energy"),
    states=("a.angle", "b.angle", "energy", "age"),
    outputs=("m1", "m2"),
    brains=("k1", "k2"),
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
    torch.testing.assert_close(child.act(x)[0], parent.model().act(x)[0])


def test_new_organs_change_nothing_at_first():
    parent = trained(PARENT)
    wiring = Wiring(
        senses=("new.angle", "b.angle", "a.angle", "energy", "new.length"),
        states=("new.angle", "b.angle", "a.angle", "energy", "new.length", "age"),
        outputs=("m2", "new", "m1"),
        brains=("k1", "fresh", "k2"),
    )
    child = inherit(parent, wiring)
    values = {n: torch.randn(50) for n in wiring.states}
    before = parent.model().act(look(PARENT.senses, values))[0]
    after = child.act(look(wiring.senses, values))[0]
    torch.testing.assert_close(after[:, [2, 0]], before)
    torch.testing.assert_close(after[:, 1], torch.full((50,), -2.0))
    torch.testing.assert_close(
        child.value(look(wiring.states, values)), parent.model().value(look(PARENT.states, values))
    )
    # New neurons already listen, so that learning can start using them.
    first = child.actor[0].weight[wiring.neurons.index("fresh:0")]
    assert first.abs().min() > 0


def test_lost_organs_take_their_connections_away():
    parent = trained(PARENT)
    child = inherit(parent, Wiring(("b.angle",), ("b.angle", "age"), ("m2",), ("k2",)))
    old, new = parent.model().actor, child.actor
    kept = [*range(16), *range(48, 80)]
    torch.testing.assert_close(new[0].weight, old[0].weight[kept][:, [1]])
    torch.testing.assert_close(new[4].weight, old[4].weight[[1]][:, kept])


def test_a_lopsided_child_keeps_its_parents_whole_brain():
    parent = trained(replace(PARENT, mirror=((1, 0, 2), (1, 1, -1), (1, 0))))
    body = Wiring(("new", "b.angle", "a.angle", "energy"), PARENT.states, ("m2", "new", "m1"),
                  ("k1", "k2"))  # fmt: skip
    wiring = keep_mirror(body, parent.wiring)
    assert wiring.mirror == ((0, 2, 1, 3), (1, 1, 1, -1), (2, 1, 0))
    values = {n: torch.randn(50) for n in wiring.senses}
    before = parent.model().act(look(PARENT.senses, values))[0]
    after = inherit(parent, wiring).act(look(wiring.senses, values))[0]
    torch.testing.assert_close(after[:, [2, 0]], before)

    alone = keep_mirror(Wiring(("b.angle",), ("b.angle",), ("m2",), ("k1",)), parent.wiring)
    assert alone.mirror == ((0,), (1,), (0,))  # its twins are gone
    assert keep_mirror(body, PARENT) == body


def test_memory_is_handed_down():
    parent = trained(replace(PARENT, memory="h", mirror=((1, 0, 2), (1, 1, 1), (1, 0))))
    wiring = Wiring(("new", "b.angle", "a.angle", "energy"), PARENT.states, ("m2", "m1"),
                    ("k1", "k2"), "h", ((0, 2, 1, 3), (1, 1, 1, 1), (1, 0)))  # fmt: skip
    values = [{n: torch.randn(50) for n in (*wiring.senses, "age")} for _ in range(4)]
    acts = []
    for model, senses in (
        (parent.model(), PARENT.senses),
        (inherit(parent, wiring), wiring.senses),
    ):
        step, kept = [], model.recall(50)
        for value in values:
            action, kept = model.act(look(senses, value), kept)
            step.append(action)
        acts.append(torch.stack(step))
        whole, last = model.act(torch.stack([look(senses, v) for v in values]), model.recall(50))
        torch.testing.assert_close(whole, acts[-1])  # all at once, as learning does
        torch.testing.assert_close(last, kept)
    torch.testing.assert_close(acts[1][..., [1, 0]], acts[0])


@pytest.mark.parametrize("memory", [None, "h"])
def test_new_statistics_do_not_change_actions(memory):
    model, x = trained(replace(PARENT, memory=memory)).model(), torch.randn(200, 3) + 1
    remembered = model.recall(200)
    before, _ = model.act(x, remembered)
    model.renormalize(x)
    torch.testing.assert_close(model.act(x, remembered)[0], before, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(model.obs_norm(x).mean(0), torch.zeros(3), atol=1e-4, rtol=0)


def test_a_blank_brain_is_born_with_a_reflex_that_moves():
    from evolving_creatures.env import World
    from evolving_creatures.training import evaluate, find_reflex

    torch.manual_seed(0)
    env = World(ANCESTOR, worlds=1024, seed=0)
    model = blank(env.wiring).cuda()
    assert find_reflex(env, model) < 2_000_000
    score = evaluate(ANCESTOR, Brain.of(model, env.wiring), decisions=500)
    assert score.distance > 0.2 and score.forward_share > 0.9


def test_a_symmetric_body_acts_as_its_mirror_image():
    from evolving_creatures.env import World

    genome = ANCESTOR
    for seed in range(40):  # until it has twin limbs moved by twin muscles
        genome = _attempt(
            Mutator(f"x{seed}", np.random.default_rng(seed)), Mutator.add_segment, ANCESTOR
        )
        if genome and Symmetry.of(genome) and len(genome.muscles) == 3:
            break
    wiring = World(genome, worlds=1, seed=0).wiring
    senses, muscles = (list(wiring.mirror[i]) for i in (0, 2))
    assert sorted(senses) == list(range(len(wiring.senses))) and senses != sorted(senses)
    assert [wiring.outputs.index(m) for m in ("m1",)] == [muscles[wiring.outputs.index("m1")]]
    model, x = trained(wiring).model(), torch.randn(50, len(senses))
    torch.testing.assert_close(model.act(x[:, senses])[0], model.act(x)[0][:, muscles])
    assert World(BRANCHED, worlds=1, seed=0).wiring.mirror is None


def test_wiring_names_follow_the_simulator():
    from evolving_creatures.env import World

    genome = replace(
        BRANCHED, organs=(*BRANCHED.organs, BrainOrgan("b2", Attachment("foot", 0.5, None)))
    )
    env = World(genome, worlds=1, seed=0)
    obs, state = env.observe()
    wiring = env.wiring
    assert (len(wiring.senses), len(wiring.states)) == (obs.shape[1], state.shape[1])
    assert wiring.outputs == ("m2", "m1") and wiring.brains == ("b", "b2")
    for joint in ("left", "right", "foot"):
        address = env.model.joint(joint).qposadr[0]
        assert obs[0, wiring.senses.index(f"{joint}.angle")] == env.sim.qpos[0, address]
