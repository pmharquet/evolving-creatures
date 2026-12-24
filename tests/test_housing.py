from dataclasses import replace

import mujoco
import numpy as np
import pytest

from creatures import ANCESTOR
from evolving_creatures.body import build_model, check_body
from evolving_creatures.genome import Attachment, Brain, Eye, InvalidGenome, Reserve
from evolving_creatures.housing import check_room, settle, tenants
from evolving_creatures.mutation import RADII, Mutator, mutate


def housing(*organs):
    return replace(ANCESTOR, organs=(*ANCESTOR.organs, *organs))


def inside(at: float, segment: str = "s1") -> Attachment:
    return Attachment(segment, at, None)


def test_organs_need_room_inside_their_segment():
    fits = housing(Reserve("r", inside(0.4)), Brain("b", inside(0.87)))
    check_body(fits)
    for crowded in (
        housing(Reserve("r", inside(0.2))),  # sticks out of the start
        housing(Brain("b", inside(0.95))),  # and of the end
        housing(Reserve("r", inside(0.4)), Brain("b", inside(0.8))),  # one in the other
    ):
        with pytest.raises(InvalidGenome, match="has no room in s1"):
            check_body(crowded)


def test_organs_are_pushed_apart_no_more_than_needed():
    untouched = housing(Brain("a", inside(0.2)), Brain("b", inside(0.7)))
    assert settle(untouched, untouched, RADII[1]) == untouched
    crowded = housing(*(Brain(name, inside(0.5)) for name in "abc"))
    spread = settle(crowded, crowded, RADII[1])
    check_room(spread)
    places = [o.on.at for o in tenants(spread, "s1")]
    share = ANCESTOR.segments[0].share(Brain("a", inside(0)))
    np.testing.assert_allclose(places, [0.5 - share, 0.5, 0.5 + share], atol=1e-3)


def test_a_pair_of_eyes_shares_a_slice():
    pair = [Eye(f"e{side}", Attachment("s1", 0.3, side)) for side in (90.0, -90.0)]
    genome = housing(*pair, Brain("b", inside(0.4)))
    settled = settle(genome, genome, RADII[1])
    check_body(settled)
    left, right, brain = tenants(settled, "s1")
    assert left.on.at == right.on.at < brain.on.at


def test_a_full_segment_swells_only_for_a_new_organ():
    one = housing(Reserve("r1", inside(0.5)))
    two = housing(Reserve("r1", inside(0.5)), Reserve("r2", inside(0.6)))
    swollen = settle(one, two, RADII[1])
    check_room(swollen)
    assert swollen.segments[0].radius > ANCESTOR.segments[0].radius
    assert swollen.segments[1] == ANCESTOR.segments[1]
    thinner = replace(one, segments=(replace(one.segments[0], radius=0.03), one.segments[1]))
    with pytest.raises(InvalidGenome, match="too many organs"):
        settle(one, thinner, RADII[1])
    with pytest.raises(InvalidGenome, match="too many organs"):
        settle(one, two, thickest=0.045)


def test_organs_weigh_where_they_lie():
    model = build_model(housing(Reserve("r", inside(0.4))))
    organ = model.geom("r")
    np.testing.assert_allclose(organ.pos, [0.4 * 0.55, 0, 0], atol=1e-6)
    assert model.body_mass.sum() == pytest.approx(housing(Reserve("r", inside(0.4))).mass)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)


def test_evolution_puts_organs_together_or_apart():
    """New organs come with or without a body, and later move from one to another."""
    rng, with_body, moved, shared = np.random.default_rng(0), 0, 0, 0
    for i in range(150):
        child = Mutator(f"c{i}", rng).add_brain(ANCESTOR)
        with_body += len(child.segments) == 3
    assert 50 < with_body < 100
    for lineage in range(12):
        genome = housing(Reserve("r", inside(0.5)), Brain("b", inside(0.5, "s2")))
        for generation in range(12):
            child, _ = mutate(genome, f"c{lineage}x{generation}", rng, generation)
            homes = {o.id: o.on.segment for o in genome.organs if o.volume}
            moved += any(
                o.volume and homes.get(o.id, o.on.segment) != o.on.segment for o in child.organs
            )
            shared += any(len(tenants(child, s.id)) > 1 for s in child.segments)
            genome = child
    assert moved > 0 and shared > 0
