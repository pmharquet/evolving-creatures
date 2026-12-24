from dataclasses import replace

import mujoco
import numpy as np
import pytest

from creatures import ANCESTOR, BRANCHED
from evolving_creatures.body import build_model, check_body, rest_frames
from evolving_creatures.genome import Attachment, Genome, InvalidGenome, Reserve
from evolving_creatures.housing import settle
from evolving_creatures.mutation import RADII, SHARES, Mutator, _attempt
from evolving_creatures.symmetry import Symmetry, echo


def swing(genome: Genome, angles: dict[str, float], turn: float = 0.0) -> mujoco.MjData:
    """The body with its root at the origin, turned by `turn`, and its joints at given angles."""
    model = build_model(genome)
    data = mujoco.MjData(model)
    heading = (np.radians(genome.heading) + turn) / 2
    data.qpos[:7] = [0, 0, 0, np.cos(heading), 0, 0, np.sin(heading)]
    for name, angle in angles.items():
        data.joint(name).qpos[0] = angle
    mujoco.mj_forward(model, data)
    return data


def test_the_ancestor_is_symmetric_until_a_weight_is_added_on_one_side():
    assert Symmetry.of(ANCESTOR).segments == {"s1": "s2", "s2": "s1"}
    assert Symmetry.of(BRANCHED) is None
    lopsided = Reserve("r", Attachment("s1", 0.5, None))
    assert Symmetry.of(replace(ANCESTOR, organs=(*ANCESTOR.organs, lopsided))) is None


def test_rest_frames_match_the_simulator():
    data, frames = swing(BRANCHED, {}), rest_frames(BRANCHED)
    for name, (origin, frame) in frames.items():
        np.testing.assert_allclose(data.body(name).xpos, origin, atol=1e-6)
        np.testing.assert_allclose(data.body(name).xmat.reshape(3, 3), frame, atol=1e-6)


@pytest.mark.parametrize("seed", range(12))
def test_repeated_mutations_move_as_mirror_images(seed):
    """Grow a body, then swing twin joints alike: every muscle must stay its twin's image."""
    rng, genome, grown = np.random.default_rng(seed), ANCESTOR, 0
    while grown < 4:
        mutator = Mutator(f"c{grown}", rng)
        kind = list(SHARES)[rng.integers(len(SHARES))]
        try:
            changed = settle(genome, kind(mutator, genome), RADII[1])
            changed = echo(genome, changed, Symmetry.of(genome), mutator.name)
            changed = settle(genome, changed, RADII[1])
            assert Symmetry.of(changed)
            check_body(changed)
            genome = changed
            grown += 1
        except InvalidGenome:
            continue
    twins = Symmetry.of(genome)
    angles = {}
    for s in genome.segments[1:]:
        angles[s.id] = angles.get(twins.segments[s.id], float(rng.uniform(-0.5, 0.5)))
    # Opening the hinge of the V turns the plane that separates its two sides.
    data = swing(genome, angles, turn=-angles["s2"] / 2)
    ends = {}
    for organ in genome.muscles:
        ends[organ.id] = [data.site(f"{organ.id}:{e}").xpos for e in ("start", "end")]
    middle = np.mean([p[1] for pair in ends.values() for p in pair])
    for name, points in ends.items():
        image = [p * [1, -1, 1] + [0, 2 * middle, 0] for p in points]
        other = ends[twins.organs[name]]
        gaps = [np.abs(np.subtract(image, o)).max() for o in (other, other[::-1])]
        assert min(gaps) < 0.04


def test_a_lone_body_grows_in_the_middle_and_stays_there():
    """Like a head at the tip of the V, whose two parents are both on one side."""
    rng, alone = np.random.default_rng(3), 0
    for i in range(200):
        mutator = Mutator(f"c{i}", rng)
        try:
            grown = echo(
                ANCESTOR, mutator.add_reserve(ANCESTOR), Symmetry.of(ANCESTOR), mutator.name
            )
            grown = settle(ANCESTOR, grown, RADII[1])
            if len(grown.segments) != 3:
                continue
            head = grown.segments[2].id
            assert [o.on.segment for o in grown.organs if o.volume] == [head]
            opened = echo(grown, mutator.tune(grown), Symmetry.of(grown), mutator.name)
        except InvalidGenome:
            continue
        assert Symmetry.of(opened).segments[head] == head
        alone += opened.segments[1].joint != grown.segments[1].joint
    assert alone > 0


def test_every_kind_of_mutation_can_be_repeated():
    rng, body = np.random.default_rng(0), ANCESTOR
    for kind in (Mutator.add_segment, *SHARES):
        for _ in range(50):
            changed = _attempt(Mutator(kind.__name__, rng), kind, body)
            if changed and Symmetry.of(changed):
                body = changed
                break
        else:
            pytest.fail(f"{kind.__name__} never kept the body symmetric")
