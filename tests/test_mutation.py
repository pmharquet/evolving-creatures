import mujoco
import numpy as np
import pytest

from creatures import ANCESTOR, BRANCHED
from evolving_creatures.body import build_model, check_body
from evolving_creatures.genome import (
    Attachment,
    Genome,
    InvalidGenome,
    Joint,
    Muscle,
    Segment,
)
from evolving_creatures.mutation import SHARES, Mutator, _flip_side, _flip_top, mutate


def pair(joint: Joint) -> Genome:
    muscle = Muscle("m", Attachment("a", 0.5), Attachment("b", 0.5), 100.0)
    return Genome("t", (Segment("a", 0.5, 0.04), Segment("b", 0.4, 0.04, "a", joint)), (muscle,))


def test_lineages_stay_viable_and_varied():
    rng, seen, sizes = np.random.default_rng(0), set(), set()
    for lineage in range(8):
        genome = ANCESTOR
        for generation in range(1, 21):
            genome, applied = mutate(genome, f"c{lineage}x{generation}", rng, generation)
            seen |= set(applied)
            sizes.add(len(genome.segments))
            assert Genome.from_json(genome.to_json()) == genome
            assert genome.generation == generation
    assert seen == {kind.__name__ for kind in SHARES}
    assert max(sizes) >= 5


def test_surviving_parts_keep_their_names():
    rng = np.random.default_rng(1)
    for i in range(60):
        child, applied = mutate(BRANCHED, f"c{i}", rng, 1)
        old = {p.id: type(p) for p in (*BRANCHED.segments, *BRANCHED.organs)}
        new = {p.id: type(p) for p in (*child.segments, *child.organs)}
        assert all(old[name] is new[name] for name in old.keys() & new.keys())
        assert all(name.split("-")[1] == f"c{i}" for name in new.keys() - old.keys())
        if "remove" not in applied:
            assert old.keys() <= new.keys()


@pytest.mark.parametrize("flip, axis", [(_flip_side, 1), (_flip_top, 2)])
def test_mirrored_limbs_move_as_mirror_images(flip, axis, monkeypatch):
    mutator = Mutator("c", np.random.default_rng(0))
    choices = iter([BRANCHED.segments[1], flip])
    monkeypatch.setattr(mutator, "pick", lambda items: next(choices))
    genome = mutator.mirror(BRANCHED)
    assert len(genome.segments) == 6 and len(genome.muscles) == 3
    copies = {"left": "segment-c-1", "foot": "segment-c-2"}

    model = build_model(genome)
    data = mujoco.MjData(model)
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    for (name, copy), angle in zip(copies.items(), (0.4, -0.7), strict=True):
        data.joint(name).qpos[0] = data.joint(copy).qpos[0] = angle
    mujoco.mj_forward(model, data)
    reflection = np.ones(3)
    reflection[axis] = -1
    for name, copy in copies.items():
        np.testing.assert_allclose(
            data.geom(copy).xpos, data.geom(name).xpos * reflection, atol=1e-6
        )
    muscle = next(m.id for m in genome.muscles if m.id not in ("m1", "m2"))
    for end in ("start", "end"):
        expected = data.site(f"m2:{end}").xpos * reflection
        np.testing.assert_allclose(data.site(f"{muscle}:{end}").xpos, expected, atol=1e-6)


def test_bodies_that_fold_into_themselves_are_refused():
    check_body(pair(Joint((0, 0, 1), (0, 1, 0), min=-50, max=50)))
    with pytest.raises(InvalidGenome, match="folds"):
        check_body(pair(Joint((0, 0, 1), (0, 1, 0), min=-50, max=90)))
    with pytest.raises(InvalidGenome, match="folds"):
        check_body(pair(Joint((0, 0, 1), (1, 0, 0), at=0.2)))


def test_limbs_that_overlap_at_rest_are_refused():
    first = pair(Joint((0, 0, 1), (0, 1, 0), min=-50, max=50))
    twin = Segment("c", 0.4, 0.04, "a", Joint((0, 0, 1), (0.05, 1, 0), min=-40, max=40))
    with pytest.raises(InvalidGenome, match="overlap"):
        check_body(Genome("t", (*first.segments, twin), first.organs))


def test_limbs_may_share_a_joint():
    first = pair(Joint((0, 0, 1), (0, 1, 0), min=-50, max=50))
    twin = Segment("c", 0.4, 0.04, "a", Joint((0, 0, 1), (0, -1, 0), min=-50, max=50))
    genome = Genome("t", (*first.segments, twin), first.organs)
    check_body(genome)
    masses = build_model(genome).body_mass[2:]
    assert masses[1] == pytest.approx(twin.mass)
