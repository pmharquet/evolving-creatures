import pytest
import torch

from creatures import BRANCHED
from evolving_creatures.meadow import make_meadow
from evolving_creatures.recording import Recorder

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

RELAXED = torch.full((4, 3), -50.0)


@pytest.fixture
def meadow():
    from evolving_creatures.foraging import Foraging
    from evolving_creatures.terrain import Terrain

    terrain = Terrain([make_meadow(1), make_meadow(2)])

    def world(**options):
        return Foraging(BRANCHED, 4, 0, terrain=terrain, **options)

    return world


def serve(env, world: int, piece: int = 0) -> None:
    """Puts a piece of food on the trunk of a creature."""
    env.food = env.food.clone()
    trunk = env.model.body("trunk").id
    env.food[world, piece] = env.sim.body_position[world, trunk] + env.origin[world]


def test_touching_food_feeds_once_and_only_that_creature(meadow):
    from evolving_creatures.foraging import MEAL

    env, still = meadow(), RELAXED.cuda()
    for _ in range(50):
        env.step(still)
    assert env.meals.tolist() == [0, 0, 0, 0]
    serve(env, 1)
    before = env.energy.clone()
    env.step(still)
    assert env.meals.tolist() == [0, 1, 0, 0]
    gained = (env.energy - before).tolist()
    assert gained[1] == pytest.approx(min(MEAL, env.capacity - before[1].item()), abs=2)
    assert max(gained[0], *gained[2:]) < 0
    env.step(still)
    assert env.result.tolist() == [0, 1, 0, 0]


def test_food_comes_back_with_the_next_life_only(meadow):
    env, still = meadow(), RELAXED.cuda()
    env.step(still)
    for world in (0, 1):
        serve(env, world)
    env.step(still)
    env.restart(torch.tensor([True, False, False, False], device="cuda"))
    assert env.meals.tolist() == [0, 1, 0, 0]
    assert env.eaten.sum(1).tolist() == [0, 1, 0, 0]


def test_going_towards_food_counts_and_eating_is_no_step_back(meadow):
    env, still = meadow(), RELAXED.cuda()
    env.step(still)
    # A piece on the way to the nearest one, 5 cm closer: as good as having walked.
    way, gap = env._nearest_food()
    env.food = env.food.clone()
    env.food[:, 0] = env._place() + way * (1 - 0.05 / gap[:, None])
    before = env.distance.clone()
    env.step(still)
    gained = (env.distance - before).cpu()
    torch.testing.assert_close(gained, torch.full((4,), 0.05), atol=0.02, rtol=0)
    serve(env, 2)
    before = env.distance.clone()
    env.step(still)
    assert env.meals[2] == 1
    after = env.distance.clone()
    env.step(still)
    assert abs(env.distance[2] - after[2]) < 0.05  # though the next piece is farther


def test_a_replay_tells_when_each_piece_was_eaten(meadow):
    env, still = meadow(), RELAXED.cuda()
    recorder = Recorder(env, decisions=4)
    for t in range(4):
        if t == 2:
            serve(env, 3, piece=5)
        env.step(still)
        recorder.capture(t)
    _, eaten = recorder.run(3, 4)
    assert [i for i, when in enumerate(eaten) if when is not None] == [5]
    assert eaten[5] == 2
    assert recorder.run(3, 2)[1][5] is None  # not yet


def test_walls_hold_creatures_on_all_four_sides(meadow):
    from evolving_creatures.meadow import EDGE

    env, still = meadow(), RELAXED.cuda()
    sides = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32, device="cuda")
    env.sim.qpos[:, :2] += (EDGE - 1.0) * sides
    env.sim.qpos[:, 2] += 0.5
    env.sim.qvel[:, :2] = 6.0 * sides
    furthest = torch.zeros(4, device="cuda")
    for _ in range(50):
        env.step(still)
        away = torch.einsum("wbk,wk->wb", env.sim.body_position[:, 1:, :2], sides)
        furthest = furthest.maximum(away.amax(1))
    assert (furthest > EDGE - 0.5).all() and (furthest < EDGE + 0.1).all()
