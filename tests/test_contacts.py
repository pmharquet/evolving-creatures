import numpy as np
import pytest
import torch

from creatures import ANCESTOR
from evolving_creatures.course import BEHIND, CELL, ROWS, make_course

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def surface(course, x, y):
    """Height of the two triangles of each cell."""
    u, v = (x + BEHIND) / CELL, y / CELL + (ROWS - 1) / 2
    c, r = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv, h = u - c, v - r, course.heights
    a, b = h[r, c], h[r + 1, c + 1]
    right, left = h[r, c + 1], h[r + 1, c]
    first = a + fu * (right - a) + fv * (b - right)
    second = a + fv * (left - a) + fu * (b - left)
    return np.where(fu >= fv, first, second)


def contacts_of(world):
    data = world.sim.data
    found, c = int(data.nacon.numpy()[0]), data.contact
    fields = (c.worldid, c.geom, c.dist, c.pos, c.frame)
    return [field.numpy()[:found] for field in fields]


WORLDS = 1024


def world_on(courses, worlds, **options):
    from evolving_creatures.env import World
    from evolving_creatures.terrain import Terrain

    return World(ANCESTOR, worlds, 0, terrain=Terrain(courses), **options)


def test_level_relief_feels_like_a_plane():
    from evolving_creatures.env import World

    course = make_course(0, ("flat",))
    course.grip[:] = 1.0
    ends = []
    for world in (World(ANCESTOR, 512, 0), world_on([course], 512)):
        for t in range(150):
            world.step(torch.full((512, 1), 6 * np.sin(t / 4), device="cuda"))
        worlds, _, dist, _, frame = contacts_of(world)
        np.testing.assert_allclose(frame[:, 0], np.tile([0, 0, 1], (len(dist), 1)), atol=1e-3)
        ends.append((world.distance.mean().item(), len(dist) / 512, dist.mean()))
    for plane, relief, tolerance in zip(*ends, (0.01, 0.15, 2e-4), strict=True):
        assert relief == pytest.approx(plane, abs=tolerance)


def test_contacts_are_the_nearest_points_of_rough_ground():
    torch.manual_seed(0)
    kinds = ("rough", "steps", "up")
    courses = [make_course(seed, kinds) for seed in range(8)]
    world = world_on(courses, WORLDS, start_blocks=8)
    model, sim = world.model, world.sim
    # Thrown anywhere on the course, around the height where they start to touch.
    pose = sim.qpos.clone()
    pose[:, 0] = 9 * torch.rand(WORLDS, device="cuda") - 1
    pose[:, 1] = 2 * torch.rand(WORLDS, device="cuda") - 1
    pose[:, 3:7] = torch.nn.functional.normalize(torch.randn(WORLDS, 4, device="cuda"), dim=1)
    place = (pose[:, :3] + world.origin).cpu().numpy()
    lanes = world.lane.cpu().numpy()
    ground = [surface(courses[k], x, y) for k, (x, y, _) in zip(lanes, place, strict=True)]
    pose[:, 2] = (
        0.4 * torch.rand(WORLDS, device="cuda")
        + torch.tensor(np.array(ground), device="cuda")
        - world.origin[:, 2]
    )
    sim.reset(torch.ones(WORLDS, dtype=torch.bool, device="cuda"), pose)
    import mujoco_warp as mjw

    mjw.kinematics(sim.model, sim.data)
    mjw.collision(sim.model, sim.data)
    worlds, geoms, dist, pos, frame = contacts_of(world)
    centers, turns = sim.data.geom_xpos.numpy(), sim.data.geom_xquat.numpy()
    origins, errors = world.origin.cpu().numpy(), []
    grid = np.arange(-0.07, 0.0701, 0.0025)  # no contact is further from the bone
    dx, dy = np.meshgrid(grid, grid)
    for w in range(WORLDS):
        for geom in np.flatnonzero(model.geom_type == 3):
            radius, half = model.geom_size[geom][:2]
            w_, x_, y_, z_ = turns[w, geom]
            axis = np.array(
                [2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_**2 + y_**2)]
            )
            spheres = centers[w, geom] + origins[w] + np.linspace(-half, half, 60)[:, None] * axis
            course = courses[lanes[w]]
            if abs(spheres[:, 1]).max() > 2.2:
                continue
            height = spheres[:, 2] - surface(course, spheres[:, 0], spheres[:, 1])
            if not -0.03 < height.min() - radius < 0.02:
                continue
            px, py = spheres[:, 0, None, None] + dx, spheres[:, 1, None, None] + dy
            points = np.stack([px, py, surface(course, px, py)], axis=-1)
            nearest = np.linalg.norm(points - spheres[:, None, None], axis=-1).min((1, 2))
            expected = np.where(height > 0, nearest, -nearest).min() - radius
            mine = dist[(worlds == w) & (geoms[:, 1] == geom)]
            if abs(expected) > 0.002:
                assert (len(mine) > 0) == (expected < 0), (w, geom, expected, mine)
            if len(mine):
                errors.append(mine.min() - expected)
    errors = np.abs(errors)
    assert len(errors) > 50 and np.quantile(errors, 0.95) < 5e-4 and errors.max() < 0.005
