import numpy as np
import pytest
import torch

from creatures import BRANCHED, SIMPLE
from evolving_creatures.course import BEHIND, CELL, ROWS, make_course

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")

WORLDS = 1024


def surface(heights, lane, x, y):
    """Height of the two triangles of each cell."""
    u, v = (x + BEHIND) / CELL, y / CELL + (ROWS - 1) / 2
    c, r = u.long(), v.long()
    fu, fv = u - c, v - r
    a, b = heights[lane, r, c], heights[lane, r + 1, c + 1]
    right, left = heights[lane, r, c + 1], heights[lane, r + 1, c]
    first = a + fu * (right - a) + fv * (b - right)
    second = a + fv * (left - a) + fu * (b - left)
    return torch.where(fu >= fv, first, second)


def world_on(genome, courses, worlds, **options):
    from evolving_creatures.env import World
    from evolving_creatures.terrain import Terrain

    return World(genome, worlds, 0, terrain=Terrain(courses), **options)


def skin(half: torch.Tensor, count: int = 41) -> torch.Tensor:
    """Points all over the surface of a box."""
    line = torch.linspace(-1, 1, count, device="cuda")
    a, b = (grid.flatten() for grid in torch.meshgrid(line, line, indexing="ij"))
    faces = [
        torch.stack([a, b, torch.full_like(a, side)], 1).roll(axis, 1)
        for side in (-1, 1)
        for axis in range(3)
    ]
    return torch.cat(faces) * half


def sinking(world, geom: int) -> tuple[torch.Tensor, torch.Tensor]:
    """How far each block is under the ground at its worst place, by brute force."""
    import warp as wp

    from evolving_creatures.sim import rotate

    data, terrain = world.sim.data, world.terrain
    center = wp.to_torch(data.geom_xpos)[:, geom] + world.origin
    turn = wp.to_torch(data.geom_xquat)[:, geom]
    half = torch.tensor(world.model.geom_size[geom], dtype=torch.float32, device="cuda")
    points = skin(half)
    places = center[:, None] + rotate(
        turn[:, None].expand(-1, len(points), -1), points.expand(len(center), -1, -1)
    )
    ground = surface(terrain.heights, world.lane[:, None].long(), places[..., 0], places[..., 1])
    return (ground - places[..., 2]).max(1).values, center[:, 1].abs() < 1.7


def test_level_relief_feels_like_a_plane():
    from evolving_creatures.env import World

    course = make_course(0, ("flat",))
    course.grip[:] = 1.0
    ends = []
    for world in (World(BRANCHED, 512, 0), world_on(BRANCHED, [course], 512)):
        for t in range(150):
            world.step(torch.full((512, world.actions), 6 * np.sin(t / 4), device="cuda"))
        found = int(world.sim.data.nacon.numpy()[0])
        contact = world.sim.data.contact
        ground = contact.geom.numpy()[:found, 0] == world.model.geom("ground").id
        normals = contact.frame.numpy()[:found, 0][ground]
        np.testing.assert_allclose(normals, np.tile([0, 0, 1], (len(normals), 1)), atol=1e-3)
        depth = contact.dist.numpy()[:found][ground].mean()
        ends.append((world.distance.mean().item(), ground.sum() / 512, depth))
    for plane, relief, tolerance in zip(*ends, (0.01, 0.15, 2e-4), strict=True):
        assert relief == pytest.approx(plane, abs=tolerance)


def test_blocks_touch_rough_ground_where_they_sink():
    import mujoco_warp as mjw

    torch.manual_seed(0)
    courses = [make_course(seed, ("rough", "steps", "up")) for seed in range(8)]
    world = world_on(BRANCHED, courses, WORLDS, start_blocks=8)
    model, sim = world.model, world.sim
    # Thrown anywhere on the course, around the height where they start to touch.
    pose = sim.qpos.clone()
    pose[:, 0] = 9 * torch.rand(WORLDS, device="cuda") - 1
    pose[:, 1] = 2 * torch.rand(WORLDS, device="cuda") - 1
    pose[:, 3:7] = torch.nn.functional.normalize(torch.randn(WORLDS, 4, device="cuda"), dim=1)
    x, y, _ = (pose[:, :3] + world.origin).T
    ground = surface(world.terrain.heights, world.lane.long(), x, y)
    pose[:, 2] = 0.4 * torch.rand(WORLDS, device="cuda") + ground - world.origin[:, 2]
    sim.reset(torch.ones(WORLDS, dtype=torch.bool, device="cuda"), pose)
    mjw.kinematics(sim.model, sim.data)
    mjw.collision(sim.model, sim.data)

    data, errors, missed, invented = sim.data, [], 0, 0
    found, c = int(data.nacon.numpy()[0]), data.contact
    worlds, geoms, dist = (f.numpy()[:found] for f in (c.worldid, c.geom, c.dist))
    upward = c.frame.numpy()[:found, 0, 2]
    for block in BRANCHED.blocks:
        geom = model.geom(block.id).id
        sunk, inside = (part.cpu().numpy() for part in sinking(world, geom))
        for w in np.flatnonzero(inside & (np.abs(sunk) < 0.02)):
            mine = (worlds == w) & (geoms[:, 0] == model.geom("ground").id) & (geoms[:, 1] == geom)
            if abs(sunk[w]) > 0.002:
                missed += sunk[w] > 0 and not mine.any()
                invented += sunk[w] < 0 and mine.any()
            if sunk[w] > 0 and mine.any():
                # Lifting the block by this much would free it.
                errors.append((-dist[mine] / upward[mine].clip(0.2)).max() - sunk[w])
    errors = np.abs(errors)
    assert len(errors) > 50 and missed == invented == 0
    assert np.quantile(errors, 0.95) < 1e-3


def test_bodies_at_rest_lie_on_rough_ground():
    courses = [make_course(seed, ("rough", "steps")) for seed in range(16)]
    for genome in (SIMPLE, BRANCHED):
        world = world_on(genome, courses, 256, start_blocks=8)
        world.births[:, :, 0] += 5
        world.births[:, :, 2] += 0.5
        world.restart(torch.ones(256, dtype=torch.bool, device="cuda"))
        # A body that still tips over may dip for an instant; one that sinks stays there.
        depths = torch.full((len(genome.blocks), 256), torch.inf, device="cuda")
        for t in range(270):
            world.step(torch.full((256, world.actions), -10.0, device="cuda"))
            if t in (249, 259, 269):
                for i, block in enumerate(genome.blocks):
                    sunk, inside = sinking(world, world.model.geom(block.id).id)
                    depths[i] = torch.minimum(depths[i], torch.where(inside, sunk, 0.0))
        assert world.unstable == 0 and world.saturated == 0
        assert depths.max() < 0.01
