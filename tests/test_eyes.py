import mujoco
import numpy as np
import pytest
import torch

from evolving_creatures.eyes import FAN, RANGE, RAYS, GroundRays


def test_rays_match_mujoco():
    cells, half, top = 81, 4.0, 0.3
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset><hfield name="h" nrow="{cells}" ncol="{cells}" '
        f'size="{half} {half} {top} 1"/></asset>'
        '<worldbody><geom type="hfield" hfield="h"/></worldbody></mujoco>'
    )
    x = np.linspace(-half, half, cells)
    heights = 0.5 + 0.25 * np.sin(2 * x)[None, :] + 0.25 * np.cos(3 * x)[:, None]
    model.hfield_data[:] = heights.ravel()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(0)
    origins = np.column_stack([rng.uniform(-1, 1, (200, 2)), rng.uniform(0.4, 1.5, 200)])
    angles, pitch = rng.uniform(0, 2 * np.pi, 200), rng.uniform(-1.4, 0.2, 200)
    rays = np.column_stack(
        [np.cos(angles) * np.cos(pitch), np.sin(angles) * np.cos(pitch), np.sin(pitch)]
    )
    expected = []
    for origin, ray in zip(origins, rays, strict=True):
        hit = mujoco.mj_ray(model, data, origin, ray, None, 1, -1, np.zeros(1, np.int32), None)
        expected.append(hit if 0 <= hit < 3.0 else np.nan)
    expected = np.array(expected)

    field = torch.tensor(heights * top, dtype=torch.float32)[None]
    ground = GroundRays(field, 2 * half / (cells - 1), (-half, -half))
    got, _ = ground.cast(_batch(origins), _batch(rays))
    got = got[0].numpy()

    seen = ~np.isnan(expected)
    error = np.abs(got[seen] - expected[seen])
    assert seen.sum() > 80
    assert np.median(error) < 0.01
    assert np.quantile(error, 0.95) < 0.05


def _batch(vectors) -> torch.Tensor:
    return torch.tensor(np.array(vectors), dtype=torch.float32)[None]


def test_rays_tell_water_from_ground_and_stop_at_walls():
    """Flat ground at 0, and from x = 2 m on a pool 1 m deep whose surface is at -0.2."""
    heights, water = torch.zeros(1, 41, 101), torch.full((1, 41, 101), -1e6)
    heights[:, :, 21:], water[:, :, 21:] = -1.0, -0.2
    ground = GroundRays(heights, 0.1, (0.0, -2.0), water, walls=(4.0, 1.5))
    down, side, up, ahead = (0, 0, -1), (0, 1, 0), (0, 0, 1), (1, 0, 0)
    origins = [(1, 0, 0.5), (3, 0, 0.5), (3, 0, -0.5), *[(1, 0, 0.5)] * 3]
    distance, wet = ground.cast(_batch(origins), _batch([down, down, down, side, up, ahead]))
    np.testing.assert_allclose(distance[0], [0.5, 0.7, 0.5, 1.5, RANGE, 3.0], atol=1e-3)
    assert wet[0].tolist() == [0, 1, 0, 0, 0, 0]


def test_eyes_tell_where_food_is_unless_the_ground_hides_it():
    """Flat ground at 0, with a wall 1 m high between x = -2 and x = -1.5 m."""
    heights = torch.zeros(1, 81, 81)
    heights[:, :, 20:25] = 1.0
    ground = GroundRays(heights, 0.1, (-4.0, -4.0))
    turns = np.radians(np.linspace(-FAN / 2, FAN / 2, RAYS))
    fan = np.column_stack([np.cos(turns), np.sin(turns), 0 * turns])
    lane = torch.zeros(1, dtype=torch.int32)

    def spot(places, side=1, eaten=()):
        gone = torch.zeros(1, len(places), dtype=torch.int32)
        gone[0, list(eaten)] = 1
        rays = torch.tensor(fan * [side, 1, 1], dtype=torch.float32)[None, None]
        return ground.spot(_batch([(0, 0, 0.3)]), rays, lane, _batch(places), gone)[0, 0].numpy()

    ahead, left, behind = (2.0, 0.15, 0.3), (1.0, 0.9, 0.1), (-3.0, 0.15, 0.1)
    seen = spot([ahead, left, behind])
    assert np.flatnonzero(seen).tolist() == [4, 7]
    assert seen[4] == pytest.approx(1 - 2 / RANGE, abs=0.01)
    assert np.flatnonzero(spot([ahead, left], eaten=[1])).tolist() == [4]
    assert not spot([(1.0, 0.1, 2.5), (RANGE + 0.5, 0.0, 0.3)]).any()  # too high, too far
    assert not spot([behind], side=-1).any()  # behind the wall
    assert spot([(-1.0, 0.15, 0.1)], side=-1).any()  # in front of it
