import mujoco
import numpy as np
import torch

from evolving_creatures.eyes import RANGE, GroundRays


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

    ground = GroundRays(torch.tensor(heights * top, dtype=torch.float32), half)
    got = ground.cast(
        torch.tensor(origins, dtype=torch.float32), torch.tensor(rays, dtype=torch.float32)
    ).numpy()

    seen = ~np.isnan(expected)
    error = np.abs(got[seen] - expected[seen])
    assert seen.sum() > 80
    assert np.median(error) < 0.01
    assert np.quantile(error, 0.95) < 0.05


def test_ray_to_the_sky_reports_the_range():
    ground = GroundRays(torch.zeros(11, 11), 5.0)
    up = ground.cast(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[0.0, 0.0, 1.0]]))
    assert up.item() == RANGE
