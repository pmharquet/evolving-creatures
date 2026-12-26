"""Replay a trained creature in plain MuJoCo, to check a gait is not a physics glitch."""

import mujoco
import numpy as np
import torch

from .anatomy import eye_rays, surface
from .body import build_model, start_height
from .brain import Brain
from .env import EFFORT, RESTING_ACTION, RHYTHMS, TILT
from .eyes import RANGE, RAYS
from .genome import Balance, Eye, Genome, Touch
from .sim import DECISION_TIME


@torch.no_grad()
def replay(
    genome: Genome, brain: Brain, seconds: float, step: float, seed: int = 0, on_decision=None
) -> float:
    """Distance covered on a plane with a precise solver and a physics step of `step` seconds."""
    model = build_model(genome, step=step)
    model.opt.iterations, model.opt.ls_iterations = 100, 50
    data, rng = mujoco.MjData(model), np.random.default_rng(seed)
    data.qpos[2] = start_height(genome)
    tilt = (rng.random(3) - 0.5) * TILT + [0, 0, np.radians(genome.heading)]
    mujoco.mju_euler2Quat(data.qpos[3:7], tilt, "XYZ")
    data.qpos[7:] = rng.uniform(-0.1, 0.1, model.njnt - 1)
    mujoco.mj_forward(model, data)
    start, energy = data.subtree_com[1, 0], genome.energy
    force = np.array([m.force for m in genome.muscles])
    network, outer = brain.model(), np.zeros_like(_outer_senses(genome, model, data))

    for t in range(round(seconds / DECISION_TIME)):
        phase = 2 * np.pi * DECISION_TIME * t * np.array(RHYTHMS)
        inner = data.qpos[7:], data.qvel[6:], data.act, data.actuator_length
        beat = np.sin(phase), np.cos(phase)
        senses = np.concatenate([*inner, [energy / genome.energy], *beat, outer])
        action = network.act(torch.tensor(senses, dtype=torch.float32)[None])[0]
        data.ctrl[:] = torch.sigmoid(action + RESTING_ACTION).numpy()
        mujoco.mj_step(model, data, round(DECISION_TIME / step))
        outer = _outer_senses(genome, model, data)
        work = np.maximum(data.actuator_force * data.actuator_velocity, 0).sum()
        energy -= (genome.power + EFFORT * (data.act * force).sum() + work) * DECISION_TIME
        if on_decision:
            on_decision(model, data)
        if energy <= 0:
            break
    return float(data.subtree_com[1, 0] - start)


def _outer_senses(genome: Genome, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Eyes, balance and touch, in the order of `World.sense`."""
    by_id, found = {b.id: b for b in genome.blocks}, []
    for eye in genome.having(Eye):
        body = data.body(eye.block)
        turn = body.xmat.reshape(3, 3)
        height = (body.xpos + turn @ surface(by_id[eye.block], eye.at))[2]
        falling = np.maximum(-(eye_rays(eye) @ turn.T)[:, 2], 1e-6)
        distance = np.clip(height / falling, 0, RANGE)
        found += [1 - distance / RANGE, np.zeros(RAYS)]
    for balance in genome.having(Balance):
        turned = data.site(balance.id).xmat.reshape(3, 3)
        turn, push = (data.sensor(f"{balance.id}:{kind}").data for kind in ("turn", "push"))
        found += [turned[2], turned[0], turn, push / 9.81]  # up, then ahead
    found += [np.log1p(data.sensor(touch.id).data) for touch in genome.having(Touch)]
    return np.concatenate([np.zeros(0), *found])
