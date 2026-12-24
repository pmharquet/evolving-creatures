"""Replay a trained creature in plain MuJoCo, to check a gait is not a physics glitch."""

import copy

import mujoco
import numpy as np
import torch

from .body import build_model, start_height
from .env import DECISION_TIME, EFFORT, RESTING_ACTION, TILT
from .genome import Genome
from .ppo import ActorCritic


@torch.no_grad()
def replay(
    genome: Genome, brain: ActorCritic, seconds: float, step: float, seed: int = 0, on_decision=None
) -> float:
    """Distance covered with a precise solver and a physics step of `step` seconds."""
    model = build_model(genome, step=step)
    model.opt.iterations, model.opt.ls_iterations = 100, 50
    data, rng = mujoco.MjData(model), np.random.default_rng(seed)
    data.qpos[2] = start_height(model)
    tilt = (rng.random(3) - 0.5) * TILT + [0, 0, np.radians(genome.heading)]
    mujoco.mju_euler2Quat(data.qpos[3:7], tilt, "XYZ")
    data.qpos[7:] = rng.uniform(-0.1, 0.1, model.njnt - 1)
    mujoco.mj_forward(model, data)
    start, energy = data.subtree_com[1, 0], genome.energy
    force = np.array([m.force for m in genome.muscles])
    brain = copy.deepcopy(brain).cpu()

    for _ in range(round(seconds / DECISION_TIME)):
        share = [energy / genome.energy]
        senses = np.concatenate(
            [data.qpos[7:], data.qvel[6:], data.act, data.actuator_length, share]
        )
        action = brain.act(torch.tensor(senses, dtype=torch.float32)[None])[0]
        data.ctrl[:] = torch.sigmoid(action + RESTING_ACTION).numpy()
        mujoco.mj_step(model, data, round(DECISION_TIME / step))
        work = np.maximum(data.actuator_force * data.actuator_velocity, 0).sum()
        energy -= (genome.power + EFFORT * (data.act * force).sum() + work) * DECISION_TIME
        if on_decision:
            on_decision(model, data)
        if energy <= 0:
            break
    return float(data.subtree_com[1, 0] - start)
