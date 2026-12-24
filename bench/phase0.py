"""Phase 0: how many decisions per second does the GPU reach, learning included?

uv run python bench/phase0.py                 # every body, on flat ground and on relief
uv run python bench/phase0.py --cold          # with an empty kernel cache
"""

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import mujoco
import torch
import warp as wp
from bodies import (
    BODIES,
    MUSCLE_FORCE,
    RELIEF_CELL,
    RELIEF_HALF_SIZE,
    RELIEF_HEIGHT,
    build_model,
    eye_rays,
)

from evolving_creatures.eyes import GroundRays
from evolving_creatures.ppo import PPO, ActorCritic, PPOConfig
from evolving_creatures.sim import SUBSTEPS, BatchSim, rotate

DECISION_TIME = 0.02
EPISODE_DECISIONS = 3000  # 60 s
START_ENERGY = 500.0
EFFORT = 0.02  # W per newton of activated muscle
INHERITED, BLANK = 2_000_000, 5_000_000
EVALUATION_WORLDS = 64
# Contacts and constraints reserved per world, by (segments, relief).
LIMITS = {
    (2, False): (16, 64), (6, False): (32, 128), (12, False): (48, 224),
    (2, True): (32, 128), (6, True): (64, 256), (12, True): (96, 384),
}  # fmt: skip


class Env:
    """Move forward on limited energy; the episode ends at 60 s or at zero joules."""

    def __init__(self, segments: int, relief: bool, worlds: int, agitated: bool = False):
        body = BODIES[segments]
        model = build_model(segments, relief, senses=relief)
        self.sim = BatchSim(model, worlds, *LIMITS[segments, relief])
        self.fixed_power = 0.2 * segments + 0.1 * body.muscle_count + 0.5 * body.brains
        self.relief = None
        if relief:
            self.fixed_power += 0.5 * body.eyes + 0.1 + 0.05 * segments  # eyes, ear, skin
            heights = torch.tensor(model.hfield_data, device="cuda", dtype=torch.float32)
            heights = heights.reshape(model.hfield_nrow[0], -1) * RELIEF_HEIGHT
            self.rays = GroundRays(heights, RELIEF_HALF_SIZE)
            self.eyes = [model.site(f"eye{i}").id for i in range(body.eyes)]
            self.fan = torch.tensor(eye_rays(), device="cuda", dtype=torch.float32)
            # Highest point under the body, so that no creature starts inside a bump.
            self.relief = torch.nn.functional.max_pool2d(heights[None], 21, stride=1, padding=10)[0]
        self.clearance = 0.02 + body_depth(model)
        self.energy = torch.full((worlds,), START_ENERGY, device="cuda")
        self.age = torch.randint(0, EPISODE_DECISIONS, (worlds,), device="cuda")
        self.fresh = torch.ones(worlds, dtype=torch.bool, device="cuda")
        self.position = torch.zeros(worlds, device="cuda")
        self.saturated = torch.zeros((), dtype=torch.int64, device="cuda")
        self.unstable = torch.zeros((), dtype=torch.int64, device="cuda")
        self.agitated, self.decisions = agitated, 0
        self.sim.reset(self.fresh, self._starts())

    def _starts(self) -> torch.Tensor:
        qpos = torch.zeros_like(self.sim.qpos)
        qpos[:, 3] = 1.0
        qpos[:, 7:].uniform_(-0.1, 0.1)
        if self.relief is not None:
            qpos[:, 0].uniform_(-25.0, 5.0)
            qpos[:, 1].uniform_(-25.0, 25.0)
            cell = ((qpos[:, :2] + RELIEF_HALF_SIZE) / RELIEF_CELL).long()
            qpos[:, 2] = self.relief[cell[:, 1], cell[:, 0]]
        qpos[:, 2] += self.clearance
        return qpos

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What the creature senses, and the fuller state only the critic sees."""
        s = self.sim
        own = [s.qpos[:, 7:], s.qvel[:, 6:], s.act, s.muscle_length, self.energy[:, None] / 500]
        if self.relief is not None:
            own += [s.sensors, self._look()]
        obs = torch.cat(own, dim=1)
        return obs, torch.cat([obs, s.qpos[:, 2:7], s.qvel[:, :6]], dim=1)

    def _look(self) -> torch.Tensor:
        """Distance seen by every ray of every eye."""
        eyes = self.sim.site_quaternion[:, self.eyes, None]
        directions = rotate(
            eyes.expand(-1, -1, len(self.fan), -1), self.fan.expand(*eyes.shape[:2], -1, -1)
        )
        origins = self.sim.site_position[:, self.eyes, None].expand_as(directions)
        return self.rays.cast(origins, directions).flatten(1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.sim
        if not self.agitated:
            s.ctrl.copy_(torch.sigmoid(action))
        elif self.decisions % 12 == 0:
            s.ctrl.copy_((torch.rand_like(action) < 0.5).float())
        self.decisions += 1
        s.step()
        self.saturated += s.take_saturated().sum()

        work = (s.muscle_force * s.muscle_velocity).clamp(min=0).sum(1)
        power = self.fixed_power + EFFORT * MUSCLE_FORCE * s.act.sum(1) + work
        position = s.center_of_mass[:, 0].clone()
        speed = torch.where(self.fresh, 0.0, (position - self.position) / DECISION_TIME)
        broken = ~(torch.isfinite(s.qpos).all(1) & torch.isfinite(power) & (speed.abs() < 30))
        self.unstable += broken.sum()

        self.energy -= power * DECISION_TIME
        self.age += 1
        done = broken | (self.energy <= 0) | (self.age >= EPISODE_DECISIONS)
        if self.relief is not None:
            done |= s.qpos[:, :2].abs().amax(1) > RELIEF_HALF_SIZE - 1
        reward = torch.where(broken, 0.0, speed - 0.002 * power)

        s.reset(done, self._starts())
        self.energy.masked_fill_(done, START_ENERGY)
        self.age.masked_fill_(done, 0)
        self.position, self.fresh = position, done
        return reward, done.float()


def body_depth(model: mujoco.MjModel) -> float:
    """Distance from the root down to the lowest point of the body at rest."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    capsules = model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
    radius, half = model.geom_size[capsules, 0], model.geom_size[capsules, 1]
    bottom = data.geom_xpos[capsules, 2] - abs(data.geom_xmat[capsules, 8]) * half - radius
    return float(-bottom.min())


def clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class Trainer:
    def __init__(self, env: Env, brains: int):
        self.env, self.config = env, PPOConfig()
        obs, state = env.observe()
        worlds, actions = env.sim.worlds, env.sim.ctrl.shape[1]
        self.model = ActorCritic(obs.shape[1], state.shape[1], actions, brains).cuda()
        self.ppo = PPO(self.model, self.config)
        t = self.config.horizon
        self.obs = torch.zeros(t, worlds, obs.shape[1], device="cuda")
        self.states = torch.zeros(t + 1, worlds, state.shape[1], device="cuda")
        self.actions = torch.zeros(t, worlds, actions, device="cuda")
        self.rewards = torch.zeros(t, worlds, device="cuda")
        self.dones = torch.zeros(t, worlds, device="cuda")

    def iterate(self) -> tuple[float, float]:
        """One rollout and one update; returns the seconds spent on each."""
        start = clock()
        std = self.model.log_std.detach().exp()
        with torch.no_grad():
            for t in range(self.config.horizon):
                self.obs[t], self.states[t] = self.env.observe()
                mean = self.model.act(self.obs[t])
                self.actions[t] = mean + std * torch.randn_like(mean)
                self.rewards[t], self.dones[t] = self.env.step(self.actions[t])
            _, self.states[-1] = self.env.observe()
        middle = clock()
        self.model.obs_norm.update(self.obs)
        self.model.state_norm.update(self.states)
        self.ppo.update(self.obs, self.states, self.actions, self.rewards, self.dones)
        return middle - start, clock() - middle


def measure(segments: int, relief: bool, worlds: int, seconds: float, agitated: bool) -> dict:
    free = wp.get_device("cuda:0").free_memory
    start = clock()
    env = Env(segments, relief, worlds, agitated)
    trainer = Trainer(env, BODIES[segments].brains)
    trainer.iterate()
    setup = clock() - start
    trainer.iterate()

    env.saturated.zero_(), env.unstable.zero_()
    rollout = update = 0.0
    iterations = 0
    while rollout + update < seconds:
        r, u = trainer.iterate()
        rollout, update, iterations = rollout + r, update + u, iterations + 1
    decisions = iterations * trainer.config.horizon * worlds
    saturated, unstable = env.saturated.item() / decisions, env.unstable.item()

    start = clock()
    for _ in range(100):
        env.sim.step()
    physics = 100 * SUBSTEPS * worlds / (clock() - start)
    memory = free - wp.get_device("cuda:0").free_memory

    # Evaluation runs far fewer worlds, but every decision of the 60 s.
    judge = Env(segments, relief, EVALUATION_WORLDS)
    with torch.no_grad():
        for _ in range(20):
            judge.step(trainer.model.act(judge.observe()[0]))
        start = clock()
        for _ in range(200):
            judge.step(trainer.model.act(judge.observe()[0]))
        evaluation = (clock() - start) / 200 * EPISODE_DECISIONS

    rate = decisions / (rollout + update)
    return {
        "segments": segments,
        "ground": "relief" if relief else "flat",
        "agitated": agitated,
        "worlds": worlds,
        "decisions_per_second": round(rate),
        "physics_steps_per_second": round(physics),
        "learning_share": round(update / (rollout + update), 3),
        "setup_seconds": round(setup, 1),
        "evaluation_seconds": round(evaluation, 1),
        "inherited_life_seconds": round(setup + INHERITED / rate + evaluation, 1),
        "blank_life_seconds": round(setup + BLANK / rate + evaluation, 1),
        "memory_gb": round(memory / 2**30, 2),
        "saturated_share": round(saturated, 6),
        "unstable_episodes": unstable,
        "measured_seconds": round(rollout + update, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=int, nargs="+", default=list(BODIES))
    parser.add_argument("--ground", nargs="+", default=["flat", "relief"])
    parser.add_argument("--worlds", type=int, nargs="+", default=[2048])
    parser.add_argument("--seconds", type=float, default=4.0, help="measured time per case")
    parser.add_argument(
        "--agitated", action="store_true", help="switch muscles fully on or off at random"
    )
    parser.add_argument("--cold", action="store_true", help="start with an empty kernel cache")
    parser.add_argument("--output", type=Path, help="also write the results as JSON")
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING
    if args.cold:
        wp.config.kernel_cache_dir = tempfile.mkdtemp(prefix="warp-cold-")
    torch.manual_seed(0)
    results = []
    for ground in args.ground:
        for segments in args.segments:
            for worlds in args.worlds:
                case = (segments, ground == "relief", worlds, args.seconds, args.agitated)
                results.append(measure(*case))
                print(json.dumps(results[-1]), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
