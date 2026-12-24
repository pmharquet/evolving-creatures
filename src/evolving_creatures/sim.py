"""Thousands of worlds sharing one body, stepped on the GPU with MuJoCo Warp."""

from collections.abc import Callable

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

DECISION_TIME = 0.02  # 50 decisions per second
FAR_ABOVE = 1e4  # m
CAPACITY = (
    mjw.OverflowType.NEFC
    | mjw.OverflowType.BROADPHASE
    | mjw.OverflowType.NARROWPHASE
    | mjw.OverflowType.CCD
)


def share_stream() -> None:
    """Warp and PyTorch must queue work on the same CUDA stream, or they race."""
    torch.cuda.set_stream(wp.stream_to_torch("cuda:0"))


def rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate (..., 3) vectors by (..., 4) quaternions written w, x, y, z."""
    w, axis = quaternion[..., :1], quaternion[..., 1:]
    twice = 2 * torch.linalg.cross(axis, vector)
    return vector + w * twice + torch.linalg.cross(axis, twice)


class BatchSim:
    """Zero-copy PyTorch views on MuJoCo Warp state, advanced one decision at a time."""

    def __init__(
        self,
        model: mujoco.MjModel,
        worlds: int,
        contacts: int,
        constraints: int,
        own: tuple[str, ...] = (),
        before_step: Callable | None = None,
        add_contacts: Callable | None = None,
    ):
        """`own` names model fields that differ between worlds, readable in `fields`.

        `before_step` gets the simulator's data before each physics step, to add forces.
        `add_contacts` gets its model and data once it has found its own contacts.
        """
        share_stream()
        self.worlds = worlds
        self.substeps = round(DECISION_TIME / model.opt.timestep)
        self.model = mjw.put_model(model)
        self.model.opt.warn_overflow = 0  # read from `overflow` instead of printed
        self.model.callback.contactfilter = add_contacts
        self.fields = {}
        for name in own:
            shared = getattr(self.model, name)
            values = wp.array(shared.numpy().repeat(worlds, axis=0), dtype=shared.dtype)
            setattr(self.model, name, values)
            self.fields[name] = wp.to_torch(values)
        self.data = mjw.make_data(model, nworld=worlds, nconmax=contacts, njmax=constraints)

        d = self.data
        self.qpos, self.qvel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        self.act, self.ctrl = wp.to_torch(d.act), wp.to_torch(d.ctrl)
        self.warmstart = wp.to_torch(d.qacc_warmstart)
        self.muscle_force = wp.to_torch(d.actuator_force)
        self.muscle_velocity = wp.to_torch(d.actuator_velocity)
        self.muscle_length = wp.to_torch(d.actuator_length)
        self.sensors = wp.to_torch(d.sensordata)
        self.center_of_mass = wp.to_torch(d.subtree_com)[:, 1]
        self.body_position = wp.to_torch(d.xpos)
        self.body_quaternion = wp.to_torch(d.xquat)  # w, x, y, z
        self.site_position = wp.to_torch(d.site_xpos)
        self.site_quaternion = wp.to_torch(d.site_xquat)  # w, x, y, z
        self.overflow = wp.to_torch(d.overflow)

        with wp.ScopedCapture(device="cuda:0") as capture:
            for _ in range(self.substeps):
                if before_step:
                    before_step(self.data)
                mjw.step(self.model, self.data)
        self._graph = capture.graph
        self._keep = before_step, add_contacts  # the graph uses their arrays without owning them

    def take_saturated(self) -> torch.Tensor:
        """Worlds that ran out of contacts or constraints since the last call."""
        saturated = (self.overflow & int(CAPACITY)) != 0
        self.overflow.zero_()  # MuJoCo Warp only ever raises these flags
        return saturated

    def step(self) -> None:
        wp.capture_launch(self._graph)

    def reset(self, mask: torch.Tensor, qpos: torch.Tensor) -> None:
        """Restart the worlds selected by `mask` from `qpos`, at rest.

        What is computed from the pose, like the position of each segment, only follows at
        the next step.
        """
        row = mask[:, None]
        self.qpos.copy_(torch.where(row, qpos, self.qpos))
        for tensor in (self.qvel, self.act, self.warmstart):
            tensor.masked_fill_(row, 0.0)
        # Forces added before that step must not see the previous life.
        self.body_position.masked_fill_(row[..., None], FAR_ABOVE)
