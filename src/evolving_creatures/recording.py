"""Motion files: what the viewer plays back, and all it ever reads.

A `.replay` file holds one run, little-endian:

    8 bytes   magic, "EVOPLAY1"
    4 bytes   length of the header (u32)
    header    JSON: genome, course seed, frame rate, anchors, rooms, score
    frames    f32 values, one block per decision:
                  x y z, then quaternion w x y z, for each segment
                  activation of each muscle
                  energy left, in joules
                  x y z of the center of mass

Poses are exactly those the simulator reported, not resampled, so the frame rate is the
decision rate. Axes are the simulator's: x forward, y left, z up. Segments and muscles follow
the genome's order; a segment's pose is that of its joint end, with its length along x.
"""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .body import locate
from .genome import Genome

MAGIC = b"EVOPLAY1"
FRAME_RATE = 50


def frame_size(genome: Genome) -> int:
    return 7 * len(genome.segments) + len(genome.muscles) + 1 + 3


class Recorder:
    """Keeps every frame of every world until one run is chosen."""

    def __init__(self, env, decisions: int):
        self.env = env
        # MuJoCo lists bodies depth first, the genome in any order: match them by name.
        model, genome = env.model, env.genome
        self.bodies = [model.body(s.id).id for s in genome.segments]
        self.muscles = [model.actuator(m.id).id for m in genome.muscles]
        size = frame_size(genome)
        self.frames = torch.zeros(decisions, env.worlds, size, device="cuda")

    def capture(self, t: int) -> None:
        s = self.env.sim
        poses = torch.cat(
            [s.body_position[:, self.bodies], s.body_quaternion[:, self.bodies]], dim=2
        ).flatten(1)
        rest = [s.act[:, self.muscles], self.env.energy[:, None], s.center_of_mass]
        self.frames[t] = torch.cat([poses, *rest], dim=1)


@dataclass(frozen=True)
class Replay:
    header: dict
    frames: np.ndarray  # (frame, value) float32

    def save(self, path: str | Path) -> None:
        header = json.dumps(self.header).encode()
        Path(path).write_bytes(
            MAGIC + struct.pack("<I", len(header)) + header + self.frames.astype("<f4").tobytes()
        )

    @classmethod
    def load(cls, path: str | Path) -> "Replay":
        raw = Path(path).read_bytes()
        if raw[:8] != MAGIC:
            raise ValueError(f"{path} is not a replay")
        start = 12 + struct.unpack("<I", raw[8:12])[0]
        header = json.loads(raw[12:start])
        genome = Genome.from_json(json.dumps(header["genome"]))
        return cls(header, np.frombuffer(raw[start:], "<f4").reshape(-1, frame_size(genome)))


def make_replay(genome: Genome, frames: np.ndarray, seed: int, score: dict) -> Replay:
    order = {s.id: i for i, s in enumerate(genome.segments)}

    def anchor(end) -> dict:
        point = locate(genome.segments[order[end.segment]], end)
        return {"segment": order[end.segment], "position": list(point)}

    # Resolved here so that the viewer never has to know how bodies are built.
    anchors = {organ.id: [anchor(end) for end in organ.ends] for organ in genome.organs}
    # Lengths, in meters, of the slices that organs fill inside their segment.
    homes = [(o, genome.segments[order[o.on.segment]]) for o in genome.organs if o.volume]
    rooms = {organ.id: home.length * home.share(organ) for organ, home in homes}
    header = {
        "genome": json.loads(genome.to_json()),
        "course_seed": seed,
        "frame_rate": FRAME_RATE,
        "mass": genome.mass,
        "energy": genome.energy,
        "anchors": anchors,
        "rooms": rooms,
        "score": score,
    }
    return Replay(header, frames)
