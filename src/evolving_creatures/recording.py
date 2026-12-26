"""Motion files: what the viewer plays back, and all it ever reads.

A `.replay` file holds one run, little-endian:

    8 bytes   magic, "EVOPLAY3"
    4 bytes   length of the header (u32)
    header    JSON: genome, course, frame rate, gap, bones, muscles, eyes, score
    ground    f32 values, only when the header has a course:
                  height of each cell, row by row
                  water level of each column
    frames    f32 values, one block per decision:
                  x y z, then quaternion w x y z, for each block
                  activation of each muscle
                  energy left, in joules
                  x y z of the center of mass
                  distance seen by each ray, then 1 if it met water or 0, for each eye

Poses are exactly those the simulator reported, not resampled, so the frame rate is the
decision rate. Axes are the simulator's: x forward, y left, z up. Blocks, muscles and eyes
follow the genome's order; a block's pose is that of its joint, with its length along x.
"""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .anatomy import GAP, bones, eye_rays, outward, path, surface
from .course import BEHIND, BLOCK, CELL, COLUMNS, CORRIDOR, ROWS, Course
from .eyes import RAYS
from .genome import Eye, Genome

MAGIC = b"EVOPLAY3"
FRAME_RATE = 50


def frame_size(genome: Genome) -> int:
    eyes = len(genome.having(Eye))
    return 7 * len(genome.blocks) + len(genome.muscles) + 1 + 3 + 2 * RAYS * eyes


class Recorder:
    """Keeps every frame of every world until one run is chosen."""

    def __init__(self, env, decisions: int):
        self.env = env
        # MuJoCo lists bodies depth first, the genome in any order: match them by name.
        model, genome = env.model, env.genome
        bodies = [model.body(b.id).id for b in genome.blocks]
        muscles = [model.actuator(m.id).id for m in genome.muscles]
        self.bodies = torch.tensor(bodies, device="cuda")
        self.muscles = torch.tensor(muscles, device="cuda")
        size = frame_size(genome)
        self.frames = torch.zeros(decisions, env.worlds, size, device="cuda")

    def capture(self, t: int) -> None:
        env, s = self.env, self.env.sim
        places = s.body_position[:, self.bodies] + env.origin[:, None]
        poses = torch.cat([places, s.body_quaternion[:, self.bodies]], dim=2).flatten(1)
        rest = [s.act[:, self.muscles], env.energy[:, None], s.center_of_mass + env.origin]
        if env.genome.having(Eye):
            rest.append(torch.cat(env.look(), dim=2).flatten(1))
        self.frames[t] = torch.cat([poses, *rest], dim=1)


@dataclass(frozen=True)
class Replay:
    header: dict
    frames: np.ndarray  # (frame, value) float32
    heights: np.ndarray | None = None  # (row, column) of the course, if any
    water: np.ndarray | None = None  # surface level by column

    def save(self, path: str | Path) -> None:
        header = json.dumps(self.header).encode()
        ground = [] if self.heights is None else [self.heights, self.water]
        blocks = [part.astype("<f4").tobytes() for part in (*ground, self.frames)]
        # The viewer watches the folder: a file must never be there half written.
        path = Path(path)
        part = path.with_name(path.name + ".part")
        part.write_bytes(b"".join([MAGIC, struct.pack("<I", len(header)), header, *blocks]))
        part.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Replay":
        raw = Path(path).read_bytes()
        if raw[:8] != MAGIC:
            raise ValueError(f"{path} is not a replay")
        start = 12 + struct.unpack("<I", raw[8:12])[0]
        header = json.loads(raw[12:start])
        genome = Genome.from_json(json.dumps(header["genome"]))
        values, course = np.frombuffer(raw[start:], "<f4"), header["course"]
        heights = water = None
        if course:
            rows, columns = course["rows"], course["columns"]
            heights, water, values = np.split(values, [rows * columns, (rows + 1) * columns])
            heights = heights.reshape(rows, columns)
        return cls(header, values.reshape(-1, frame_size(genome)), heights, water)


def make_replay(
    genome: Genome, frames: np.ndarray, seed: int, score: dict, course: Course | None = None
) -> Replay:
    order = {b.id: i for i, b in enumerate(genome.blocks)}

    def point(block: str, position) -> dict:
        return {"block": order[block], "position": [round(float(v), 7) for v in position]}

    # Resolved here so that the viewer never has to know how bodies are built.
    eyes = [
        point(eye.block, surface(genome.blocks[order[eye.block]], eye.at))
        | {"outward": outward(eye.at).tolist(), "rays": eye_rays(eye).tolist()}
        for eye in genome.having(Eye)
    ]
    place = course and {
        "seed": course.seed,
        "rows": ROWS,
        "columns": COLUMNS,
        "cell": CELL,
        "corner": [-BEHIND, -(ROWS - 1) / 2 * CELL],
        "corridor": CORRIDOR,
        "block": BLOCK,
        "kinds": course.kinds,
        "difficulties": course.difficulties,
    }
    header = {
        "genome": json.loads(genome.to_json()),
        "seed": seed,
        "course": place,
        "frame_rate": FRAME_RATE,
        "mass": genome.mass,
        "energy": genome.energy,
        "gap": GAP,  # m between a joint and the block it holds
        "bones": [[point(block, start), point(block, end)] for block, start, end in bones(genome)],
        "muscles": [[point(*stop) for stop in path(genome, m)] for m in genome.muscles],
        "eyes": eyes,  # with directions in the frame of their block
        "score": score,
    }
    if course is None:
        return Replay(header, frames)
    return Replay(header, frames, course.heights, course.water)
