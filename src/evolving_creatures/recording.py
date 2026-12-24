"""Motion files: what the viewer plays back, and all it ever reads.

A `.replay` file holds one run, little-endian:

    8 bytes   magic, "EVOPLAY2"
    4 bytes   length of the header (u32)
    header    JSON: genome, course, frame rate, anchors, rooms, score
    ground    f32 values, only when the header has a course:
                  height of each cell, row by row
                  water level of each column
    frames    f32 values, one block per decision:
                  x y z, then quaternion w x y z, for each segment
                  activation of each muscle
                  energy left, in joules
                  x y z of the center of mass
                  distance seen by each ray, then 1 if it met water or 0, for each eye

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

from .body import eye_rays, locate
from .course import BEHIND, BLOCK, CELL, COLUMNS, CORRIDOR, ROWS, Course
from .eyes import RAYS
from .genome import Eye, Genome

MAGIC = b"EVOPLAY2"
FRAME_RATE = 50


def frame_size(genome: Genome) -> int:
    eyes = len(genome.having(Eye))
    return 7 * len(genome.segments) + len(genome.muscles) + 1 + 3 + 2 * RAYS * eyes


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
        Path(path).write_bytes(b"".join([MAGIC, struct.pack("<I", len(header)), header, *blocks]))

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
    order = {s.id: i for i, s in enumerate(genome.segments)}

    def anchor(end) -> dict:
        point = locate(genome.segments[order[end.segment]], end)
        return {"segment": order[end.segment], "position": list(point)}

    # Resolved here so that the viewer never has to know how bodies are built.
    anchors = {organ.id: [anchor(end) for end in organ.ends] for organ in genome.organs}
    eyes = {eye.id: eye_rays(eye).tolist() for eye in genome.having(Eye)}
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
    # Lengths, in meters, of the slices that organs fill inside their segment.
    homes = [(o, genome.segments[order[o.on.segment]]) for o in genome.organs if o.inside]
    rooms = {organ.id: home.length * home.share(organ) for organ, home in homes}
    header = {
        "genome": json.loads(genome.to_json()),
        "seed": seed,
        "course": place,
        "frame_rate": FRAME_RATE,
        "mass": genome.mass,
        "energy": genome.energy,
        "anchors": anchors,
        "rays": eyes,  # directions, in the frame of the segment that carries the eye
        "rooms": rooms,
        "score": score,
    }
    if course is None:
        return Replay(header, frames)
    return Replay(header, frames, course.heights, course.water)
