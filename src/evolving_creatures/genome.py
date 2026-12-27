"""The genome: a tree of blocks, the muscles that move them and what they sense, as JSON.

It is enough to rebuild the body and the network's inputs and outputs. Every part keeps its id
from parent to child, so that brain weights can follow it.

A block lies along its own x axis, from the joint that holds it: its size is its length, width
and height. Directions are written in the frame of the block that carries the part; angles are
in degrees. Places on a block go from -1 to 1 along each of its three sizes.
"""

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_BLOCKS = 12
MAX_MUSCLES = 24
MAX_EYES = 4
MAX_MASS = 60.0

DENSITY = 200.0  # kg/m3; blocks take more room than the flesh they stand for
MUSCLE_MASS = 0.0005  # kg per newton
BLOCK_POWER = 0.2  # W
# J that any creature can store. This is a quarter of a gram of fat: it takes no room and weighs
# nothing. When it grew with weight, muscles were kept as batteries, up to 23 kg out of 27, and no
# body had room left for one more limb.
RESERVE = 10_000.0

Vector = tuple[float, float, float]


class InvalidGenome(ValueError):
    """The genome does not describe a creature that V1 accepts."""


@dataclass(frozen=True)
class Joint:
    """A hinge on the surface of the parent, with a spring that pulls back to rest."""

    at: Vector  # on the parent's surface: at least one coordinate is -1 or 1
    direction: Vector  # of the block at rest
    axis: Vector
    roll: float = 0.0  # of the block around its own length
    min: float = -45.0
    max: float = 45.0
    spring: float = 4.0  # N·m/rad


@dataclass(frozen=True)
class Block:
    id: str
    size: Vector  # length, width, height, in meters
    parent: str | None = None
    joint: Joint | None = None
    power = BLOCK_POWER

    @property
    def mass(self) -> float:
        """Of its flesh alone, without muscles."""
        return DENSITY * math.prod(self.size)


@dataclass(frozen=True)
class Muscle:
    """Runs from bone to bone over the joint that holds a block. It pulls and cannot push."""

    id: str
    block: str
    start: float  # along the parent's bone, from the joint (0) to the far end (1)
    end: float  # along the block's bone, likewise
    side: float  # around the block's bone: 0 is its left, 90 its top
    force: float  # N, at full activation
    twin: str | None = None  # the muscle it was copied from, whose commands it starts with
    power = 0.1

    @property
    def mass(self) -> float:
        return MUSCLE_MASS * self.force


@dataclass(frozen=True)
class Eye:
    """A fan of 8 rays, 5 m long, that tells how far things are and whether they are water.

    It looks straight away from the surface it is on.
    """

    id: str
    block: str
    at: Vector
    turn: float = 0.0  # of the fan around the way it looks; at 0 it opens along the block
    power = 0.5
    type: str = field(default="eye", init=False)


@dataclass(frozen=True)
class Balance:
    """Tells which way is up and which way is ahead, how the block turns and what shakes it.

    Without a compass even strong gaits end in circles, as people do with their eyes closed.
    """

    id: str
    block: str
    power = 0.1
    type: str = field(default="balance", init=False)


@dataclass(frozen=True)
class Touch:
    """Tells how hard its block is pressed, wherever the contact is."""

    id: str
    block: str
    power = 0.05
    type: str = field(default="touch", init=False)


Sense = Eye | Balance | Touch
SENSES = {kind.type: kind for kind in Sense.__args__}


@dataclass(frozen=True)
class Genome:
    id: str
    blocks: tuple[Block, ...]  # parents always come before their children
    muscles: tuple[Muscle, ...] = ()
    senses: tuple[Sense, ...] = ()
    parent: str | None = None
    generation: int = 0
    heading: float = 0.0  # direction the first block faces at birth; 0 is forward, 90 is left

    def __post_init__(self) -> None:
        self._check()

    def having(self, kind: type) -> tuple:
        """Senses of one kind."""
        return tuple(s for s in self.senses if isinstance(s, kind))

    def weight(self, block: Block) -> float:
        """Of the flesh, and of half of each muscle that ends there."""
        ends = [m for m in self.muscles if m.block == block.id]
        ends += [m for b in self.blocks if b.parent == block.id for m in self.muscles_of(b)]
        return block.mass + sum(m.mass for m in ends) / 2

    def muscles_of(self, block: Block) -> tuple[Muscle, ...]:
        """Those that move this block."""
        return tuple(m for m in self.muscles if m.block == block.id)

    @property
    def mass(self) -> float:
        return sum(part.mass for part in (*self.blocks, *self.muscles))

    @property
    def power(self) -> float:
        """Watts spent at rest."""
        return sum(part.power for part in (*self.blocks, *self.muscles, *self.senses))

    def _check(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise InvalidGenome(f"{self.id}: {message}")

        ids = Counter(part.id for part in (*self.blocks, *self.muscles, *self.senses))
        require(all(n == 1 for n in ids.values()), "two parts share an id")
        known: set[str] = set()
        for block in self.blocks:
            require(min(block.size) > 0, f"{block.id} has no volume")
            if not known:
                require(block.parent is None and block.joint is None, "the first block is the root")
            else:
                joint = block.joint
                require(block.parent in known, f"{block.id} must come after its parent")
                require(joint is not None, f"{block.id} has no joint")
                require(on_surface(joint.at), f"{block.id} is not on the surface of its parent")
                require(any(joint.axis) and any(joint.direction), f"{block.id}: null vector")
                require(joint.min < joint.max, f"{block.id} cannot move")
                require(joint.spring >= 0, f"{block.id} has a negative spring")
            known.add(block.id)
        for part in (*self.muscles, *self.senses):
            require(part.block in known, f"{part.id} is attached to nothing")
        for muscle in self.muscles:
            require(muscle.block != self.blocks[0].id, f"{muscle.id} crosses no joint")
            require(0 <= muscle.start <= 1 and 0 <= muscle.end <= 1, f"{muscle.id} is off its bone")
            require(muscle.force > 0, f"{muscle.id} has no force")
        for eye in self.having(Eye):
            require(on_surface(eye.at), f"{eye.id} is not on the surface of its block")
        require(1 <= len(self.blocks) <= MAX_BLOCKS, "wrong number of blocks")
        require(len(self.muscles) <= MAX_MUSCLES, "too many muscles")
        require(len(self.having(Eye)) <= MAX_EYES, "too many eyes")
        for kind in (Balance, Touch):
            homes = Counter(s.block for s in self.having(kind))
            require(all(n == 1 for n in homes.values()), f"two {kind.type} senses in one block")
        require(self.mass <= MAX_MASS, "too heavy")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Genome":
        raw = json.loads(text)
        try:
            blocks = tuple(_block(b) for b in raw.pop("blocks"))
            muscles = tuple(Muscle(**m) for m in raw.pop("muscles", ()))
            senses = tuple(_sense(s) for s in raw.pop("senses", ()))
            return cls(blocks=blocks, muscles=muscles, senses=senses, **raw)
        except (KeyError, TypeError) as error:
            raise InvalidGenome(f"malformed genome: {error}") from error

    @classmethod
    def load(cls, path: str | Path) -> "Genome":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def on_surface(at: Vector) -> bool:
    return abs(max(abs(v) for v in at) - 1) < 1e-6


def _block(raw: dict) -> Block:
    joint = raw.pop("joint", None)
    if joint is not None:
        joint = Joint(**{k: tuple(v) if isinstance(v, list) else v for k, v in joint.items()})
    return Block(size=tuple(raw.pop("size")), joint=joint, **raw)


def _sense(raw: dict) -> Sense:
    kind = raw.pop("type")
    if kind not in SENSES:
        raise InvalidGenome(f"unknown sense: {kind}")
    if "at" in raw:
        raw["at"] = tuple(raw["at"])
    return SENSES[kind](**raw)
