"""The genome: a tree of segments carrying organs, stored as JSON.

It is enough to rebuild the body, the network's inputs and outputs, and its size. Every
segment and organ keeps its id from parent to child, so that brain weights can follow it.

Each segment is a capsule along its own x axis, starting at its joint. Directions and joint
axes are written in the parent's frame; angles are in degrees.
"""

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_SEGMENTS = 12
MAX_MUSCLES = 24
MAX_BRAINS = 8
MAX_EYES = 4
MAX_MASS = 30.0

DENSITY = 0.5 / (math.pi * 0.05**2 * (0.4 + 4 / 3 * 0.05))  # the ancestor's segments weigh 0.5 kg
SEGMENT_POWER = 0.2
START_ENERGY = 500.0

Vector = tuple[float, float, float]


class InvalidGenome(ValueError):
    """The genome does not describe a creature that V1 accepts."""


@dataclass(frozen=True)
class Joint:
    """A hinge with a passive spring that pulls back to the rest direction."""

    axis: Vector
    direction: Vector = (1.0, 0.0, 0.0)  # of the child at rest
    at: float = 1.0  # along the parent, from 0 to 1
    min: float = -60.0
    max: float = 60.0
    spring: float = 2.0  # N·m/rad


@dataclass(frozen=True)
class Segment:
    id: str
    length: float
    radius: float
    parent: str | None = None
    joint: Joint | None = None

    @property
    def mass(self) -> float:
        return DENSITY * math.pi * self.radius**2 * (self.length + 4 / 3 * self.radius)

    def share(self, organ: "Organ") -> float:
        """Share of the segment's length that an organ takes inside it."""
        return organ.volume / (math.pi * self.radius**2 * self.length)


@dataclass(frozen=True)
class Attachment:
    """A point of a segment, on its skin or on its bone."""

    segment: str
    at: float  # along the segment, from 0 to 1
    side: float | None = 0.0  # around the segment: 0 is up, 90 is left, None is inside


@dataclass(frozen=True)
class Muscle:
    """Pulls between two points on the skin of two segments. It cannot push."""

    volume = 0.0
    inside = False
    id: str
    start: Attachment
    end: Attachment
    force: float  # N, at full activation
    type: str = field(default="muscle", init=False)

    @property
    def ends(self) -> tuple[Attachment, ...]:
        return (self.start, self.end)

    @property
    def mass(self) -> float:
        return 0.001 * self.force

    @property
    def power(self) -> float:
        return 0.1


@dataclass(frozen=True)
class _Inner:
    """An organ housed in a segment, where it takes the room its weight in flesh would."""

    id: str
    on: Attachment
    inside = True

    @property
    def ends(self) -> tuple[Attachment, ...]:
        return (self.on,)

    @property
    def volume(self) -> float:
        return self.mass / DENSITY


@dataclass(frozen=True)
class _Outer:
    """An organ on the skin of a segment."""

    id: str
    on: Attachment
    volume = 0.0
    inside = False

    @property
    def ends(self) -> tuple[Attachment, ...]:
        return (self.on,)


@dataclass(frozen=True)
class Brain(_Inner):
    """32 more neurons in each hidden layer."""

    type: str = field(default="brain", init=False)
    mass: float = field(default=0.1, init=False)
    power: float = field(default=0.5, init=False)


@dataclass(frozen=True)
class Reserve(_Inner):
    """500 J more."""

    type: str = field(default="reserve", init=False)
    mass: float = field(default=0.3, init=False)
    power: float = field(default=0.0, init=False)


@dataclass(frozen=True)
class Eye(_Inner):
    """A fan of 8 rays, 5 m long, that tells how far things are and whether they are water."""

    aim: float = 0.0  # degrees; 0 looks away from the segment, 90 along it
    inside = False  # it takes room there, but opens on the skin
    type: str = field(default="eye", init=False)
    mass: float = field(default=0.05, init=False)
    power: float = field(default=0.5, init=False)


@dataclass(frozen=True)
class Ear(_Inner):
    """Balance: which way is up, rotation and acceleration."""

    type: str = field(default="ear", init=False)
    mass: float = field(default=0.03, init=False)
    power: float = field(default=0.1, init=False)


@dataclass(frozen=True)
class Skin(_Outer):
    """Feels how hard its segment is pressed, wherever the contact is."""

    type: str = field(default="skin", init=False)
    mass: float = field(default=0.02, init=False)
    power: float = field(default=0.05, init=False)


@dataclass(frozen=True)
class Memory(_Inner):
    """A small recurrent network that carries 16 values from one decision to the next."""

    type: str = field(default="memory", init=False)
    mass: float = field(default=0.1, init=False)
    power: float = field(default=0.5, init=False)


@dataclass(frozen=True)
class Fin(_Outer):
    """More grip in water."""

    type: str = field(default="fin", init=False)
    mass: float = field(default=0.05, init=False)
    power: float = field(default=0.0, init=False)


@dataclass(frozen=True)
class Float(_Inner):
    """More lift in water, like the bladder of a fish."""

    type: str = field(default="float", init=False)
    mass: float = field(default=0.05, init=False)
    power: float = field(default=0.0, init=False)


Organ = Muscle | Brain | Reserve | Eye | Ear | Skin | Memory | Fin | Float
ORGANS = {kind.type: kind for kind in Organ.__args__}


@dataclass(frozen=True)
class Genome:
    id: str
    segments: tuple[Segment, ...]  # parents always come before their children
    organs: tuple[Organ, ...] = ()
    parent: str | None = None
    generation: int = 0
    heading: float = 0.0  # direction the root segment faces at birth; 0 is forward, 90 is left

    def __post_init__(self) -> None:
        self._check()

    @property
    def muscles(self) -> tuple[Muscle, ...]:
        return tuple(o for o in self.organs if isinstance(o, Muscle))

    @property
    def brains(self) -> tuple[Brain, ...]:
        return self.having(Brain)

    def having(self, kind: type) -> tuple:
        """Organs of one kind."""
        return tuple(o for o in self.organs if isinstance(o, kind))

    @property
    def energy(self) -> float:
        """Joules at the start of a life."""
        return START_ENERGY * (1 + sum(isinstance(o, Reserve) for o in self.organs))

    @property
    def power(self) -> float:
        """Watts spent at rest."""
        return SEGMENT_POWER * len(self.segments) + sum(o.power for o in self.organs)

    @property
    def mass(self) -> float:
        return sum(part.mass for part in (*self.segments, *self.organs))

    def _check(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise InvalidGenome(f"{self.id}: {message}")

        ids = Counter(part.id for part in (*self.segments, *self.organs))
        require(all(n == 1 for n in ids.values()), "two parts share an id")
        known: set[str] = set()
        for s in self.segments:
            require(s.length > 0 and s.radius > 0, f"{s.id} has no volume")
            if not known:
                require(s.parent is None and s.joint is None, "the first segment must be the root")
            else:
                require(s.parent in known, f"{s.id} must come after its parent")
                require(s.joint is not None, f"{s.id} has no joint")
                require(any(s.joint.axis) and any(s.joint.direction), f"{s.id}: null vector")
                require(s.joint.min < s.joint.max, f"{s.id} cannot move")
                require(0 <= s.joint.at <= 1, f"{s.id} is attached outside its parent")
                require(s.joint.spring >= 0, f"{s.id} has a negative spring")
            known.add(s.id)
        for organ in self.organs:
            for end in organ.ends:
                require(end.segment in known, f"{organ.id} is attached to nothing")
                require(0 <= end.at <= 1, f"{organ.id} is attached outside its segment")
                inside = "inside" if organ.inside else "on the skin of"
                require((end.side is None) == organ.inside, f"{organ.id} must be {inside} it")
            if isinstance(organ, Muscle):
                require(organ.start.segment != organ.end.segment, f"{organ.id} crosses no joint")
                require(organ.force > 0, f"{organ.id} has no force")
        require(1 <= len(self.segments) <= MAX_SEGMENTS, "wrong number of segments")
        require(len(self.muscles) <= MAX_MUSCLES, "too many muscles")
        require(len(self.brains) <= MAX_BRAINS, "too many brains")
        require(len(self.having(Eye)) <= MAX_EYES, "too many eyes")
        require(len(self.having(Memory)) <= 1, "one memory is enough")
        require(self.mass <= MAX_MASS, "too heavy")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Genome":
        raw = json.loads(text)
        try:
            segments = tuple(_segment(s) for s in raw.pop("segments"))
            organs = tuple(_organ(o) for o in raw.pop("organs", ()))
            return cls(segments=segments, organs=organs, **raw)
        except (KeyError, TypeError) as error:
            raise InvalidGenome(f"malformed genome: {error}") from error

    @classmethod
    def load(cls, path: str | Path) -> "Genome":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _segment(raw: dict) -> Segment:
    joint = raw.pop("joint", None)
    if joint is not None:
        for key in ("axis", "direction"):
            if key in joint:
                joint[key] = tuple(joint[key])
        joint = Joint(**joint)
    return Segment(joint=joint, **raw)


def _organ(raw: dict) -> Organ:
    kind = raw.pop("type")
    if kind not in ORGANS:
        raise InvalidGenome(f"unknown organ: {kind}")
    for computed in ("mass", "power"):
        raw.pop(computed, None)
    for key in ("start", "end", "on"):
        if key in raw:
            raw[key] = Attachment(**raw[key])
    return ORGANS[kind](**raw)
