"""Bodies shared by the tests."""

from pathlib import Path

from evolving_creatures.genome import (
    Attachment,
    Brain,
    Genome,
    Joint,
    Muscle,
    Reserve,
    Segment,
)

ANCESTOR = Genome.load(Path(__file__).parent.parent / "creatures" / "ancestor.json")

# Different lengths, joints in several directions, segments and muscles out of tree order.
BRANCHED = Genome(
    "branched",
    (
        Segment("trunk", 0.5, 0.05),
        Segment("left", 0.3, 0.03, "trunk", Joint((1, 0, 0), (0, 1, -0.5), at=0.2)),
        Segment("right", 0.25, 0.04, "trunk", Joint((1, 0, 0), (0, -1, -0.5), at=0.8)),
        Segment("foot", 0.2, 0.03, "left", Joint((0, 1, 0), (0.3, 0, -1))),
    ),
    (
        Muscle("m2", Attachment("left", 0.5, 180), Attachment("foot", 0.5, 90), 60.0),
        Reserve("r", Attachment("trunk", 0.5, None)),
        Muscle("m1", Attachment("trunk", 0.8, 0), Attachment("right", 0.6, 0), 120.0),
        Brain("b", Attachment("trunk", 0.1, None)),
    ),
    heading=30.0,
)
