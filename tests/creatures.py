"""Bodies shared by the tests."""

from pathlib import Path

from evolving_creatures.genome import Balance, Block, Eye, Genome, Joint, Muscle, Touch

# Surely able to walk: when it does not learn, learning is at fault. Evolution never sees it.
QUADRUPED = Genome.load(Path(__file__).parent.parent / "creatures" / "quadruped.json")

SIMPLE = Genome(
    "simple",
    (
        Block("a", (0.35, 0.12, 0.1)),
        Block("b", (0.3, 0.1, 0.08), "a", Joint((1, 0, 0), (1, 0, 0.6), (0, 1, 0), 0, -60, 60, 3)),
    ),
    (Muscle("flex", "b", 0.7, 0.7, 90, 250.0), Muscle("extend", "b", 0.7, 0.7, -90, 250.0)),
)

# Different sizes, joints in several directions, blocks and muscles out of tree order.
BRANCHED = Genome(
    "branched",
    (
        Block("trunk", (0.5, 0.2, 0.12)),
        Block("left", (0.3, 0.08, 0.06), "trunk", Joint((-0.6, 1, 0), (0, 1, -0.3), (1, 0, 0))),
        Block("right", (0.25, 0.1, 0.08), "trunk", Joint((0.6, -1, 0), (0, -1, -0.3), (1, 0, 0))),
        Block("foot", (0.2, 0.06, 0.08), "left", Joint((1, 0, 0), (1, 0.2, 0.5), (0, 1, 0))),
    ),
    (
        Muscle("m2", "foot", 0.6, 0.7, 90, 60.0),
        Muscle("m1", "right", 0.5, 0.6, 90, 200.0),
        Muscle("m3", "left", 0.5, 0.6, -90, 120.0),
    ),
    (
        Eye("eye", "trunk", (1, 0.2, 0.4)),
        Balance("balance", "trunk"),
        Touch("touch", "foot"),
    ),
    heading=30.0,
)
