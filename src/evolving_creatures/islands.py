"""Islands: separate populations, each on its own ground.

Creatures breed where they were born, so lineages drift apart by themselves. Now and then a
parent comes from another island.
"""

import numpy as np

from .archive import Archive, Creature

ISLANDS = {  # blocks of their courses
    "plain": ("flat",),
    "hills": ("rough", "up", "down"),
    "stairs": ("steps",),
    "lakes": ("pool",),
}
POPULATION = 64  # over all islands
MIGRATION = 1 / 32  # share of children whose parent comes from another island
TOURNAMENT = 4


class Archipelago:
    """Decides who breeds, and who gives up their place."""

    def __init__(self, archive: Archive, islands: tuple[str, ...]):
        self.archive, self.islands = archive, islands

    def living(self) -> dict[str, list[Creature]]:
        """Inhabitants of each island, oldest first."""
        found: dict[str, list[Creature]] = {island: [] for island in self.islands}
        for creature in self.archive.population():
            found[creature.island].append(creature)
        return found

    def choose_parent(self, island: str, rng: np.random.Generator) -> Creature:
        """The best of a few inhabitants drawn at random. An empty island gets settled."""
        living = self.living()
        members = living.pop(island)
        abroad = [creature for others in living.values() for creature in others]
        if abroad and (not members or rng.random() < MIGRATION):
            members = abroad
        drawn = rng.choice(len(members), size=min(TOURNAMENT, len(members)), replace=False)
        return max((members[k] for k in drawn), key=lambda c: c.score)

    def make_room(self) -> None:
        """Retire the oldest of every crowded island, however good they are."""
        places = POPULATION // len(self.islands)
        for members in self.living().values():
            self.archive.retire([c.number for c in members[: max(0, len(members) - places)]])
