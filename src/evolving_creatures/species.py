"""Species: groups of creatures built alike, each with its own places in the population.

Without separate places, the first good lineage would replace all the others.
"""

import statistics
from collections import Counter
from collections.abc import Sequence

import numpy as np

from .archive import Archive, Creature, Species
from .genome import Genome

POPULATION = 64
MAX_SPECIES = 5
VIABLE = 0.5  # share of the median score below which a creature cannot found a species
FAR = 6.0  # structural distance to the founder from which a creature is of another species
PATIENCE = 15  # generations without progress before a species loses its places
TOURNAMENT = 4


def structure(genome: Genome) -> Counter:
    """What counts when comparing bodies: parts and limbs, not sizes or positions."""
    parents = {s.parent for s in genome.segments}
    parts = Counter({"segment": len(genome.segments)})
    parts["limb"] = sum(s.id not in parents for s in genome.segments)
    for organ in genome.organs:
        parts[organ.type] += 0.5
    return parts


def difference(a: Genome, b: Genome) -> float:
    """One per segment or limb end, half per organ. A new limb with its muscle counts 1.5 to 2.5."""
    first, second = structure(a), structure(b)
    return sum(abs(first[key] - second[key]) for key in first | second)


class Ecosystem:
    """Decides who breeds, who gets a place, and who gives it up."""

    def __init__(self, archive: Archive):
        self.archive = archive

    def living(self) -> dict[int, list[Creature]]:
        """Members of each species that still has places, oldest first."""
        members: dict[int, list[Creature]] = {
            s.id: [] for s in self.archive.species() if s.ended is None
        }
        for creature in self.archive.population():
            members[creature.species].append(creature)
        return {species: found for species, found in members.items() if found}

    def quota(self) -> int:
        return POPULATION // max(1, len(self.living()))

    def choose_parent(self, turn: int, rng: np.random.Generator) -> Creature:
        """Species breed in turn; within one, the best of a few drawn at random wins."""
        groups = list(self.living().values())
        members = groups[turn % len(groups)]
        drawn = rng.choice(len(members), size=min(TOURNAMENT, len(members)), replace=False)
        return max((members[k] for k in drawn), key=lambda c: c.score)

    def place(self, genome: Genome, score: float, generation: int) -> int | None:
        """The species a scored child joins, creating it if needed; None if it gets no place."""
        founders = {
            s.id: self.archive.creatures("id = ?", s.founder)[0].genome
            for s in self.archive.species()
            if s.ended is None
        }
        distances = {s: difference(genome, founder) for s, founder in founders.items()}
        nearest = min(distances, key=distances.get, default=None)
        if nearest is not None and distances[nearest] < FAR:
            return nearest
        population = [c.score for c in self.archive.population()]
        if population and score < VIABLE * statistics.median(population):
            return None
        if len(founders) >= MAX_SPECIES:
            living = self.living()
            best = {s: max(c.score for c in members) for s, members in living.items()}
            weakest = min(best, key=best.get)
            if score <= best[weakest]:
                return None
            self.archive.end(weakest, generation)
        number = len(self.archive.species()) + 1
        self.archive.found(Species(number, genome.id, generation, None))
        return number

    def make_room(self) -> None:
        """Retire the oldest of every species that exceeds its quota, however good they are."""
        quota = self.quota()
        for members in self.living().values():
            self.archive.retire([c.number for c in members[: max(0, len(members) - quota)]])

    def end_stagnant(self, generation: int) -> list[int]:
        """Species without a better score for `PATIENCE` generations; the best one is spared."""
        living = self.living()
        records = {s: self._last_record(self.archive.creatures("species = ?", s)) for s in living}
        champion = max(living, key=lambda s: max(c.score for c in living[s]))
        ended = [
            s for s, since in records.items() if generation - since >= PATIENCE and s != champion
        ]
        for species in ended:
            self.archive.end(species, generation)
        return ended

    @staticmethod
    def _last_record(members: Sequence[Creature]) -> int:
        """Generation of the best score this species ever reached."""
        return max(members, key=lambda c: c.score).genome.generation
