"""The archive: every creature ever tried, in one SQLite file, with brains and replays beside it.

Nothing is ever deleted: a creature removed from the population stays here. The database is
written after each creature, so a run can stop at any moment and resume.
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .brain import Brain
from .genome import Genome

SCHEMA = """
CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS species (
    id INTEGER PRIMARY KEY,
    founder TEXT NOT NULL,
    born INTEGER NOT NULL,          -- generation
    ended INTEGER                   -- generation, when it lost its places
);
CREATE TABLE IF NOT EXISTS creatures (
    number INTEGER PRIMARY KEY,     -- order of birth, so also the age
    id TEXT NOT NULL UNIQUE,
    parent TEXT,
    generation INTEGER NOT NULL,
    species INTEGER,                -- empty when the creature was rejected
    alive INTEGER NOT NULL,         -- still in the population
    score REAL,                     -- median distance, in meters
    mutations TEXT NOT NULL,        -- JSON list
    genome TEXT NOT NULL,           -- JSON
    details TEXT NOT NULL           -- JSON: measurements, or why it was rejected
);
CREATE INDEX IF NOT EXISTS by_species ON creatures (species, alive);
"""


@dataclass(frozen=True)
class Creature:
    number: int
    genome: Genome
    species: int | None
    alive: bool
    score: float | None
    mutations: tuple[str, ...]
    details: dict

    @property
    def id(self) -> str:
        return self.genome.id


@dataclass(frozen=True)
class Species:
    id: int
    founder: str
    born: int
    ended: int | None


class Archive:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        for name in ("brains", "replays"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "archive.db")
        self.db.executescript(SCHEMA)

    def __enter__(self) -> "Archive":
        return self

    def __exit__(self, *_) -> None:
        self.db.close()

    # Settings of the run

    def get(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM run WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key: str, value) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)", (key, json.dumps(value)))

    # Creatures

    def add(self, creature: Creature) -> None:
        c = creature
        row = (
            c.number, c.id, c.genome.parent, c.genome.generation, c.species, c.alive, c.score,
            json.dumps(c.mutations), c.genome.to_json(), json.dumps(c.details),
        )  # fmt: skip
        with self.db:
            self.db.execute(f"INSERT INTO creatures VALUES ({', '.join('?' * len(row))})", row)

    def retire(self, numbers: list[int]) -> None:
        with self.db:
            self.db.executemany(
                "UPDATE creatures SET alive = 0 WHERE number = ?", [(n,) for n in numbers]
            )

    def creatures(self, where: str = "1", *values) -> list[Creature]:
        """Oldest first."""
        rows = self.db.execute(
            "SELECT number, genome, species, alive, score, mutations, details "
            f"FROM creatures WHERE {where} ORDER BY number",
            values,
        )
        return [
            Creature(
                number, Genome.from_json(genome), species, bool(alive), score,
                tuple(json.loads(mutations)), json.loads(details),
            )
            for number, genome, species, alive, score, mutations, details in rows
        ]  # fmt: skip

    def population(self) -> list[Creature]:
        return self.creatures("alive = 1")

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM creatures").fetchone()[0]

    # Species

    def found(self, species: Species) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO species VALUES (?, ?, ?, ?)",
                (species.id, species.founder, species.born, species.ended),
            )

    def end(self, species: int, generation: int) -> None:
        """Take all its places away; its creatures stay archived."""
        with self.db:
            self.db.execute("UPDATE species SET ended = ? WHERE id = ?", (generation, species))
            self.db.execute("UPDATE creatures SET alive = 0 WHERE species = ?", (species,))

    def species(self) -> list[Species]:
        rows = self.db.execute("SELECT id, founder, born, ended FROM species ORDER BY id")
        return [Species(*row) for row in rows]

    # Files

    def brain_path(self, creature: str) -> Path:
        return self.folder / "brains" / f"{creature}.pt"

    def replay_path(self, creature: str) -> Path:
        return self.folder / "replays" / f"{creature}.replay"

    def brain(self, creature: str) -> Brain:
        return Brain.load(self.brain_path(creature))
