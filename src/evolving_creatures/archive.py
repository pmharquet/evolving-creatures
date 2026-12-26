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
CREATE TABLE IF NOT EXISTS creatures (
    number INTEGER PRIMARY KEY,     -- order of birth, so also the age
    id TEXT NOT NULL UNIQUE,
    parent TEXT,
    generation INTEGER NOT NULL,
    alive INTEGER NOT NULL,         -- still in the population; never, if it was rejected
    score REAL,                     -- median distance, in meters
    mutations TEXT NOT NULL,        -- JSON list
    genome TEXT NOT NULL,           -- JSON
    details TEXT NOT NULL           -- JSON: measurements, or why it was rejected
);
CREATE INDEX IF NOT EXISTS living ON creatures (alive);
"""


@dataclass(frozen=True)
class Creature:
    number: int
    genome: Genome
    alive: bool
    score: float | None
    mutations: tuple[str, ...]
    details: dict

    @property
    def id(self) -> str:
        return self.genome.id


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
            c.number, c.id, c.genome.parent, c.genome.generation, c.alive, c.score,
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
            "SELECT number, genome, alive, score, mutations, details "
            f"FROM creatures WHERE {where} ORDER BY number",
            values,
        )
        return [
            Creature(
                number, Genome.from_json(genome), bool(alive), score,
                tuple(json.loads(mutations)), json.loads(details),
            )
            for number, genome, alive, score, mutations, details in rows
        ]  # fmt: skip

    def population(self) -> list[Creature]:
        return self.creatures("alive = 1")

    def founder(self, creature: str) -> str:
        """The first ancestor of a creature: those who share it are one family."""
        lineage = """
            WITH RECURSIVE line (id, parent) AS (
                SELECT id, parent FROM creatures WHERE id = ?
                UNION ALL
                SELECT c.id, c.parent FROM creatures c JOIN line ON c.id = line.parent
            )
            SELECT id FROM line WHERE parent IS NULL"""
        return self.db.execute(lineage, (creature,)).fetchone()[0]

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM creatures").fetchone()[0]

    # Files

    def brain_path(self, creature: str) -> Path:
        return self.folder / "brains" / f"{creature}.pt"

    def replay_path(self, creature: str) -> Path:
        return self.folder / "replays" / f"{creature}.replay"

    def brain(self, creature: str) -> Brain:
        return Brain.load(self.brain_path(creature))
