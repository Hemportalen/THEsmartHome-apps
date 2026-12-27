"""What the brain remembers: the house's entities, their changes and the answers to suggestions.

Everything is kept in one SQLite file on the brain's computer. Only states are stored, no
audio or attributes (recordings of the wake word, for training it, are the one
exception: see wakeword.py), and changes older than the habit window (plus a margin)
are deleted every night.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (ts REAL NOT NULL, entity_id TEXT NOT NULL, state TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_entity_ts ON events (entity_id, ts);
CREATE TABLE IF NOT EXISTS feedback (
    ts REAL NOT NULL, key TEXT NOT NULL, answer TEXT NOT NULL, kind TEXT NOT NULL, action TEXT
);
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass
class Entity:
    """One entity as Home Assistant described it."""

    entity_id: str
    name: str
    area: str | None = None
    device_class: str | None = None
    role: str | None = None  # house_mode, electricity_price, weather, ... (THEsmartHome's own)
    exposed: bool = True  # exposed to the assistant: only these may be in an action

    @property
    def domain(self) -> str:
        return self.entity_id.split(".", 1)[0]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Entity:
        return cls(
            entity_id=str(data["entity_id"]),
            name=str(data.get("name") or data["entity_id"]),
            area=data.get("area") or None,
            device_class=data.get("device_class") or None,
            role=data.get("role") or None,
            exposed=bool(data.get("exposed", True)),
        )


@dataclass
class House:
    """The house as the brain sees it right now."""

    entities: dict[str, Entity] = field(default_factory=dict)
    states: dict[str, str] = field(default_factory=dict)
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict)
    time_zone: str = "Europe/Stockholm"
    language: str = "en"
    quiet_start: int = 23  # no new suggestions from 23:00 ...
    quiet_end: int = 6  # ... to 06:00
    paused: bool = False
    # Who writes the suggestions: "brain" (Ollama on this computer, or the app's own choice) or
    # "home_assistant" (Home Assistant's AI task, such as a cloud agent; Home Assistant asks it for the brain).
    ai: str = "brain"


class Store:
    """The SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.folder = Path(path).parent  # the brain's folder: other files go next to the database
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # -------------------------------------------------------------- events

    def add_events(self, events: list[tuple[float, str, str]]) -> None:
        self.db.executemany("INSERT INTO events (ts, entity_id, state) VALUES (?, ?, ?)", events)
        self.db.commit()

    def events_since(self, since: float) -> list[tuple[float, str, str]]:
        """(ts, entity_id, state) from since on, oldest first, plus each entity's last state before since."""
        before = self.db.execute(
            "SELECT MAX(ts), entity_id, state FROM events WHERE ts < ? GROUP BY entity_id", (since,)
        ).fetchall()
        after = self.db.execute(
            "SELECT ts, entity_id, state FROM events WHERE ts >= ? ORDER BY ts", (since,)
        ).fetchall()
        return [(ts, e, s) for ts, e, s in before] + after

    def first_event(self) -> float | None:
        row = self.db.execute("SELECT MIN(ts) FROM events").fetchone()
        return row[0] if row and row[0] is not None else None

    def forget_before(self, ts: float) -> None:
        self.db.execute("DELETE FROM events WHERE ts < ?", (ts,))
        self.db.execute("DELETE FROM feedback WHERE ts < ?", (ts,))
        self.db.commit()

    # -------------------------------------------------------------- feedback

    def add_feedback(self, key: str, answer: str, kind: str, action: dict[str, Any] | None, ts: float | None = None) -> None:
        self.db.execute(
            "INSERT INTO feedback (ts, key, answer, kind, action) VALUES (?, ?, ?, ?, ?)",
            (ts if ts is not None else time.time(), key, answer, kind, json.dumps(action) if action else None),
        )
        self.db.commit()

    def feedback_since(self, since: float) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT ts, key, answer, kind, action FROM feedback WHERE ts >= ? ORDER BY ts", (since,)
        ).fetchall()
        return [
            {"ts": ts, "key": key, "answer": answer, "kind": kind, "action": json.loads(action) if action else None}
            for ts, key, answer, kind, action in rows
        ]

    # -------------------------------------------------------------- meta

    def get(self, name: str) -> Any:
        row = self.db.execute("SELECT value FROM meta WHERE name = ?", (name,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, name: str, value: Any) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta (name, value) VALUES (?, ?)", (name, json.dumps(value)))
        self.db.commit()
