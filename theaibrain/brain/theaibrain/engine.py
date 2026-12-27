"""The brain: keeps the house's history, counts its habits and keeps one suggestion ready."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from . import suggest
from .habits import Habit, find_habits
from .store import Entity, House, Store

_LOGGER = logging.getLogger(__name__)

WINDOW_DAYS = 28
ASK_EVERY = 15 * 60  # the AI is asked at most every 15 minutes ...
PENDING_FOR = 5 * 60  # a question for Home Assistant's AI task is dropped after this
ASK_AGAIN = 60 * 60  # ... and at least every hour while nothing is shown, if something changed

AskAI = Callable[[str, str], Awaitable[dict[str, Any]]]


class Brain:
    """Everything the brain knows, and what it does with it."""

    def __init__(self, store: Store, ask_ai: AskAI, window_days: int = WINDOW_DAYS) -> None:
        self.store = store
        self.ask_ai = ask_ai
        self.window = window_days * 24 * 3600
        self.house = House()
        self.habits: list[Habit] = [Habit(**h) for h in store.get("habits") or []]
        current = store.get("suggestion")
        self.current: suggest.Suggestion | None = suggest.Suggestion.from_dict(current) if current else None
        self.started: dict[str, float] = {}
        self.last_fingerprint: str | None = None
        self.last_ask = 0.0
        # The question waiting for Home Assistant's AI task, when it writes the suggestions.
        self.pending: dict[str, Any] | None = None

    # -------------------------------------------------------------- from Home Assistant

    def update_house(self, data: dict[str, Any]) -> None:
        """The entities, their states and the settings, sent by Home Assistant."""
        house = self.house
        if "entities" in data:
            before = set(house.entities)
            house.entities = {e["entity_id"]: Entity.from_dict(e) for e in data["entities"]}
            # Habits are only counted for entities the brain knows. After a start (or a new device)
            # Home Assistant may send them later than the nightly count, so they are counted again below.
            recount = set(house.entities) != before and self.store.first_event() is not None
        else:
            recount = False
        for entity_id, value in (data.get("states") or {}).items():
            house.states[entity_id] = str(value.get("s") if isinstance(value, dict) else value)
            if isinstance(value, dict) and value.get("a"):
                house.attributes[entity_id] = value["a"]
        language = house.language
        for name in ("time_zone", "language", "quiet_start", "quiet_end", "paused", "ai"):
            if name in data:
                setattr(house, name, data[name])
        if house.language != language and self.current is not None:
            # Written in the language the house had: ask again in the new one.
            self._set_current(None)
            self.last_ask = 0.0
            self.last_fingerprint = None
        if recount:
            self.count_habits()
            # What was asked before was asked about another house: look again at once.
            self.last_ask = 0.0
            self.last_fingerprint = None

    def add_events(self, events: list[list[Any]], now: float | None = None) -> None:
        """State changes: [ts, entity_id, state]. Withdraws the suggestion once it has been done."""
        rows = [(float(ts), str(entity_id), str(state)) for ts, entity_id, state in events]
        if not rows:
            return
        self.store.add_events(rows)
        for ts, entity_id, state in sorted(rows):
            self.house.states[entity_id] = state
            if entity_id.startswith("scene."):
                self.started[entity_id] = ts
        if self.current is not None and suggest.done(self.current, self.house, self.started):
            self._set_current(None)

    def history_days(self, now: float | None = None) -> float:
        first = self.store.first_event()
        return 0.0 if first is None else ((now or time.time()) - first) / 86400

    # -------------------------------------------------------------- habits

    def count_habits(self, now: float | None = None) -> list[Habit]:
        now = now or time.time()
        start = now - self.window
        events = self.store.events_since(start)
        self.habits = find_habits(events, self.house.entities, start, now, self.house.time_zone)
        self.store.set("habits", [asdict(h) for h in self.habits])
        self.store.forget_before(start - 7 * 24 * 3600)
        return self.habits

    def forget_all(self, now: float | None = None) -> None:
        """A new owner: the history, habits, feedback and suggestion are the old owner's; forget them."""
        now = now or time.time()
        self.store.forget_before(now + 1)
        self.habits = []
        self.store.set("habits", [])
        self.started = {}
        self.last_fingerprint = None
        self.last_ask = 0.0
        self._set_current(None)

    def describe_habits(self) -> list[str]:
        return [h.describe(self.house.entities, self.house.language) for h in self.habits]

    # -------------------------------------------------------------- suggestions

    def quiet(self, now: float) -> bool:
        hour = datetime.fromtimestamp(now, ZoneInfo(self.house.time_zone)).hour
        start, end = self.house.quiet_start, self.house.quiet_end
        if start == end:
            return False
        return start <= hour < end if start < end else hour >= start or hour < end

    async def think(self, now: float | None = None) -> suggest.Suggestion | None:
        """Keep one suggestion ready: the one shown until it is answered, done or too old."""
        now = now or time.time()
        if self.current is not None:
            if now > self.current.expires or suggest.done(self.current, self.house, self.started):
                self._set_current(None)
            else:
                return self.current
        if self.house.paused or self.quiet(now) or not self.house.entities:
            return None
        feedback = self.store.feedback_since(now - 30 * 24 * 3600)
        skip = suggest.snoozed(feedback, now)
        for candidate in suggest.automation_candidates(self.house, feedback, now):
            if candidate.key not in skip:
                self._set_current(suggest.automation_suggestion(candidate, self.house, now))
                return self.current
        today = {e: ts for e, ts in self.started.items() if now - ts < 6 * 3600}
        candidates = [c for c in suggest.deviations(self.house, self.habits, now, today) if c.key not in skip]
        fingerprint = suggest.fingerprint(candidates, self.house)
        since = now - self.last_ask
        if since < ASK_EVERY or (fingerprint == self.last_fingerprint and since < ASK_AGAIN):
            return None
        self.last_fingerprint = fingerprint
        self.last_ask = now
        system, user = suggest.prompt(self.house, self.habits, candidates, feedback, now, skip)
        if self.house.ai == "home_assistant":
            # Home Assistant fetches the question with the suggestion, asks its AI task and sends the answer (answer_ai).
            self.pending = {"id": uuid.uuid4().hex, "system": system, "user": user, "candidates": candidates, "skip": skip, "at": now}
            return None
        try:
            answer = await self.ask_ai(system, user)
        except Exception as err:  # noqa: BLE001 - Ollama may be busy or restarting
            _LOGGER.warning("Ollama did not answer: %s", err)
            return None
        self._set_current(suggest.from_ai(answer, self.house, candidates, skip, now))
        return self.current

    def question(self, now: float | None = None) -> dict[str, Any] | None:
        """The question for Home Assistant's AI task, if one is waiting."""
        now = now or time.time()
        if self.pending is None or self.house.ai != "home_assistant":
            return None
        if now - self.pending["at"] > PENDING_FOR:
            self.pending = None
            return None
        return {"id": self.pending["id"], "system": self.pending["system"], "user": self.pending["user"], "structure": suggest.structure()}

    def answer_ai(self, question_id: str, answer: dict[str, Any], now: float | None = None) -> suggest.Suggestion | None:
        """Home Assistant's AI task answered the question."""
        pending = self.pending
        if pending is None or pending["id"] != question_id or not isinstance(answer, dict):
            return None
        self.pending = None
        self._set_current(suggest.from_ai(answer, self.house, pending["candidates"], pending["skip"], now or time.time()))
        return self.current

    def answer(self, suggestion_id: str, answer: str, now: float | None = None) -> bool:
        """Gör det / Inte nu. False if that suggestion is no longer shown."""
        if self.current is None or self.current.id != suggestion_id or answer not in ("accept", "dismiss"):
            return False
        kind = "automation" if self.current.automation else "action"
        self.store.add_feedback(self.current.key, answer, kind, self.current.action, now)
        self._set_current(None)
        self.last_ask = 0.0  # the next one may come straight away
        return True

    def _set_current(self, suggestion: suggest.Suggestion | None) -> None:
        self.current = suggestion
        self.store.set("suggestion", suggestion.as_dict() if suggestion else None)
