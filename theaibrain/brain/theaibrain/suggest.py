"""One suggestion at a time: what is unusual right now, and what the AI makes of it.

1. Deviations: the house's habits compared with now ("the kitchen light is
   usually off by 22:40 but is on, and nobody is there").
2. Automations: something the family has said yes to several times at about the
   same time becomes a suggestion to do it by itself.
3. The AI (Ollama, on this computer) gets the habits, the deviations, the state of the
   house and the answers to earlier suggestions, and writes ONE suggestion, or none.

Home Assistant checks every action again before it is carried out.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .habits import WEEKDAY, WEEKEND, Habit, clock, day_kind, house_day, is_on, minute_of_day
from .store import Entity, House
from .texts import NAMES, code, text

LATE = 20  # minutes after a habit's usual time (plus its spread) before it counts as forgotten
STALE = 4 * 60  # ... and no later than this
SCENE_BEFORE = 10
SCENE_AFTER = 25
EXPIRES = 2 * 3600
SNOOZE = 24 * 3600  # "Not now": the same suggestion waits a day ...
SNOOZE_LONG = 7 * 24 * 3600  # ... or a week after the third "Not now" in two weeks
AUTOMATION_AFTER = 3  # yes this many times in three weeks -> suggest an automation
AUTOMATION_WINDOW = 21 * 24 * 3600
AUTOMATION_PAUSE = 30 * 24 * 3600

OFF_SERVICES = {
    "light": "light.turn_off",
    "switch": "switch.turn_off",
    "fan": "fan.turn_off",
    "media_player": "media_player.turn_off",
    "input_boolean": "input_boolean.turn_off",
    "cover": "cover.close_cover",
    "lock": "lock.lock",
    "climate": "climate.turn_off",
}
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri"]
WEEKEND_DAYS = ["sat", "sun"]


@dataclass
class Candidate:
    """Something the AI may suggest, with the action that goes with it."""

    key: str
    fact: str
    action: dict[str, Any] | None = None
    automation: dict[str, Any] | None = None


@dataclass
class Suggestion:
    """The one suggestion shown in the house."""

    id: str
    key: str
    text: str
    why: str = ""
    button: str = ""
    action: dict[str, Any] | None = None
    automation: dict[str, Any] | None = None
    created: float = field(default_factory=time.time)
    expires: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "key": self.key,
            "text": self.text,
            "why": self.why,
            "button": self.button,
            "action": self.action,
            "automation": self.automation,
            "created": self.created,
            "expires": self.expires,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Suggestion:
        return cls(**{k: data.get(k) for k in ("id", "key", "text", "why", "button", "action", "automation", "created", "expires")})


# ------------------------------------------------------------------ deviations


def _area_used(house: House, area: str | None) -> bool | None:
    """True if a presence sensor in the area is on, None if the area has none."""
    sensors = [
        e.entity_id
        for e in house.entities.values()
        if area and e.area == area and e.domain == "binary_sensor" and e.device_class in {"occupancy", "presence", "motion"}
    ]
    if not sensors:
        return None
    return any(house.states.get(s) == "on" for s in sensors)


def deviations(house: House, habits: list[Habit], now: float, started_today: dict[str, float]) -> list[Candidate]:
    """What is unusual right now compared with the habits."""
    tz = ZoneInfo(house.time_zone)
    moment = datetime.fromtimestamp(now, tz)
    minute = minute_of_day(moment)
    today = day_kind(house_day(moment))
    found: list[Candidate] = []
    for habit in habits:
        if habit.days != today:
            continue
        entity = house.entities.get(habit.entity_id)
        if entity is None:
            continue
        state = house.states.get(habit.entity_id)
        late = minute - habit.minute
        if habit.kind == "off" and state is not None and is_on(habit.entity_id, state):
            if not (habit.spread + LATE <= late <= STALE):
                continue
            if _area_used(house, entity.area):
                continue  # someone is there
            service = OFF_SERVICES.get(entity.domain)
            if service is None or not entity.exposed:
                continue
            fact = text(house.language, "off", name=entity.name, area=_in(entity, house.language), at=clock(habit.minute))
            if _area_used(house, entity.area) is False:
                fact += text(house.language, "nobody")
            found.append(Candidate(f"off:{habit.entity_id}", fact, {"service": service, "entity_id": [habit.entity_id]}))
        elif habit.kind == "scene" and entity.exposed:
            if not (-SCENE_BEFORE <= late <= SCENE_AFTER):
                continue
            last = started_today.get(habit.entity_id)
            if last is not None and now - last < 3 * 3600:
                continue  # already started
            if not _someone_home(house):
                continue
            days = text(house.language, "weekday" if today == WEEKDAY else "weekend")
            fact = text(house.language, "scene", name=entity.name, at=clock(habit.minute), days=days)
            found.append(Candidate(f"scene:{habit.entity_id}", fact, {"service": "scene.turn_on", "entity_id": [habit.entity_id]}))
    return found


def _in(entity: Entity, language: str) -> str:
    return text(language, "in_area", area=entity.area) if entity.area else ""


def _someone_home(house: House) -> bool:
    mode = next((house.states.get(e.entity_id) for e in house.entities.values() if e.role == "house_mode"), None)
    if mode in ("away", "borta", "vacation", "semester"):
        return False
    people = [e for e in house.entities.values() if e.domain == "person"]
    return not people or any(house.states.get(p.entity_id) == "home" for p in people)


# ------------------------------------------------------------------ automations


def automation_candidates(house: House, feedback: list[dict[str, Any]], now: float) -> list[Candidate]:
    """Suggestions the family said yes to several times, at about the same time, as an automation."""
    tz = ZoneInfo(house.time_zone)
    accepted: dict[str, list[dict[str, Any]]] = {}
    paused: set[str] = set()
    for item in feedback:
        if item["kind"] == "automation":
            if item["answer"] == "accept" or now - item["ts"] < AUTOMATION_PAUSE:
                paused.add(item["key"].removeprefix("automation:"))
            continue
        if item["answer"] == "accept" and item["action"] and now - item["ts"] < AUTOMATION_WINDOW:
            accepted.setdefault(item["key"], []).append(item)
    found: list[Candidate] = []
    for key, items in accepted.items():
        if key in paused or len(items) < AUTOMATION_AFTER:
            continue
        moments = [datetime.fromtimestamp(i["ts"], tz) for i in items]
        minutes = [minute_of_day(m) for m in moments]
        if max(minutes) - min(minutes) > 90:
            continue  # not at the same time
        at = clock(round(statistics.median(minutes) / 5) * 5)
        kinds = {day_kind(house_day(m)) for m in moments}
        weekdays = (WEEKDAYS if WEEKDAY in kinds else []) + (WEEKEND_DAYS if WEEKEND in kinds else [])
        action = items[-1]["action"]
        targets = ", ".join(house.entities[e].name if e in house.entities else e for e in action.get("entity_id", []))
        when = _days_text(weekdays, house.language)
        fact = text(
            house.language, "accepted", service=action["service"], targets=targets, count=len(items), at=at, when=when
        )
        automation = {"alias": f"THEsmartHome: {targets} {at}", "time": f"{at}:00", "weekdays": weekdays, "action": action}
        found.append(Candidate(f"automation:{key}", fact, None, automation))
    return found


def _days_text(weekdays: list[str], language: str) -> str:
    if len(weekdays) == 7:
        return text(language, "every_day")
    return text(language, "every_weekday" if weekdays == WEEKDAYS else "every_weekend")


# ------------------------------------------------------------------ choosing


def snoozed(feedback: list[dict[str, Any]], now: float) -> set[str]:
    """Keys that should not come back yet."""
    keys: set[str] = set()
    by_key: dict[str, list[float]] = {}
    for item in feedback:
        if item["answer"] == "dismiss":
            by_key.setdefault(item["key"], []).append(item["ts"])
    for key, times in by_key.items():
        last = max(times)
        recent = [t for t in times if now - t < 14 * 24 * 3600]
        if now - last < (SNOOZE_LONG if len(recent) >= 3 else SNOOZE):
            keys.add(key)
    return keys


def fingerprint(candidates: list[Candidate], house: House) -> str:
    """Changes when there is something new to ask the AI about."""
    data = [c.key for c in candidates] + [f"{e}={house.states.get(e)}" for e in sorted(_context_entities(house))]
    return hashlib.sha1("|".join(data).encode()).hexdigest()


def _context_entities(house: House) -> list[str]:
    return [e.entity_id for e in house.entities.values() if e.role]


def house_now(house: House, now: float) -> str:
    """The state of the house in a few lines, for the AI."""
    tz = ZoneInfo(house.time_zone)
    sv = house.language.startswith("sv")
    moment = datetime.fromtimestamp(now, tz)
    lines = [(f"Tid: {moment:%A %H:%M}" if sv else f"Time: {moment:%A %H:%M}")]
    lit: dict[str, list[str]] = {}
    for entity in house.entities.values():
        if entity.domain in ("light", "switch", "media_player", "fan") and is_on(entity.entity_id, house.states.get(entity.entity_id, "")):
            lit.setdefault(entity.area or "–", []).append(entity.name)
    if lit:
        lines.append(("På nu: " if sv else "On now: ") + "; ".join(f"{a}: {', '.join(n)}" for a, n in sorted(lit.items())))
    used = sorted(
        {e.area for e in house.entities.values() if e.area and e.domain == "binary_sensor"
         and e.device_class in {"occupancy", "presence", "motion"} and house.states.get(e.entity_id) == "on"}
    )
    lines.append(("Rum med någon i: " if sv else "Rooms in use: ") + (", ".join(used) or ("inga" if sv else "none")))
    for entity in sorted(house.entities.values(), key=lambda e: e.role or ""):
        if entity.role:
            value = house.states.get(entity.entity_id)
            extra = house.attributes.get(entity.entity_id) or {}
            more = ", ".join(f"{k}: {v}" for k, v in extra.items())
            lines.append(f"{entity.name}: {value}" + (f" ({more})" if more else ""))
    return "\n".join(lines)


SCHEMA = {
    "type": "object",
    "properties": {
        "suggest": {"type": "boolean"},
        "key": {"type": "string"},
        "text": {"type": "string"},
        "why": {"type": "string"},
        "button": {"type": "string"},
        "service": {"type": "string"},
        "entity_id": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["suggest", "key", "text", "why", "button", "service", "entity_id"],
}


def structure(schema: dict[str, Any] = SCHEMA) -> dict[str, Any]:
    """The suggestion's JSON schema as a Home Assistant AI task structure (fields with selectors)."""
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}
    for name, spec in schema["properties"].items():
        kind = spec.get("type")
        if kind == "boolean":
            selector: dict[str, Any] = {"boolean": {}}
        elif kind == "array":
            selector = {"text": {"multiple": True}}
        else:
            selector = {"text": {}}
        fields[name] = {"description": name, "required": name in required, "selector": selector}
    return fields


def prompt(house: House, habits: list[Habit], candidates: list[Candidate], feedback: list[dict[str, Any]], now: float, skip: set[str]) -> tuple[str, str]:
    """(system, user) for the AI."""
    sv = house.language.startswith("sv")
    controllable = [e for e in house.entities.values() if e.exposed and e.domain in OFF_SERVICES | {"scene": 1, "script": 1}]
    habit_lines = "\n".join(f"- {h.describe(house.entities, house.language)}" for h in habits[:60]) or "-"
    candidate_lines = "\n".join(f"- [{c.key}] {c.fact}" for c in candidates) or "-"
    answers = "\n".join(
        f"- {datetime.fromtimestamp(f['ts'], ZoneInfo(house.time_zone)):%a %H:%M} {f['key']}: "
        + ("ja" if f["answer"] == "accept" else "inte nu") if sv else
        f"- {datetime.fromtimestamp(f['ts'], ZoneInfo(house.time_zone)):%a %H:%M} {f['key']}: "
        + ("yes" if f["answer"] == "accept" else "not now")
        for f in feedback[-15:]
    ) or "-"
    entity_lines = "\n".join(f"- {e.entity_id}: {e.name}" + (f" ({e.area})" if e.area else "") for e in controllable[:150])
    if sv:
        system = (
            "Du är husets assistent. Du skriver ETT kort och vänligt förslag på svenska till de boende, "
            "eller inget förslag. Förslaget ska bygga på husets vanor, det som avviker just nu och läget i huset. "
            "Skriv inget förslag om inget är värt att säga. Nämn aldrig personer. "
            "text: högst 110 tecken, en fråga eller ett förslag. why: en kort mening om varför. "
            "button: knappens text, högst 12 tecken, till exempel \"Släck\". "
            "key: nyckeln inom hakparentes om förslaget kommer från en avvikelse, annars ett eget kort ord. "
            "service och entity_id: en åtgärd som genomför förslaget, med entiteter från listan, "
            "eller tom service om förslaget inte har någon åtgärd. Föreslå aldrig att låsa upp, larma av eller öppna portar. "
            f"Föreslå inte dessa nycklar: {', '.join(sorted(skip)) or '-'}."
        )
        user = (
            f"Läget nu:\n{house_now(house, now)}\n\nHusets vanor:\n{habit_lines}\n\nAvvikelser just nu:\n{candidate_lines}\n\n"
            f"Svar på tidigare förslag:\n{answers}\n\nEntiteter som får styras:\n{entity_lines}"
        )
    else:
        system = (
            "You are the house's assistant. Write ONE short, friendly suggestion for the people living here, or none. "
            "Base it on the house's habits, what is unusual right now and the state of the house. "
            "Write no suggestion if nothing is worth saying. Never name people. "
            f"Write text, why and button in {NAMES[code(house.language)]}. "
            "text: at most 110 characters, a question or a suggestion. why: one short sentence. "
            "button: the button's text, at most 12 characters, for example \"Turn off\". "
            "key: the key in brackets if the suggestion comes from a deviation, otherwise a short word of your own. "
            "service and entity_id: an action that carries out the suggestion, with entities from the list, "
            "or an empty service if it has no action. Never suggest unlocking, disarming or opening gates. "
            f"Do not suggest these keys: {', '.join(sorted(skip)) or '-'}."
        )
        user = (
            f"Now:\n{house_now(house, now)}\n\nThe house's habits:\n{habit_lines}\n\nUnusual right now:\n{candidate_lines}\n\n"
            f"Answers to earlier suggestions:\n{answers}\n\nEntities that may be controlled:\n{entity_lines}"
        )
    return system, user


def from_ai(answer: dict[str, Any], house: House, candidates: list[Candidate], skip: set[str], now: float) -> Suggestion | None:
    """The AI's answer as a suggestion, or None. Actions on unknown or hidden entities are dropped."""
    if not answer.get("suggest") or not str(answer.get("text") or "").strip():
        return None
    key = str(answer.get("key") or "").strip().strip("[]") or "ai"
    if key in skip:
        return None
    action = None
    service = str(answer.get("service") or "").strip()
    targets = [e for e in answer.get("entity_id") or [] if e in house.entities and house.entities[e].exposed]
    if service and targets and "." in service:
        action = {"service": service, "entity_id": targets}
    known = next((c for c in candidates if c.key == key), None)
    if known is not None and action is None:
        action = known.action
    return Suggestion(
        id=uuid.uuid4().hex,
        key=key,
        text=str(answer["text"]).strip()[:160],
        why=str(answer.get("why") or "").strip()[:200],
        button=(str(answer.get("button") or "").strip()[:16] or text(house.language, "do_it"))
        if action
        else text(house.language, "ok"),
        action=action,
        created=now,
        expires=now + EXPIRES,
    )


def automation_suggestion(candidate: Candidate, house: House, now: float) -> Suggestion:
    """An automation suggestion, worded without the AI."""
    automation = candidate.automation or {}
    targets = ", ".join(
        house.entities[e].name if e in house.entities else e for e in automation.get("action", {}).get("entity_id", [])
    )
    at = automation.get("time", "")[:5]
    when = _days_text(automation.get("weekdays", []), house.language)
    service = automation.get("action", {}).get("service", "").split(".", 1)[-1]
    ask = f"ask_{service}" if service in ("turn_off", "turn_on", "close_cover", "lock") else "ask"
    return Suggestion(
        id=uuid.uuid4().hex,
        key=candidate.key,
        text=text(house.language, ask, targets=targets, at=at, when=when),
        why=candidate.fact,
        button=text(house.language, "always"),
        automation=automation,
        created=now,
        expires=now + 12 * 3600,
    )


def done(suggestion: Suggestion, house: House, started: dict[str, float]) -> bool:
    """True when the suggestion's action has already been done in the house."""
    action = suggestion.action
    if not action:
        return False
    service = action.get("service", "")
    targets = action.get("entity_id", [])
    if not targets:
        return False
    if service.endswith(("turn_off", "close_cover", ".lock")):
        return all(not is_on(e, house.states.get(e, "off")) for e in targets)
    if service == "scene.turn_on":
        return all(started.get(e, 0) > suggestion.created for e in targets)
    return False


def ollama_request(model: str, system: str, user: str) -> dict[str, Any]:
    return {
        "model": model,
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0.3},
        "keep_alive": "30m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }


def parse_ollama(body: dict[str, Any]) -> dict[str, Any]:
    content = (body.get("message") or {}).get("content") or "{}"
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
