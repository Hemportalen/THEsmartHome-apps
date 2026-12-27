"""The house's habits, counted from its history. No AI is used here.

A habit is something that happens on most days of a kind (weekdays or
weekends) at about the same time:

- a light, switch, fan or speaker that is turned on or off at about the same time,
- a room that is used in the same hours (presence),
- a scene that is started at about the same time.

A day runs from 04:00 to 04:00, so a late evening belongs to the day before.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .store import Entity
from .texts import text

DAY_START_HOUR = 4
WEEKDAY = "weekday"
WEEKEND = "weekend"
MIN_DAYS = 3  # at least this many days of the kind in the history
MIN_SHARE = 0.5  # and it happens on at least half of them
MIN_SPREAD = 10  # minutes

SWITCHED = {"light", "switch", "fan", "media_player", "input_boolean", "cover", "lock", "climate"}
ON_STATES = {"on", "playing", "open", "opening", "unlocked", "heat", "cool", "heat_cool", "auto", "dry", "fan_only"}
PRESENCE_CLASSES = {"occupancy", "presence", "motion"}


def is_on(entity_id: str, state: str) -> bool:
    return state in ON_STATES


def day_kind(day: date) -> str:
    return WEEKEND if day.weekday() >= 5 else WEEKDAY


def minute_of_day(moment: datetime) -> int:
    """Minutes since 04:00 (so 03:59 the next night is the end of the same day)."""
    minutes = moment.hour * 60 + moment.minute
    return (minutes - DAY_START_HOUR * 60) % (24 * 60)


def clock(minutes: float) -> str:
    """Minutes since 04:00 as HH:MM."""
    total = int(round(minutes)) + DAY_START_HOUR * 60
    return f"{total // 60 % 24:02d}:{total % 60:02d}"


def house_day(moment: datetime) -> date:
    return (moment - timedelta(hours=DAY_START_HOUR)).date()


@dataclass(frozen=True)
class Habit:
    """Something that happens at about the same time on most days of a kind."""

    kind: str  # "on", "off", "scene", "used"
    entity_id: str
    days: str  # WEEKDAY or WEEKEND
    minute: float  # minutes since 04:00 (for "used": the start of the hours)
    spread: float  # minutes either way
    share: float  # on this share of the days
    count: int  # number of days it happened
    until: float | None = None  # "used": the end of the hours

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.entity_id}:{self.days}"

    def describe(self, entities: dict[str, Entity], language: str = "en") -> str:
        entity = entities.get(self.entity_id)
        name = entity.name if entity else self.entity_id
        area = f" ({entity.area})" if entity and entity.area else ""
        days = text(language, "weekday" if self.days == WEEKDAY else "weekend")
        at = clock(self.minute)
        if self.kind == "used":
            return text(language, "habit_used", name=name, days=days, hours=f"{at}–{clock(self.until or self.minute)}")
        return text(
            language,
            f"habit_{self.kind}",
            name=name + area,
            days=days,
            at=at,
            spread=int(round(self.spread)),
            count=self.count,
        )


def _spread(values: list[float]) -> float:
    if len(values) < 4:
        return max(MIN_SPREAD, (max(values) - min(values)) / 2)
    quartiles = statistics.quantiles(values, n=4)
    return max(MIN_SPREAD, (quartiles[2] - quartiles[0]) / 2)


def _habit(kind: str, entity_id: str, kind_of_days: str, values: list[float], days: int) -> Habit | None:
    if days < MIN_DAYS or not values or len(values) / days < MIN_SHARE:
        return None
    return Habit(kind, entity_id, kind_of_days, statistics.median(values), _spread(values), len(values) / days, len(values))


def find_habits(
    events: list[tuple[float, str, str]],
    entities: dict[str, Entity],
    start: float,
    end: float,
    time_zone: str,
) -> list[Habit]:
    """Habits from (ts, entity_id, state) events, oldest first, between start and end."""
    tz = ZoneInfo(time_zone)
    first_day = house_day(datetime.fromtimestamp(start, tz))
    last_day = house_day(datetime.fromtimestamp(end, tz)) - timedelta(days=1)  # whole days only
    if last_day < first_day:
        return []
    day_count: dict[str, int] = defaultdict(int)
    day = first_day
    while day <= last_day:
        day_count[day_kind(day)] += 1
        day += timedelta(days=1)

    by_entity: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for ts, entity_id, state in events:
        if entity_id in entities:
            by_entity[entity_id].append((ts, state))

    habits: list[Habit] = []
    for entity_id, changes in by_entity.items():
        entity = entities[entity_id]
        if entity.domain in SWITCHED:
            habits += _switched(entity_id, changes, tz, first_day, last_day, day_count)
        elif entity.domain == "scene":
            habits += _scenes(entity_id, changes, tz, first_day, last_day, day_count)
        elif entity.domain == "binary_sensor" and entity.device_class in PRESENCE_CLASSES:
            habits += _used(entity_id, changes, tz, first_day, last_day, day_count)
    return sorted(habits, key=lambda h: (h.days, h.minute))


def _switched(entity_id, changes, tz, first_day, last_day, day_count) -> list[Habit]:
    """First time on and last time off, per day."""
    first_on: dict[date, float] = {}
    last_off: dict[date, float] = {}
    previous = None
    for ts, state in changes:
        on = is_on(entity_id, state)
        moment = datetime.fromtimestamp(ts, tz)
        day = house_day(moment)
        if first_day <= day <= last_day and previous is not None and on != previous:
            if on:
                first_on.setdefault(day, minute_of_day(moment))
            else:
                last_off[day] = minute_of_day(moment)
        previous = on
    habits: list[Habit] = []
    for kind_of_days in (WEEKDAY, WEEKEND):
        ons = [m for d, m in first_on.items() if day_kind(d) == kind_of_days]
        offs = [m for d, m in last_off.items() if day_kind(d) == kind_of_days]
        for kind, values in (("on", ons), ("off", offs)):
            if (habit := _habit(kind, entity_id, kind_of_days, values, day_count[kind_of_days])) is not None:
                habits.append(habit)
    return habits


def _scenes(entity_id, changes, tz, first_day, last_day, day_count) -> list[Habit]:
    """A scene's state is the time it was last started; group the starts by hour of the day."""
    starts: dict[int, dict[date, float]] = defaultdict(dict)
    for index, (ts, _state) in enumerate(changes):
        if index == 0:
            continue  # the state it had before the window
        moment = datetime.fromtimestamp(ts, tz)
        day = house_day(moment)
        if first_day <= day <= last_day:
            minute = minute_of_day(moment)
            starts[int(minute // 60)].setdefault(day, minute)
    habits: list[Habit] = []
    for kind_of_days in (WEEKDAY, WEEKEND):
        for _hour, days in sorted(starts.items()):
            values = [m for d, m in days.items() if day_kind(d) == kind_of_days]
            if (habit := _habit("scene", entity_id, kind_of_days, values, day_count[kind_of_days])) is not None:
                habits.append(habit)
    return habits


def _used(entity_id, changes, tz, first_day, last_day, day_count) -> list[Habit]:
    """The hours a room is in use on most days, as one or more ranges."""
    used: dict[date, set[int]] = defaultdict(set)
    for (ts, state), following in zip(changes, changes[1:] + [(None, None)]):
        if state != "on":
            continue
        start = datetime.fromtimestamp(ts, tz)
        stop = datetime.fromtimestamp(following[0], tz) if following[0] else start + timedelta(minutes=5)
        moment = start.replace(minute=0, second=0, microsecond=0)
        while moment < stop:
            day = house_day(moment)
            if first_day <= day <= last_day:
                used[day].add(int(minute_of_day(moment) // 60))
            moment += timedelta(hours=1)
    habits: list[Habit] = []
    for kind_of_days in (WEEKDAY, WEEKEND):
        days = day_count[kind_of_days]
        if days < MIN_DAYS:
            continue
        hours = [
            hour
            for hour in range(24)
            if sum(1 for d, h in used.items() if day_kind(d) == kind_of_days and hour in h) / days >= MIN_SHARE
        ]
        for begin, finish in _ranges(hours):
            habits.append(Habit("used", entity_id, kind_of_days, begin * 60, 30, 1.0, days, until=(finish + 1) * 60))
    return habits


def _ranges(hours: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for hour in hours:
        if ranges and ranges[-1][1] == hour - 1:
            ranges[-1] = (ranges[-1][0], hour)
        else:
            ranges.append((hour, hour))
    return ranges
