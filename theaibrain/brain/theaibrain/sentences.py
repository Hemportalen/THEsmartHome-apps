"""What the house's own voice is taught to say (see housevoice.py).

The voice is trained on recordings of sentences. Two kinds go in:

- The house's own sentences, made here: what the assistant says every day (lights,
  heating, the alarm, the robots, timers, the weather), with the house's own rooms
  and people, times, temperatures and numbers said the way they are said. These are
  what the voice must say best.
- Ordinary Swedish sentences that cover every sound of the language. The notebook
  adds those from Mozilla Common Voice (CC0), so they are not kept here.
"""

from __future__ import annotations

import random

ROOMS = ["köket", "vardagsrummet", "sovrummet", "badrummet", "hallen", "kontoret", "tvättstugan", "barnrummet", "garaget", "altanen"]
PEOPLE = ["Anna", "Erik", "Maja", "Oscar", "Elsa", "Lukas"]
LIGHTS = ["lamporna", "taklampan", "golvlampan", "spotlightsen", "fönsterlampan", "läslampan"]
WEEKDAYS = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]

ONES = ["noll", "ett", "två", "tre", "fyra", "fem", "sex", "sju", "åtta", "nio", "tio", "elva", "tolv", "tretton", "fjorton",
        "femton", "sexton", "sjutton", "arton", "nitton"]
TENS = {20: "tjugo", 30: "trettio", 40: "fyrtio", 50: "femtio", 60: "sextio", 70: "sjuttio", 80: "åttio", 90: "nittio"}


def number(n: int) -> str:
    """A number as it is said, 0–999 ("tjugoett", "hundrafemtio")."""
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, one = divmod(n, 10)
        return TENS[tens * 10] + (ONES[one] if one else "")
    hundreds, rest = divmod(n, 100)
    head = "hundra" if hundreds == 1 else ONES[hundreds] + "hundra"
    return head + (number(rest) if rest else "")


def clock(hour: int, minute: int) -> str:
    """A time as it is said in Swedish ("kvart över sju", "halv åtta", "tjugo i nio")."""
    h = hour % 12 or 12
    nxt = h % 12 + 1
    name = {1: "ett"}.get(h, number(h))
    nxt_name = {1: "ett"}.get(nxt, number(nxt))
    if minute == 0:
        return name
    if minute == 15:
        return f"kvart över {name}"
    if minute == 30:
        return f"halv {nxt_name}"
    if minute == 45:
        return f"kvart i {nxt_name}"
    if minute < 25:
        return f"{number(minute)} över {name}"
    if minute < 30:
        return f"{number(30 - minute)} i halv {nxt_name}"
    if minute < 40:
        return f"{number(minute - 30)} över halv {nxt_name}"
    return f"{number(60 - minute)} i {nxt_name}"


def degrees(value: float) -> str:
    whole = int(abs(value))
    tenth = round((abs(value) - whole) * 10)
    said = number(whole) + (f" komma {number(tenth)}" if tenth else "")
    return ("minus " if value < 0 else "") + said + " grader"


TEMPLATES = [
    "Jag tänder {device} i {room}.",
    "Nu har jag släckt {device} i {room}.",
    "Okej, jag dimmar {device} i {room} till {pct} procent.",
    "Det är {temp} i {room} just nu.",
    "Jag höjer värmen i {room} till {temp}.",
    "Ute är det {temp} och lätt molnigt.",
    "I morgon blir det {temp} och sol på eftermiddagen.",
    "Klockan är {clock}.",
    "Jag väcker dig klockan {clock} i morgon.",
    "Timern på {minutes} minuter är startad.",
    "Nu har det gått {minutes} minuter. Timern är klar.",
    "Larmet är på. Alla dörrar är låsta.",
    "Larmet är avstängt. Välkommen hem, {person}.",
    "Ytterdörren är olåst. Ska jag låsa den?",
    "Det står någon vid ytterdörren.",
    "{person} kom hem för {minutes} minuter sedan.",
    "Dammsugaren är klar med {room} och åker tillbaka till laddaren.",
    "Gräsklipparen börjar klippa klockan {clock}.",
    "Tvättmaskinen är klar. Glöm inte att hänga tvätten.",
    "Diskmaskinen har {minutes} minuter kvar.",
    "Elpriset är lägst mellan klockan {clock} och {clock2} i natt.",
    "Huset har använt {kwh} kilowattimmar i dag.",
    "Vill du att jag spelar musik i {room}?",
    "Jag spelar din lista i {room} och {room2}.",
    "Volymen är nu {pct} procent.",
    "Jag vet inte riktigt vad du menar. Kan du säga det på ett annat sätt?",
    "Självklart, det fixar jag.",
    "Det låter som en bra idé. Ska jag göra det varje {weekday}?",
    "Du brukar släcka i {room} vid den här tiden. Vill du att jag gör det?",
    "God morgon, {person}! Det är {temp} ute och kaffet kan vara klart om tio minuter.",
    "God natt. Jag släcker överallt och slår på larmet.",
    "Hej {person}, vad kan jag hjälpa dig med?",
    "Det är {weekday} i dag, och soporna hämtas i morgon bitti.",
    "Fönstret i {room} är öppet, och det börjar regna.",
    "Luftfuktigheten i {room} är {pct} procent.",
]

QUESTIONS_AND_FEELINGS = [
    "Hmm, låt mig tänka.",
    "Oj, det visste jag inte!",
    "Ja, precis så.",
    "Nej, inte riktigt.",
    "Vad roligt att höra!",
    "Förlåt, jag hörde inte vad du sa.",
    "Absolut. Något mer?",
    "Vänta lite, jag kollar.",
    "Det var allt för i dag.",
    "Tack, detsamma!",
]


def house_sentences(count: int = 900, rooms: list[str] | None = None, people: list[str] | None = None, seed: int = 7) -> list[str]:
    """The house's own sentences: every template a few times with different rooms, people, times and numbers."""
    rnd = random.Random(seed)
    rooms = [r.lower().replace("/", " och ") for r in (rooms or [])] or ROOMS
    people = people or PEOPLE
    out: list[str] = list(QUESTIONS_AND_FEELINGS)
    seen = set(out)
    tries = 0
    while len(out) < count and tries < count * 20:
        tries += 1
        template = TEMPLATES[tries % len(TEMPLATES)]
        hour, minute = rnd.randrange(0, 24), rnd.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
        text = template.format(
            device=rnd.choice(LIGHTS),
            room=rnd.choice(rooms),
            room2=rnd.choice(rooms),
            person=rnd.choice(people),
            pct=number(rnd.choice(range(5, 100, 5))),
            temp=degrees(rnd.choice([-12, -3.5, 0, 4, 12.5, 18, 19.5, 20, 21, 22.5, 24, 27])),
            clock=clock(hour, minute),
            clock2=clock((hour + rnd.randrange(1, 5)) % 24, rnd.choice([0, 15, 30, 45])),
            minutes=number(rnd.choice([2, 3, 5, 10, 12, 15, 20, 25, 30, 45])),
            kwh=number(rnd.randrange(4, 60)),
            weekday=rnd.choice(WEEKDAYS),
        )
        if text not in seen:
            seen.add(text)
            out.append(text[0].upper() + text[1:])
    return out
