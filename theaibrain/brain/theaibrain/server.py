"""The brain's web service. Home Assistant talks to it on the local network.

    GET  /health       version, days of history, number of habits
    POST /house        entities, states and settings
    POST /events       state changes: {"events": [[ts, entity_id, state], ...]}
    POST /history      the same, for the history Home Assistant sends once
    GET  /suggestion   the one suggestion, or null; and the question for Home Assistant's AI task
                       when that one writes the suggestions ("ai": "home_assistant" in /house)
    POST /answer       {"id": ..., "answer": {...}}: the AI task's answer to that question
    POST /feedback     {"id": ..., "answer": "accept" | "dismiss"}
    GET  /habits       the habits in words

    POST /voice/enroll?person=<id>[&session=<id>]   a phrase read aloud (16 kHz 16-bit mono PCM as the body)
    POST /voice/identify             who said this (same audio) -> {"person", "score", "utterance"}
    POST /voice/correct              {"utterance": ..., "person": ...}: it was someone else
    GET  /voice/profiles             the people with a voice profile
    DELETE /voice/profiles[/<id>]    forget one person, or everyone (a new owner)

    POST /wakeword/sample?word=hej_huset&kind=positive|negative&person=<id>[&session=<id>]
                                     a recording of the wake word, or of a word that is not it
    GET  /wakeword/samples?word=hej_huset     how many recordings, per person, and where they are
    DELETE /wakeword/samples?word=hej_huset   delete the recordings (when the training is done)

    POST   /session/<id>/commit      a person got to know the house: keep what the session recorded
    DELETE /session/<id>             it was stopped halfway: forget all of it

    POST /wakeword/optimize          {"word": "hej_huset", "when": "night" | "now"}: build a new version
    GET  /wakeword/optimize?word=    how far it has come: state, progress, seconds left, version
    GET  /wakeword/model?word=&file=json|tflite    the version in use

    Training in Google Colab (when there is no training command). Home Assistant
    passes these on from the notebook, with the ticket from /wakeword/optimize:
    GET  /wakeword/colab/package?word=&ticket=     the recordings, as a zip
    POST /wakeword/colab/progress?word=&ticket=    {"progress": 0..1, "remaining": seconds}
    POST /wakeword/colab/result?word=&ticket=      a zip: <word>.tflite, <word>.json, result.json
    POST /wakeword/colab/failed?word=&ticket=      {"error": ...}

    The house's own voice (housevoice.py), trained in Google Colab:
    GET  /housevoice                 state, stage, progress, version, the source voice
    POST /housevoice/source?name=&consent=1   a recording of the voice to copy (wav, or 16 kHz PCM)
    POST /housevoice/source?builtin=1         Chatterbox's own voice instead
    DELETE /housevoice/source        forget the recording
    POST /housevoice/train           {"rooms": [...], "people": [...]}: a ticket for the notebook
    GET  /housevoice/voice?file=onnx|json     the voice in use
    GET  /housevoice/colab/package?ticket=    the source voice and the house's sentences, as a zip
    POST /housevoice/colab/progress?ticket=   {"stage": "dataset" | "train", "progress": 0..1, "remaining": s, "note": ...}
    POST /housevoice/colab/failed?ticket=     {"error": ...} (the next session goes on)
    POST /housevoice/colab/result?ticket=&part=&parts=   the voice as a zip, in parts

    The conversation assistant in full duplex (conversation.py):
    GET  /samtal                     the conversation page
    GET  /samtal/ws                  the conversation, a WebSocket (audio in, the house's voice out)
    These two need no token from this computer itself (http://localhost:8765/samtal: a
    browser only lets a page use the microphone there), and ?token= from anywhere else.

    POST /pair                       the token, once, for the Home Assistant that found the brain
                                     on the network (discovery.py); needs no token

Every other request carries "Authorization: Bearer <token>".
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import importlib.util
import ipaddress
import json
import logging
from pathlib import Path
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from aiohttp import ClientSession, ClientTimeout, web

from . import __version__
from .conversation import Assistant, Conversation, Ear, Mouth, Talk
from .discovery import Pairing, advertise
from .engine import Brain
from .store import Store
from .texts import code, text
from .suggest import ollama_request, parse_ollama
from .voice import Voices, speechbrain_embedder
from .housevoice import HouseVoice
from .optimize import Optimizer
from .wakeword import WakeWordSamples

_LOGGER = logging.getLogger(__name__)
BRAIN = web.AppKey("brain", Brain)
VOICES = web.AppKey("voices", Voices)
WAKEWORD = web.AppKey("wakeword", WakeWordSamples)
OPTIMIZER = web.AppKey("optimizer", Optimizer)
HOUSEVOICE = web.AppKey("housevoice", HouseVoice)
PAIRING = web.AppKey("pairing", Pairing)
ASSISTANT = web.AppKey("assistant", Assistant)
CONVERSATION_PATHS = ("/samtal", "/samtal/ws")
PAGE = Path(__file__).parent / "web" / "samtal.html"
DEFAULT_WORD = "hej_huset"
HABITS_AT = (3, 30)  # count the habits every night at 03:30


@web.middleware
async def _auth(request: web.Request, handler):
    if request.path == "/pair" and request.method == "POST":
        return await handler(request)
    token = request.app["token"]
    given = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if request.path in CONVERSATION_PATHS:
        if _this_computer(request):
            return await handler(request)
        given = given or request.query.get("token", "")
    if not token or not hmac.compare_digest(given, token):
        raise web.HTTPUnauthorized()
    pairing = request.app.get(PAIRING)
    if pairing is not None and not pairing.paired:
        pairing.close()  # entered by hand: the token is already in use
    return await handler(request)


def _this_computer(request: web.Request) -> bool:
    try:
        return ipaddress.ip_address(request.remote or "").is_loopback
    except ValueError:
        return False


async def _samtal(request: web.Request) -> web.Response:
    language = code(request.app[BRAIN].house.language)
    page = PAGE.read_text(encoding="utf-8").replace('<html lang="en">', f'<html lang="{language}">', 1)
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"})


def conversation_missing(language: str) -> str | None:
    """Why the conversation cannot run here, in words for the page; None when it can."""
    if importlib.util.find_spec("piper_tts") is None:
        return text(language, "conversation_missing")
    return None


async def _samtal_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    assistant = request.app.get(ASSISTANT)
    language = request.app[BRAIN].house.language
    missing = text(language, "conversation_own_computer") if assistant is None else conversation_missing(language)
    if missing:
        await ws.send_json({"t": "error", "text": missing})
        await ws.close()
        return ws

    async def send_json(msg: dict) -> None:
        if not ws.closed:
            await ws.send_json(msg)

    async def send_bytes(data: bytes) -> None:
        if not ws.closed:
            await ws.send_bytes(data)

    conversation = Conversation(assistant, send_json, send_bytes)
    await send_json({"t": "hello", "model": assistant.model, "voice": assistant.voice_name(), "language": assistant.language})
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                conversation.audio.extend(msg.data)
            elif msg.type == web.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if isinstance(data, dict):
                    await conversation.handle(data)
    finally:
        conversation.cancel()
    return ws


async def _pair(request: web.Request) -> web.Response:
    pairing = request.app.get(PAIRING)
    token = pairing.take() if pairing is not None else None
    if token is None:
        raise web.HTTPForbidden(text="pairing_closed")
    return web.json_response({"token": token})


async def _health(request: web.Request) -> web.Response:
    brain = request.app[BRAIN]
    return web.json_response(
        {"ok": True, "version": __version__, "days": round(brain.history_days(), 1), "habits": len(brain.habits)}
    )


async def _house(request: web.Request) -> web.Response:
    request.app[BRAIN].update_house(await request.json())
    return web.json_response({"ok": True})


async def _events(request: web.Request) -> web.Response:
    data = await request.json()
    request.app[BRAIN].add_events(data.get("events") or [])
    return web.json_response({"ok": True})


async def _history(request: web.Request) -> web.Response:
    brain = request.app[BRAIN]
    data = await request.json()
    brain.store.add_events([(float(t), str(e), str(s)) for t, e, s in data.get("events") or []])
    if data.get("last"):
        brain.count_habits()
    return web.json_response({"ok": True, "days": round(brain.history_days(), 1)})


async def _suggestion(request: web.Request) -> web.Response:
    brain = request.app[BRAIN]
    current = await brain.think()
    body = {"suggestion": current.as_dict() if current else None}
    question = brain.question()
    if question is not None:
        body["question"] = question
    return web.json_response(body)


async def _answer(request: web.Request) -> web.Response:
    """Home Assistant's AI task answered the brain's question: {"id": ..., "answer": {...}}."""
    data = await request.json()
    current = request.app[BRAIN].answer_ai(str(data.get("id")), data.get("answer"))
    return web.json_response({"suggestion": current.as_dict() if current else None})


async def _feedback(request: web.Request) -> web.Response:
    data = await request.json()
    ok = request.app[BRAIN].answer(str(data.get("id")), str(data.get("answer")))
    return web.json_response({"ok": ok})


async def _habits(request: web.Request) -> web.Response:
    return web.json_response({"habits": request.app[BRAIN].describe_habits()})


async def _enroll(request: web.Request) -> web.Response:
    person = request.query.get("person", "").strip()
    if not person:
        raise web.HTTPBadRequest(text="person is missing")
    session = request.query.get("session", "").strip()
    voices = request.app[VOICES]
    try:
        if session:
            count = voices.stage(session, person, await request.read())
        else:
            count = await asyncio.to_thread(voices.enroll, person, await request.read())
    except ValueError as err:
        return web.json_response({"ok": False, "error": str(err)})
    except ImportError as err:
        raise web.HTTPServiceUnavailable(text=f"voice_unavailable: {err}") from err
    return web.json_response({"ok": True, "samples": count})


async def _identify(request: web.Request) -> web.Response:
    try:
        match = await asyncio.to_thread(request.app[VOICES].identify, await request.read())
    except ImportError as err:
        raise web.HTTPServiceUnavailable(text=f"voice_unavailable: {err}") from err
    return web.json_response({"person": match.person, "score": match.score, "utterance": match.utterance})


async def _correct(request: web.Request) -> web.Response:
    data = await request.json()
    ok = request.app[VOICES].correct(data.get("utterance"), str(data.get("person", "")))
    return web.json_response({"ok": ok})


async def _profiles(request: web.Request) -> web.Response:
    return web.json_response({"profiles": request.app[VOICES].summary()})


async def _forget_memory(request: web.Request) -> web.Response:
    """A new owner: forget the history, habits and suggestions (voices: DELETE /voice/profiles)."""
    request.app[BRAIN].forget_all()
    return web.json_response({"ok": True})


async def _forget(request: web.Request) -> web.Response:
    request.app[VOICES].forget(request.match_info.get("person"))
    return web.json_response({"ok": True})


async def _wakeword_sample(request: web.Request) -> web.Response:
    query = request.query
    person = query.get("person", "").strip()
    if not person:
        raise web.HTTPBadRequest(text="person is missing")
    try:
        path = await asyncio.to_thread(
            request.app[WAKEWORD].add,
            query.get("word", DEFAULT_WORD),
            query.get("kind", "positive"),
            person,
            await request.read(),
            None,
            query.get("session") or None,
        )
    except ValueError as err:
        return web.json_response({"ok": False, "error": str(err)})
    return web.json_response({"ok": True, "file": path.name})


async def _wakeword_samples(request: web.Request) -> web.Response:
    word = request.query.get("word", DEFAULT_WORD)
    if request.method == "DELETE":
        await asyncio.to_thread(request.app[WAKEWORD].delete, word)
        return web.json_response({"ok": True})
    return web.json_response(await asyncio.to_thread(request.app[WAKEWORD].summary, word))


async def _session(request: web.Request) -> web.Response:
    session = request.match_info["session"]
    word = request.query.get("word", DEFAULT_WORD)
    if request.method == "DELETE":
        request.app[VOICES].discard(session)
        await asyncio.to_thread(request.app[WAKEWORD].discard, word, session)
        return web.json_response({"ok": True})
    try:
        phrases = await asyncio.to_thread(request.app[VOICES].commit, session)
    except ImportError as err:
        raise web.HTTPServiceUnavailable(text=f"voice_unavailable: {err}") from err
    recordings = await asyncio.to_thread(request.app[WAKEWORD].commit, word, session)
    return web.json_response({"ok": True, "phrases": phrases, "recordings": recordings})


async def _optimize(request: web.Request) -> web.Response:
    optimizer = request.app[OPTIMIZER]
    if request.method == "GET":
        return web.json_response(optimizer.status(request.query.get("word", DEFAULT_WORD)))
    data = await request.json() if request.can_read_body else {}
    when = data.get("when", "night")
    if when not in ("night", "now"):
        raise web.HTTPBadRequest(text="when is night or now")
    try:
        return web.json_response(optimizer.start(data.get("word", DEFAULT_WORD), when))
    except RuntimeError as err:
        raise web.HTTPServiceUnavailable(text=str(err)) from err


async def _colab(request: web.Request) -> web.Response:
    optimizer = request.app[OPTIMIZER]
    word = request.query.get("word", DEFAULT_WORD)
    ticket = request.query.get("ticket", "")
    step = request.match_info["step"]
    try:
        if step == "package" and request.method == "GET":
            body = await asyncio.to_thread(optimizer.package, word, ticket)
            return web.Response(body=body, content_type="application/zip")
        if step == "progress" and request.method == "POST":
            data = await request.json()
            optimizer.colab_progress(word, ticket, float(data.get("progress") or 0), data.get("remaining"))
            return web.json_response({"ok": True})
        if step == "failed" and request.method == "POST":
            data = await request.json()
            optimizer.colab_failed(word, ticket, str(data.get("error") or "failed"))
            return web.json_response({"ok": True})
        if step == "result" and request.method == "POST":
            status = await asyncio.to_thread(optimizer.colab_result, word, ticket, await request.read())
            return web.json_response(status)
    except PermissionError as err:
        raise web.HTTPForbidden(text="ticket") from err
    except (ValueError, TypeError) as err:
        raise web.HTTPBadRequest(text=str(err)) from err
    raise web.HTTPNotFound()


async def _model(request: web.Request) -> web.Response:
    path = request.app[OPTIMIZER].model_file(request.query.get("word", DEFAULT_WORD), request.query.get("file", "json"))
    if path is None:
        raise web.HTTPNotFound()
    return web.FileResponse(path)


async def _housevoice(request: web.Request) -> web.Response:
    voice = request.app[HOUSEVOICE]
    if request.method == "GET":
        return web.json_response(voice.status())
    data = await request.json() if request.can_read_body else {}
    try:
        return web.json_response(voice.start(data.get("rooms"), data.get("people")))
    except RuntimeError as err:
        raise web.HTTPConflict(text=str(err)) from err


async def _housevoice_source(request: web.Request) -> web.Response:
    voice = request.app[HOUSEVOICE]
    if request.method == "DELETE":
        voice.forget_source()
        return web.json_response(voice.status())
    if request.query.get("builtin") == "1":
        voice.use_builtin()
        return web.json_response(voice.status())
    try:
        await asyncio.to_thread(
            voice.set_recording, await request.read(), request.query.get("name", ""), request.query.get("consent") == "1"
        )
    except ValueError as err:
        raise web.HTTPBadRequest(text=str(err)) from err
    return web.json_response(voice.status())


async def _housevoice_file(request: web.Request) -> web.Response:
    path = request.app[HOUSEVOICE].voice_file(request.query.get("file", "onnx"))
    if path is None:
        raise web.HTTPNotFound()
    return web.FileResponse(path)


async def _housevoice_colab(request: web.Request) -> web.Response:
    voice = request.app[HOUSEVOICE]
    ticket = request.query.get("ticket", "")
    step = request.match_info["step"]
    try:
        if step == "package" and request.method == "GET":
            return web.Response(body=await asyncio.to_thread(voice.package, ticket), content_type="application/zip")
        if step == "progress" and request.method == "POST":
            data = await request.json()
            voice.progress(ticket, str(data.get("stage") or ""), float(data.get("progress") or 0), data.get("remaining"), str(data.get("note") or ""))
            return web.json_response({"ok": True})
        if step == "failed" and request.method == "POST":
            data = await request.json()
            voice.failed(ticket, str(data.get("error") or "failed"))
            return web.json_response({"ok": True})
        if step == "result" and request.method == "POST":
            part, parts = int(request.query.get("part", "0")), int(request.query.get("parts", "1"))
            return web.json_response(await asyncio.to_thread(voice.result_part, ticket, part, parts, await request.read()))
    except PermissionError as err:
        raise web.HTTPForbidden(text="ticket") from err
    except (ValueError, TypeError) as err:
        raise web.HTTPBadRequest(text=str(err)) from err
    raise web.HTTPNotFound()


async def _nightly(app: web.Application) -> None:
    """Count the habits once a night."""
    brain = app[BRAIN]
    # Habits kept from before a restart are tonight's; counting at once would use a house Home Assistant has not sent yet.
    last_day = datetime.now(ZoneInfo(brain.house.time_zone)).date() if brain.habits else None
    while True:
        await asyncio.sleep(60)
        moment = datetime.now(ZoneInfo(brain.house.time_zone))
        if (moment.hour, moment.minute) >= HABITS_AT and last_day != moment.date():
            last_day = moment.date()
            try:
                brain.count_habits(time.time())
            except Exception:  # noqa: BLE001
                _LOGGER.exception("Could not count the habits")


def make_app(
    brain: Brain,
    token: str,
    voices: Voices | None = None,
    wakeword: WakeWordSamples | None = None,
    optimizer: Optimizer | None = None,
    housevoice: HouseVoice | None = None,
) -> web.Application:
    app = web.Application(middlewares=[_auth], client_max_size=8 * 1024 * 1024)
    app["token"] = token
    app[BRAIN] = brain
    app[VOICES] = voices or Voices(brain.store, _lazy(speechbrain_embedder))
    app[WAKEWORD] = wakeword or WakeWordSamples(brain.store.folder / "wakeword")
    app[OPTIMIZER] = optimizer or Optimizer(app[WAKEWORD].folder)
    app[HOUSEVOICE] = housevoice or HouseVoice(brain.store.folder / "housevoice")
    app.add_routes(
        [
            web.get("/health", _health),
            web.post("/pair", _pair),
            web.post("/house", _house),
            web.post("/events", _events),
            web.post("/history", _history),
            web.get("/suggestion", _suggestion),
            web.post("/feedback", _feedback),
            web.post("/answer", _answer),
            web.get("/habits", _habits),
            web.delete("/memory", _forget_memory),
            web.post("/voice/enroll", _enroll),
            web.post("/voice/identify", _identify),
            web.post("/voice/correct", _correct),
            web.get("/voice/profiles", _profiles),
            web.delete("/voice/profiles", _forget),
            web.delete("/voice/profiles/{person}", _forget),
            web.post("/wakeword/sample", _wakeword_sample),
            web.get("/wakeword/samples", _wakeword_samples),
            web.delete("/wakeword/samples", _wakeword_samples),
            web.post("/session/{session}/commit", _session),
            web.delete("/session/{session}", _session),
            web.post("/wakeword/optimize", _optimize),
            web.get("/wakeword/optimize", _optimize),
            web.get("/wakeword/model", _model),
            web.get("/wakeword/colab/{step}", _colab),
            web.post("/wakeword/colab/{step}", _colab),
            web.get("/housevoice", _housevoice),
            web.post("/housevoice/train", _housevoice),
            web.post("/housevoice/source", _housevoice_source),
            web.delete("/housevoice/source", _housevoice_source),
            web.get("/housevoice/voice", _housevoice_file),
            web.get("/housevoice/colab/{step}", _housevoice_colab),
            web.post("/housevoice/colab/{step}", _housevoice_colab),
            web.get("/samtal", _samtal),
            web.get("/samtal/ws", _samtal_ws),
        ]
    )

    async def background(app: web.Application):
        task = asyncio.create_task(_nightly(app))
        yield
        await app[OPTIMIZER].stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    app.cleanup_ctx.append(background)
    return app


def _lazy(make):
    """The voice model is loaded the first time it is needed, so the brain starts quickly without it."""
    loaded: list = []

    def embed(pcm: bytes) -> list[float]:
        if not loaded:
            loaded.append(make())
        return loaded[0](pcm)

    return embed


def ollama(url: str, model: str):
    """Ask Ollama on this computer for a suggestion as JSON."""

    async def ask(system: str, user: str) -> dict:
        async with ClientSession(timeout=ClientTimeout(total=120)) as session:
            async with session.post(f"{url.rstrip('/')}/api/chat", json=ollama_request(model, system, user)) as response:
                response.raise_for_status()
                return parse_ollama(await response.json())

    return ask


def run(db: str, token: str, ollama_url: str, model: str, host: str, port: int) -> None:
    store = Store(db)
    brain = Brain(store, ollama(ollama_url, model))
    app = make_app(brain, token)
    housevoice = app[HOUSEVOICE]
    app[ASSISTANT] = Assistant(
        Ear(), Mouth(store.folder / "piper", lambda: housevoice.voice_file("onnx")), Talk(ollama_url, model), model,
        lambda: brain.house.language,
    )
    # On a computer, the brain announces itself so THEsmartHome finds it (the app in Home Assistant uses Supervisor instead).
    app[PAIRING] = Pairing(store, token)

    async def announced(app: web.Application):
        zc = await advertise(port, __version__)
        yield
        if zc is not None:
            await zc.async_close()

    app.cleanup_ctx.append(announced)
    web.run_app(app, host=host, port=port)
