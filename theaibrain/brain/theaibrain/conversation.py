"""The conversation assistant in full duplex: talk with the house as with a person.

You talk; it listens all the time, also while it answers, so you can talk over it
and it stops. Everything runs on the brain's computer, without the internet:

    your voice -> Whisper (speech to text) -> Ollama (the answer, streamed)
               -> Piper (the house's voice, one sentence at a time) -> the speaker

The house's voice is the one every assistant has (housevoice.py): the house's own
when it has been trained, until then Alma with the house's tempo and liveliness,
the same as Piper in Home Assistant.

    GET /samtal       the conversation page (in a browser on this computer:
                      http://localhost:8765/samtal; elsewhere with ?token=)
    GET /samtal/ws    the conversation itself, a WebSocket:
        in:  binary   16 kHz 16-bit mono PCM, 20 ms frames, while you talk
             {"t": "start"}    you started talking: what it was saying stops
             {"t": "end"}      you stopped: answer what you said
             {"t": "cancel"}   it was only a sound
             {"t": "sample", "text": ...}   say this (to hear the voice)
             {"t": "reset"}    a new conversation
        out: {"t": "hello", "model", "voice"}, {"t": "heard", "text", "stt_ms"},
             {"t": "nothing"}, {"t": "text", "text"} (shown before it is said),
             {"t": "say", "text", "tts_ms"} followed by the sentence as a wav (binary),
             {"t": "done", "stt_ms", "llm_first_ms", "total_ms"}, {"t": "error", "text"}

The browser does the listening (echo cancellation, when you start and stop); the
brain only hears what you said. Needs the extra "conversation": piper-tts and
mlx-whisper on a Mac with Apple silicon, faster-whisper elsewhere.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
from pathlib import Path
import platform
import re
import time
from typing import Any
import wave

from aiohttp import ClientSession, ClientTimeout

_LOGGER = logging.getLogger(__name__)

STANDARD_VOICE = "sv_SE-alma-medium"
# The house's tempo and liveliness for Alma, chosen by ear (Home Assistant's Piper app gets the same).
HOUSE_TUNE = {"length_scale": 1.11, "noise_scale": 1.0, "noise_w": 1.2}
MLX_WHISPER = "mlx-community/whisper-large-v3-turbo"
FASTER_WHISPER = "large-v3-turbo"
SYSTEM = (
    "Du är husets röst och pratar med familjen i ett vanligt samtal. Svara på svenska, kort och naturligt, "
    "som i ett samtal: oftast en eller två meningar. Inga listor, rubriker, emojis eller markdown. "
    "Skriv tal och klockslag så som de sägs."
)
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
HISTORY = 12  # what the model remembers of the conversation, in turns
LONG = 140  # a sentence this long without a full stop is said up to its last comma


def ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class Ear:
    """Whisper: on the Mac's graphics (MLX) with Apple silicon, faster-whisper elsewhere. Loaded when first needed."""

    def __init__(self) -> None:
        self._run: Callable[[Any], str] | None = None

    def _load(self) -> Callable[[Any], str]:
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            import mlx_whisper  # noqa: PLC0415

            def run(audio) -> str:
                out = mlx_whisper.transcribe(audio, path_or_hf_repo=MLX_WHISPER, language="sv", condition_on_previous_text=False)
                return str(out.get("text") or "")

            return run
        from faster_whisper import WhisperModel  # noqa: PLC0415

        model = WhisperModel(FASTER_WHISPER, compute_type="int8")

        def run(audio) -> str:
            segments, _ = model.transcribe(audio, language="sv", condition_on_previous_text=False, vad_filter=False)
            return "".join(s.text for s in segments)

        return run

    def __call__(self, pcm16: bytes) -> str:
        import numpy as np  # noqa: PLC0415

        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < 1600:  # under 0.1 s
            return ""
        if self._run is None:
            self._run = self._load()
        return self._run(audio).strip()


class Mouth:
    """Piper with the house's voice: its own when trained, else Alma with the house's tempo and liveliness."""

    def __init__(self, folder: Path, house_voice: Callable[[], Path | None]) -> None:
        self.folder = folder
        self.house_voice = house_voice
        self._loaded: tuple[Path, Any] | None = None

    def voice(self) -> tuple[str, Any, dict]:
        from piper_tts import PiperVoice  # noqa: PLC0415

        own = self.house_voice()
        if own is not None:
            path, tune = own, {}
        else:
            path, tune = self.folder / f"{STANDARD_VOICE}.onnx", HOUSE_TUNE
            if not path.exists():
                from piper_tts.download_voices import download_voice  # noqa: PLC0415

                self.folder.mkdir(parents=True, exist_ok=True)
                download_voice(STANDARD_VOICE, self.folder)
        if self._loaded is None or self._loaded[0] != path:
            self._loaded = (path, PiperVoice.load(path))
        return path.stem, self._loaded[1], tune

    def name(self) -> str:
        own = self.house_voice()
        return own.stem if own is not None else STANDARD_VOICE

    def __call__(self, text: str) -> bytes:
        from piper_tts import SynthesisConfig  # noqa: PLC0415

        _, voice, tune = self.voice()
        syn = SynthesisConfig(
            length_scale=tune.get("length_scale"), noise_scale=tune.get("noise_scale"), noise_w_scale=tune.get("noise_w")
        )
        pcm, rate = bytearray(), 22050
        for chunk in voice.synthesize(text, syn):
            rate = chunk.sample_rate
            pcm += chunk.audio_int16_bytes
        return wav_bytes(bytes(pcm), rate)


class Talk:
    """The answer from Ollama, streamed, without the model's thinking."""

    def __init__(self, url: str, model: str) -> None:
        self.url, self.model = url.rstrip("/"), model

    async def __call__(self, messages: list[dict]) -> AsyncIterator[str]:
        body = {
            "model": self.model, "messages": messages, "stream": True, "think": False, "keep_alive": "60m",
            "options": {"temperature": 0.6, "num_predict": 200},
        }
        async with ClientSession(timeout=ClientTimeout(total=120, sock_read=60)) as session:
            async with session.post(f"{self.url}/api/chat", json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f"Ollama svarade {response.status}: {(await response.text())[:200]}")
                async for line in response.content:
                    if not line.strip():
                        continue
                    part = json.loads(line)
                    piece = (part.get("message") or {}).get("content") or ""
                    if piece:
                        yield piece
                    if part.get("done"):
                        return


class Assistant:
    """What every conversation shares: the ear, the voice, the model, and a thread each for the heavy work."""

    def __init__(self, ear: Callable[[bytes], str], mouth: Callable[[str], bytes], talk: Callable, model: str) -> None:
        self.ear, self.mouth, self.talk, self.model = ear, mouth, talk, model
        self.ear_pool = ThreadPoolExecutor(1, thread_name_prefix="whisper")
        self.mouth_pool = ThreadPoolExecutor(1, thread_name_prefix="piper")

    def voice_name(self) -> str:
        name = getattr(self.mouth, "name", None)
        return name() if callable(name) else "piper"

    def system(self) -> str:
        now = time.localtime()
        return f"{SYSTEM} Klockan är {now.tm_hour}.{now.tm_min:02d}."


class Conversation:
    """One browser tab: what was said, and the answer being spoken now (stopped when you talk over it)."""

    def __init__(self, assistant: Assistant, send_json: Callable, send_bytes: Callable) -> None:
        self.assistant = assistant
        self.send_json, self.send_bytes = send_json, send_bytes
        self.history: list[dict] = []
        self.audio = bytearray()
        self.task: asyncio.Task | None = None

    def cancel(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()

    async def handle(self, data: dict) -> None:
        kind = data.get("t")
        if kind == "start":
            self.cancel()
            self.audio = bytearray()
        elif kind == "end":
            pcm, self.audio = bytes(self.audio), bytearray()
            self.cancel()
            self.task = asyncio.create_task(self.answer(pcm))
        elif kind == "cancel":
            self.audio = bytearray()
        elif kind == "sample":
            text = str(data.get("text") or "").strip()[:400] or "Hej! Så här låter jag. Vill du att jag tänder lamporna i köket?"
            self.cancel()
            self.task = asyncio.create_task(self.sample(text))
        elif kind == "reset":
            self.cancel()
            self.history.clear()

    async def sample(self, text: str) -> None:
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            wav = await loop.run_in_executor(self.assistant.mouth_pool, self.assistant.mouth, text)
        except Exception as err:  # noqa: BLE001 - shown on the page
            _LOGGER.exception("The voice could not speak")
            await self.send_json({"t": "error", "text": f"Rösten: {err}"})
            return
        await self.send_json({"t": "say", "text": "(provlyssning)", "tts_ms": ms(t0)})
        await self.send_bytes(wav)

    async def answer(self, pcm: bytes) -> None:
        a, loop = self.assistant, asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            text = await loop.run_in_executor(a.ear_pool, a.ear, pcm)
        except Exception as err:  # noqa: BLE001
            _LOGGER.exception("Whisper could not listen")
            await self.send_json({"t": "error", "text": f"Whisper: {err}"})
            return
        stt_ms = ms(t0)
        if len(text) < 2:
            await self.send_json({"t": "nothing", "stt_ms": stt_ms})
            return
        await self.send_json({"t": "heard", "text": text, "stt_ms": stt_ms})
        self.history.append({"role": "user", "content": text})
        messages = [{"role": "system", "content": a.system()}, *self.history[-HISTORY:]]
        said, buf, first_token = "", "", None

        async def speak(sentence: str) -> None:
            sentence = sentence.strip()
            if not re.search(r"\w", sentence):
                return
            t1 = time.perf_counter()
            await self.send_json({"t": "text", "text": sentence})  # shown at once; the voice follows
            wav = await loop.run_in_executor(a.mouth_pool, a.mouth, sentence)
            await self.send_json({"t": "say", "text": sentence, "tts_ms": ms(t1)})
            await self.send_bytes(wav)

        try:
            async for piece in a.talk(messages):
                if first_token is None:
                    first_token = ms(t0) - stt_ms
                buf += piece
                said += piece
                parts = SENTENCE_END.split(buf)
                # Every finished sentence is said at once; a long one without a full stop up to a comma.
                for sentence in parts[:-1]:
                    await speak(sentence)
                buf = parts[-1]
                if len(buf) > LONG and "," in buf:
                    head, _, buf = buf.rpartition(",")
                    await speak(head + ",")
            await speak(buf)
            self.history.append({"role": "assistant", "content": said.strip()})
            await self.send_json({"t": "done", "stt_ms": stt_ms, "llm_first_ms": first_token, "total_ms": ms(t0)})
        except asyncio.CancelledError:
            # Talked over: keep what was said up to there, so the conversation goes on from it.
            if said.strip():
                self.history.append({"role": "assistant", "content": said.strip() + " …"})
            raise
        except Exception as err:  # noqa: BLE001 - shown on the page
            _LOGGER.exception("The answer failed")
            await self.send_json({"t": "error", "text": str(err)})
