"""The house's own voice: one natural Swedish voice for every assistant in the house.

Assist, the conversation assistant and the full-duplex conversation all speak with
the same voice. It has to sound natural and still be as fast as Piper (about 0.2 s
a sentence), so it is made in two steps, in Google Colab (an NVIDIA graphics card
is needed):

1. A source voice is chosen: a short recording (12–60 s) of someone who has said
   yes to it, or Chatterbox's own voice. It is kept here, and only leaves the house
   when it is sent to the training.
2. "Train" makes a ticket. Home Assistant shows a link to the notebook and a code.
3. The notebook fetches the source and the house's own sentences (package), adds
   ordinary Swedish sentences (Mozilla Common Voice, CC0), lets Chatterbox
   Multilingual read them all with the source voice, throws away what Whisper does
   not hear as written, and trains a Piper voice (medium) on the rest, starting
   from a Swedish Piper voice. It keeps its work in the person's Google Drive, so a
   session that stops goes on from there in the next one.
4. It says how far it has come (progress: stage "dataset" or "train") and sends the
   voice back in parts (result?part=&parts=), because the voice is about 60 MB and
   a request may be at most a few MB. The last part puts it together.
5. The voice is kept as a version (voice/v1, v2 ...). Home Assistant fetches it
   (GET /housevoice/voice?file=onnx|json), puts it in Piper and makes it the voice of
   every assistant; the conversation server on this computer uses the same file.

The state is kept on disk, because the training takes many hours and the brain may
restart meanwhile.
"""

from __future__ import annotations

import hmac
import io
import json
import logging
import secrets
import shutil
import time
import wave
import zipfile
from pathlib import Path
from typing import Any

from .sentences import house_sentences

_LOGGER = logging.getLogger(__name__)
VOICE_NAME = "sv_SE-huset-medium"
TICKET_DAYS = 14  # the training may take many Colab sessions
MIN_SECONDS, MAX_SECONDS = 12, 60
MAX_PARTS = 64
STAGES = ("dataset", "train")
BUILTIN = "chatterbox"


class HouseVoice:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = self._load()

    # -------------------------------------------------------------- state on disk

    @property
    def _state_file(self) -> Path:
        return self.folder / "state.json"

    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return {"state": "idle"}

    def _save(self) -> None:
        self._state_file.write_text(json.dumps(self.state))

    # -------------------------------------------------------------- the source voice

    @property
    def _source_file(self) -> Path:
        return self.folder / "source.wav"

    def source(self) -> dict[str, Any]:
        info = self._load_json(self.folder / "source.json") or {}
        if info.get("kind") == "recording" and not self._source_file.exists():
            info = {}
        return info or {"kind": None}

    def set_recording(self, body: bytes, name: str, consent: bool) -> dict[str, Any]:
        """A recording of the voice to copy: a wav file, or 16 kHz 16-bit mono PCM."""
        if not consent:
            raise ValueError("consent")
        wav = body if body[:4] == b"RIFF" else _wav(body, 16000)
        try:
            with wave.open(io.BytesIO(wav)) as w:
                seconds = w.getnframes() / float(w.getframerate())
                if w.getsampwidth() != 2:
                    raise ValueError("16-bit audio only")
        except (wave.Error, EOFError) as err:
            raise ValueError("not audio") from err
        if seconds < MIN_SECONDS:
            raise ValueError("too_short")
        if seconds > MAX_SECONDS:
            raise ValueError("too_long")
        self._source_file.write_bytes(wav)
        info = {"kind": "recording", "name": name.strip()[:60] or "Inspelning", "seconds": round(seconds, 1), "at": time.time(), "consent": True}
        (self.folder / "source.json").write_text(json.dumps(info))
        return info

    def use_builtin(self) -> dict[str, Any]:
        self._source_file.unlink(missing_ok=True)
        info = {"kind": BUILTIN, "name": "Chatterbox", "at": time.time()}
        (self.folder / "source.json").write_text(json.dumps(info))
        return info

    def forget_source(self) -> None:
        self._source_file.unlink(missing_ok=True)
        (self.folder / "source.json").unlink(missing_ok=True)

    # -------------------------------------------------------------- versions

    def current(self) -> dict[str, Any] | None:
        return self._load_json(self.folder / "voice" / "current.json")

    def voice_file(self, kind: str) -> Path | None:
        """The voice in use: kind onnx or json."""
        current = self.current()
        if not current or kind not in ("onnx", "json"):
            return None
        name = f"{VOICE_NAME}.onnx" + (".json" if kind == "json" else "")
        path = self.folder / "voice" / f"v{current['version']}" / name
        return path if path.exists() else None

    # -------------------------------------------------------------- status

    def status(self) -> dict[str, Any]:
        if self.state.get("ticket") and time.time() - self.state.get("started", 0) > TICKET_DAYS * 86400:
            self.state = {"state": "failed", "error": "colab_expired", "finished": time.time()}
            self._save()
        status = {k: v for k, v in self.state.items() if k != "parts"}
        current = self.current()
        status["voice"] = VOICE_NAME
        status["version"] = current["version"] if current else None
        status["source"] = self.source()
        return status

    def busy(self) -> bool:
        return bool(self.state.get("ticket")) and self.state.get("state") in ("colab", "running")

    # -------------------------------------------------------------- training in Google Colab

    def start(self, rooms: list[str] | None = None, people: list[str] | None = None) -> dict[str, Any]:
        if self.busy():
            return self.status()
        if not self.source().get("kind"):
            raise RuntimeError("no_source")
        self.state = {
            "state": "colab",
            "stage": "dataset",
            "started": time.time(),
            "progress": 0.0,
            "ticket": secrets.token_urlsafe(24),
            "rooms": list(rooms or [])[:40],
            "people": list(people or [])[:20],
        }
        self._save()
        return self.status()

    def _check(self, ticket: str) -> None:
        current = str(self.state.get("ticket") or "")
        if not current or not ticket or not hmac.compare_digest(current, ticket):
            raise PermissionError("ticket")

    def package(self, ticket: str) -> bytes:
        """What the notebook needs: the source voice and the house's own sentences, as a zip."""
        self._check(ticket)
        source = self.source()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipped:
            if source.get("kind") == "recording":
                zipped.write(self._source_file, "source.wav")
            sentences = house_sentences(rooms=self.state.get("rooms"), people=self.state.get("people"))
            zipped.writestr("house_sentences.txt", "\n".join(sentences) + "\n")
            info = {"voice": VOICE_NAME, "language": "sv", "espeak_voice": "sv", "source": source.get("kind")}
            zipped.writestr("info.json", json.dumps(info, ensure_ascii=False))
        return buffer.getvalue()

    def progress(self, ticket: str, stage: str, progress: float, remaining: float | None = None, note: str = "") -> None:
        self._check(ticket)
        if stage not in STAGES:
            raise ValueError("stage")
        self.state.update(
            state="running", stage=stage, progress=min(1.0, max(0.0, float(progress))), updated=time.time(), note=str(note)[:200]
        )
        if remaining is not None:
            self.state["remaining"] = float(remaining)
        self._save()

    def failed(self, ticket: str, error: str) -> None:
        """A session stopped with an error. The ticket stays valid: the next session goes on from Google Drive."""
        self._check(ticket)
        self.state.update(state="running", error=str(error)[:300], updated=time.time())
        self._save()

    def result_part(self, ticket: str, part: int, parts: int, body: bytes) -> dict[str, Any]:
        """One part of the voice (a zip: <voice>.onnx, <voice>.onnx.json, result.json). The last part puts it together."""
        self._check(ticket)
        if not 1 <= parts <= MAX_PARTS or not 0 <= part < parts:
            raise ValueError("part")
        incoming = self.folder / "incoming"
        if part == 0:
            shutil.rmtree(incoming, ignore_errors=True)
        incoming.mkdir(parents=True, exist_ok=True)
        (incoming / f"{part:03d}").write_bytes(body)
        if part < parts - 1:
            return {"ok": True, "part": part}
        missing = [n for n in range(parts) if not (incoming / f"{n:03d}").exists()]
        if missing:
            raise ValueError(f"missing parts {missing}")
        data = b"".join((incoming / f"{n:03d}").read_bytes() for n in range(parts))
        shutil.rmtree(incoming, ignore_errors=True)
        return self._keep(data)

    def _keep(self, data: bytes) -> dict[str, Any]:
        onnx, config = f"{VOICE_NAME}.onnx", f"{VOICE_NAME}.onnx.json"
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zipped:
                names = set(zipped.namelist())
                if onnx not in names or config not in names:
                    raise ValueError("the zip has no voice")
                files = {name: zipped.read(name) for name in (onnx, config, "result.json") if name in names}
        except zipfile.BadZipFile as err:
            raise ValueError("not a zip") from err
        try:
            json.loads(files[config])
        except ValueError as err:
            raise ValueError("the voice's json is broken") from err
        try:
            result = json.loads(files.get("result.json") or b"{}")
        except ValueError:
            result = {}
        version = ((self.current() or {}).get("version") or 0) + 1
        target = self.folder / "voice" / f"v{version}"
        target.mkdir(parents=True, exist_ok=True)
        (target / onnx).write_bytes(files[onnx])
        (target / config).write_bytes(files[config])
        keep = {k: result[k] for k in ("epochs", "clips", "hours", "kept_share", "trial") if k in result}
        current = {"version": version, "at": time.time(), "source": self.source().get("name"), **keep}
        (self.folder / "voice" / "current.json").write_text(json.dumps(current))
        # A trial (a short first training, to hear it) keeps the ticket, so the full training can follow.
        if result.get("trial"):
            self.state.update(state="running", stage="train", trial_version=version, updated=time.time())
        else:
            self.state = {"state": "done", "finished": time.time(), **keep}
        self._save()
        return self.status()

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any] | None:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None


def _wav(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buffer.getvalue()
