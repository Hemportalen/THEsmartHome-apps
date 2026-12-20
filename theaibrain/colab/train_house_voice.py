#!/usr/bin/env python3
"""Make the house's own voice in Google Colab: a natural voice that is as fast as Piper.

The notebook train_house_voice.ipynb runs this with the code Home Assistant showed.
Everything it makes is kept in Google Drive (THEsmartHome/husets-rost), so when
Colab stops a session, running the notebook again goes on where it stopped.

1. Fetches the source voice (a recording, or Chatterbox's own voice) and the
   house's own sentences from Home Assistant, with the code's ticket.
2. Adds ordinary Swedish sentences from Mozilla Common Voice (CC0), to cover every
   sound of the language.
3. Chatterbox Multilingual reads every sentence with the source voice. Whisper
   listens to each clip and throws away the ones that do not say what is written
   (Chatterbox sometimes repeats or skips words).
4. Trains a Piper voice (medium) on the clips, starting from a Swedish Piper
   checkpoint when there is one, else from another medium voice (the phonemes are
   shared). First a short trial, sent back at once to hear it; then the full
   training, which may take several sessions.
5. Sends the voice back to Home Assistant in parts, and says how far it has come.

Each part runs in its own Python environment (Chatterbox and Piper's trainer want
different versions of the same libraries).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

VOICE = "sv_SE-huset-medium"
PIPER_REPO = "https://github.com/OHF-Voice/piper1-gpl.git"
COMMON_VOICE = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/sv-SE/sentence-collector.txt"
CHECKPOINTS = "https://huggingface.co/api/datasets/rhasspy/piper-checkpoints/tree/main/{path}?recursive=true"
CHECKPOINT_FILE = "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/{path}"
# Where to start the training from: a Swedish voice first; any medium voice works (the phonemes are shared).
BASES = ["sv/sv_SE", "en/en_US/lessac/medium"]
COMMON_VOICE_COUNT = 1600
TRIAL_EPOCHS = 150
FULL_EPOCHS = 1000
BATCH_SIZE = 16
PART_SIZE = 3 * 1024 * 1024  # what one request to Home Assistant may carry
MAX_CER = 0.12  # Whisper's text may differ this much from the sentence (punctuation and case do not count)

DRIVE = Path("/content/drive/MyDrive")
WORK = (DRIVE / "THEsmartHome" / "husets-rost") if DRIVE.exists() else Path("/content/husets-rost") if Path("/content").exists() else Path("husets-rost")
ENVS = Path("/content/envs") if Path("/content").exists() else WORK / "envs"


class HomeAssistant:
    """The way back to Home Assistant, with the ticket."""

    def __init__(self, code: str) -> None:
        padded = code.strip() + "=" * (-len(code.strip()) % 4)
        try:
            data = json.loads(base64.urlsafe_b64decode(padded))
            self.url, self.ticket = data["url"].rstrip("/"), data["ticket"]
        except Exception as err:  # noqa: BLE001
            raise SystemExit("Koden stämmer inte. Kopiera den igen från aviseringen i Home Assistant.") from err
        if data.get("kind") != "voice":
            raise SystemExit("Det här är koden för väckningsordet. Använd koden för husets röst.")

    def _url(self, step: str, extra: str = "") -> str:
        return f"{self.url}/api/thesmarthome/housevoice/{step}?ticket={self.ticket}{extra}"

    def _send(self, step: str, body: bytes, content_type: str, extra: str = "", timeout: float = 120) -> dict:
        request = urllib.request.Request(self._url(step, extra), data=body, method="POST", headers={"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as err:
            if err.code == 403:
                raise SystemExit("Home Assistant tar inte emot koden längre. Tryck på Träna husets röst igen.") from err
            raise

    def package(self) -> bytes:
        try:
            with urllib.request.urlopen(self._url("package"), timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code == 403:
                raise SystemExit("Home Assistant tar inte emot koden längre. Tryck på Träna husets röst igen.") from err
            raise

    def progress(self, stage: str, share: float, note: str = "", remaining: float | None = None) -> None:
        print(f"[{stage} {share:4.0%}] {note}", flush=True)
        body = {"stage": stage, "progress": round(share, 3), "note": note}
        if remaining is not None:
            body["remaining"] = round(remaining)
        try:
            self._send("progress", json.dumps(body).encode(), "application/json")
        except SystemExit:
            raise
        except Exception as err:  # noqa: BLE001 - the work goes on even if Home Assistant missed one
            print(f"(Kunde inte säga till Home Assistant hur långt det har kommit: {err})", flush=True)

    def failed(self, error: str) -> None:
        try:
            self._send("failed", json.dumps({"error": error[-300:]}).encode(), "application/json")
        except BaseException:  # noqa: BLE001
            pass

    def result(self, body: bytes) -> dict:
        parts = max(1, -(-len(body) // PART_SIZE))
        answer: dict = {}
        for n in range(parts):
            chunk = body[n * PART_SIZE:(n + 1) * PART_SIZE]
            for attempt in range(4):
                try:
                    answer = self._send("result", chunk, "application/octet-stream", f"&part={n}&parts={parts}", timeout=300)
                    break
                except SystemExit:
                    raise
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
            print(f"Skickat del {n + 1} av {parts}", flush=True)
        return answer


def run(*args: str | Path, env: dict | None = None, cwd: Path | None = None) -> None:
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([str(a) for a in args], check=True, env=env, cwd=cwd)


def stream(*args: str | Path, on_line=None, cwd: Path | None = None) -> None:
    """Run a command and hand each line of its output to on_line (for the progress)."""
    print("$", " ".join(map(str, args)), flush=True)
    process = subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if on_line:
            on_line(line)
    if process.wait() != 0:
        raise RuntimeError(f"{Path(str(args[0])).name} stoppade ({process.returncode})")


# ------------------------------------------------------------------ setup


def setup() -> tuple[Path, Path]:
    """espeak-ng, and one environment for Chatterbox and Whisper, one for Piper's trainer."""
    if shutil.which("espeak-ng") is None:
        run("apt-get", "-qq", "install", "-y", "espeak-ng", "build-essential", "cmake", "ninja-build")
    if shutil.which("uv") is None:
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
    cb, piper = ENVS / "chatterbox", ENVS / "piper"
    if not (cb / "bin" / "python").exists():
        run("uv", "venv", "-q", "--python", "3.11", cb)
        run("uv", "pip", "install", "-q", "--python", cb / "bin" / "python",
            "chatterbox-tts", "setuptools<81", "faster-whisper", "soundfile", "torchaudio")
    if not (piper / "bin" / "python").exists():
        src = ENVS / "piper1-gpl"
        if not src.exists():
            run("git", "clone", "-q", "--depth", "1", PIPER_REPO, src)
        run("git", "-C", src, "log", "-1", "--format=Piper %h %cs")
        run("uv", "venv", "-q", "--python", "3.11", piper)
        run("uv", "pip", "install", "-q", "--python", piper / "bin" / "python", "-e", f"{src}[train]")
        run("bash", "build_monotonic_align.sh", cwd=src)
    return cb / "bin" / "python", piper / "bin" / "python"


# ------------------------------------------------------------------ what to say


def fetch(ha: HomeAssistant) -> dict:
    """The source voice and the house's sentences, once (they are in Google Drive after that)."""
    folder = WORK / "package"
    if not (folder / "info.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(ha.package())) as zipped:
            zipped.extractall(folder)
    return json.loads((folder / "info.json").read_text(encoding="utf-8"))


def sentences() -> list[str]:
    """The house's own sentences and a share of Common Voice's, fixed once so a new session reads the same ones."""
    path = WORK / "sentences.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").splitlines()
    house = (WORK / "package" / "house_sentences.txt").read_text(encoding="utf-8").splitlines()
    with urllib.request.urlopen(COMMON_VOICE, timeout=120) as response:
        common = response.read().decode("utf-8").splitlines()
    fit = [s.strip() for s in common if 4 <= len(s.split()) <= 18 and not re.search(r"[0-9\"()\[\]{}<>/#@&*_=+]", s)]
    random.Random(11).shuffle(fit)
    chosen = [s for s in house if s.strip()] + fit[:COMMON_VOICE_COUNT]
    path.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return chosen


# ------------------------------------------------------------------ the recordings

DATASET_WORKER = r'''
import json, re, sys, time, unicodedata
from pathlib import Path
import torch, torchaudio, soundfile as sf

work, max_cer = Path(sys.argv[1]), float(sys.argv[2])
lines = (work / "sentences.txt").read_text(encoding="utf-8").splitlines()
wavs = work / "wavs"; wavs.mkdir(exist_ok=True)
done_path = work / "done.jsonl"
done = {}
if done_path.exists():
    for row in done_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(row); done[item["id"]] = item

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from faster_whisper import WhisperModel
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
source = work / "package" / "source.wav"
if source.exists():
    tts.prepare_conditionals(str(source))
asr = WhisperModel("large-v3", device="cuda", compute_type="float16")

def norm(text):
    text = unicodedata.normalize("NFC", text.lower())
    return re.sub(r"[^a-zåäöéü ]+", "", re.sub(r"\s+", " ", text)).strip()

def cer(a, b):
    a, b = norm(a), norm(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(a))

started, made = time.time(), 0
with done_path.open("a", encoding="utf-8") as log:
    for n, text in enumerate(lines):
        key = f"h{n:05d}"
        if key in done:
            continue
        item = {"id": key, "text": text, "ok": False}
        for attempt in range(2):  # a second try with another seed when Whisper does not agree
            torch.manual_seed(1000 + n * 7 + attempt)
            wav = tts.generate(text, language_id="sv", exaggeration=0.5, cfg_weight=0.5)
            audio = torchaudio.functional.resample(wav.float().cpu(), tts.sr, 22050).squeeze(0).numpy()
            seconds = len(audio) / 22050
            audio16 = torchaudio.functional.resample(wav.float().cpu(), tts.sr, 16000).squeeze(0).numpy()  # what Whisper takes
            heard = " ".join(s.text for s in asr.transcribe(audio16, language="sv", beam_size=1, vad_filter=False)[0])
            item.update(cer=round(cer(text, heard), 3), seconds=round(seconds, 2), heard=heard.strip())
            rate = len(norm(text)) / max(seconds, 0.1)
            if item["cer"] <= max_cer and 5 <= rate <= 25:
                sf.write(wavs / f"{key}.wav", audio, 22050, subtype="PCM_16")
                item["ok"] = True
                break
        log.write(json.dumps(item, ensure_ascii=False) + "\n"); log.flush()
        made += 1
        left = sum(1 for i in range(n + 1, len(lines)) if f"h{i:05d}" not in done)
        per = (time.time() - started) / made
        print(f"progress {(n + 1) / len(lines):.4f} {left * per:.0f} {'ok' if item['ok'] else 'bort'} {text[:60]}", flush=True)
'''


def dataset(ha: HomeAssistant, cb_python: Path, lines: list[str]) -> dict:
    worker = WORK / "dataset_worker.py"
    worker.write_text(DATASET_WORKER, encoding="utf-8")
    last = [0.0]

    def on_line(line: str) -> None:
        if line.startswith("progress "):
            parts = line.split(maxsplit=3)
            share, remaining = float(parts[1]), float(parts[2])
            if share - last[0] >= 0.02 or share >= 1:
                last[0] = share
                ha.progress("dataset", share, parts[3].strip() if len(parts) > 3 else "", remaining)

    stream(cb_python, worker, WORK, str(MAX_CER), on_line=on_line)
    rows = [json.loads(r) for r in (WORK / "done.jsonl").read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if r["ok"]]
    with (WORK / "metadata.csv").open("w", encoding="utf-8") as out:
        for r in kept:
            out.write(f"{r['id']}.wav|{r['text']}\n")
    hours = sum(r["seconds"] for r in kept) / 3600
    print(f"{len(kept)} av {len(rows)} meningar godkända av Whisper, {hours:.1f} timmar tal", flush=True)
    if len(kept) < 300:
        raise SystemExit(f"Bara {len(kept)} inspelningar blev godkända. Prova en tydligare inspelning av rösten.")
    return {"clips": len(kept), "hours": round(hours, 2), "kept_share": round(len(kept) / max(1, len(rows)), 3)}


# ------------------------------------------------------------------ the training


def base_checkpoint() -> Path:
    """A medium Piper checkpoint to start from: a Swedish one if there is one."""
    target = WORK / "base.ckpt"
    if target.exists():
        return target
    for path in BASES:
        try:
            with urllib.request.urlopen(CHECKPOINTS.format(path=path), timeout=60) as response:
                files = json.loads(response.read())
        except Exception as err:  # noqa: BLE001
            print(f"(Inga checkpoints under {path}: {err})", flush=True)
            continue
        ckpts = sorted(f["path"] for f in files if f.get("type") == "file" and f["path"].endswith(".ckpt") and "/medium/" in f["path"])
        if ckpts:
            print(f"Börjar från {ckpts[0]}", flush=True)
            urllib.request.urlretrieve(CHECKPOINT_FILE.format(path=ckpts[0]), target)
            return target
    raise SystemExit("Hittade ingen Piper-checkpoint att börja från.")


def last_checkpoint() -> Path | None:
    found = sorted((WORK / "train").glob("lightning_logs/version_*/checkpoints/last.ckpt"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def epochs_done() -> int:
    marker = WORK / "epochs.txt"
    return int(marker.read_text()) if marker.exists() else 0


def train(ha: HomeAssistant, piper_python: Path, epochs: int, stage_share: tuple[float, float]) -> Path:
    """Train to the given number of epochs, going on from the last checkpoint in Google Drive."""
    resume = last_checkpoint()
    args = [
        piper_python, "-m", "piper.train", "fit",
        "--data.voice_name", VOICE,
        "--data.csv_path", WORK / "metadata.csv",
        "--data.audio_dir", WORK / "wavs",
        "--model.sample_rate", "22050",
        "--data.espeak_voice", "sv",
        "--data.cache_dir", WORK / "cache",
        "--data.config_path", WORK / f"{VOICE}.onnx.json",
        "--data.batch_size", str(BATCH_SIZE),
        "--trainer.max_epochs", str(epochs),
        "--trainer.default_root_dir", WORK / "train",
    ]
    args += ["--ckpt_path", resume] if resume else ["--model.warmstart_ckpt", base_checkpoint()]
    low, high = stage_share
    started, first = time.time(), [None]

    def on_line(line: str) -> None:
        found = re.search(r"Epoch (\d+)", line)
        if not found:
            return
        epoch = int(found.group(1))
        if epoch <= epochs_done():
            return
        (WORK / "epochs.txt").write_text(str(epoch))
        first[0] = first[0] or epoch
        per = (time.time() - started) / max(1, epoch - first[0] + 1)
        ha.progress("train", low + (high - low) * epoch / epochs, f"Epok {epoch} av {epochs}", (epochs - epoch) * per)

    stream(*args, on_line=on_line)
    ckpt = last_checkpoint()
    if ckpt is None:
        raise RuntimeError("Träningen sparade ingen checkpoint")
    return ckpt


def export(piper_python: Path, ckpt: Path, info: dict, trial: bool) -> bytes:
    out = WORK / "export"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    run(piper_python, "-m", "piper.train.export_onnx", "--checkpoint", ckpt, "--output-file", out / f"{VOICE}.onnx")
    shutil.copy2(WORK / f"{VOICE}.onnx.json", out / f"{VOICE}.onnx.json")
    result = {**info, "epochs": epochs_done(), "trial": trial}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.write(out / f"{VOICE}.onnx", f"{VOICE}.onnx")
        zipped.write(out / f"{VOICE}.onnx.json", f"{VOICE}.onnx.json")
        zipped.writestr("result.json", json.dumps(result))
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", required=True, help="koden från aviseringen i Home Assistant")
    parser.add_argument("--trial-epochs", type=int, default=TRIAL_EPOCHS)
    parser.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    args = parser.parse_args()
    ha = HomeAssistant(args.code)
    WORK.mkdir(parents=True, exist_ok=True)
    print(f"Sparar allt i {WORK}", flush=True)
    try:
        cb_python, piper_python = setup()
        info = fetch(ha)
        lines = sentences()
        stats_path = WORK / "dataset.json"
        if not stats_path.exists():
            stats_path.write_text(json.dumps(dataset(ha, cb_python, lines)))
        stats = json.loads(stats_path.read_text())
        if not (WORK / "trial_sent").exists():
            ckpt = train(ha, piper_python, args.trial_epochs, (0.0, 0.15))
            answer = ha.result(export(piper_python, ckpt, stats, trial=True))
            (WORK / "trial_sent").write_text(str(answer.get("version")))
            print("En första version av rösten är skickad till Home Assistant, så att du kan lyssna på den.", flush=True)
        ckpt = train(ha, piper_python, args.epochs, (0.15, 1.0))
        answer = ha.result(export(piper_python, ckpt, stats, trial=False))
    except SystemExit as err:
        ha.failed(str(err))
        raise
    except BaseException as err:
        ha.failed(f"{type(err).__name__}: {err}")
        traceback.print_exc()
        raise SystemExit(f"Det stannade: {err}. Kör anteckningsboken igen, så fortsätter den där den slutade.") from err
    print(flush=True)
    print(f"Klart! Husets röst är version {answer.get('version')} och används nu i Home Assistant.", flush=True)


if __name__ == "__main__":
    main()
