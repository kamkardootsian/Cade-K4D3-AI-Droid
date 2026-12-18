"""
tts_backend.py

Text-to-speech backend for K4D3 ("Cade"), built for low latency.

How it stays fast:
    - OpenAI TTS is requested as raw PCM (24 kHz, 16-bit, mono) with a
      *streaming* response, and the bytes are piped straight into `aplay`
      as they arrive. Playback starts after the first few KB, not after the
      whole file is synthesized and written to disk.
    - SpeechStream lets the caller feed text sentence-by-sentence while the
      LLM is still generating. A fetch thread synthesizes sentence N+1 while
      sentence N is still playing, so there are no gaps between sentences.
    - Fixed phrases ("I'm here...", "going into standby") can be cached to
      disk with speak_cached() so they play instantly.

Fallback (optional):
    - Piper TTS via CLI, if installed and configured (also streamed as raw PCM).

Public API:
    speak(text)                 -> one-shot, blocks until playback is done
    speak_cached(text)          -> like speak(), but caches audio on disk
    SpeechStream()              -> .say(sentence) ... .finish()  (streaming)
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

from openai import OpenAI

# ---------- CONFIG ----------

OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_VOICE = "onyx"
# Optional style steering for gpt-4o-mini-tts (set to None to disable)
OPENAI_TTS_INSTRUCTIONS: Optional[str] = None

# OpenAI "pcm" format: 24 kHz, signed 16-bit little-endian, mono
PCM_RATE = 24000
PCM_FORMAT = "S16_LE"
PCM_CHANNELS = 1

# aplay reading raw PCM from stdin. Add "-D", "plughw:2,0" if you need a
# specific card (your WM8960 looks like card 2 in start_cade.sh).
APLAY_CMD = [
    "aplay", "-q",
    "-t", "raw",
    "-f", PCM_FORMAT,
    "-r", str(PCM_RATE),
    "-c", str(PCM_CHANNELS),
    "--buffer-time=100000",   # 100 ms ALSA buffer: low latency, still glitch-free
    "-",
]

STREAM_CHUNK_BYTES = 2400  # 50 ms of audio per write

# Optional Piper fallback. Piper's --output-raw emits PCM at the voice's
# sample rate (22050 for most "medium" voices); set PIPER_RATE to match.
PIPER_ENABLED = False
PIPER_RATE = 22050
PIPER_CMD = [
    "piper",
    "--model", "/path/to/your/piper-voice.onnx",  # replace later
    "--output-raw",
]

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / "tts_cache"
# ---------------------------

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


# ---------- AUDIO SOURCES (yield raw PCM bytes) ----------

def _openai_pcm_stream(text: str) -> Iterator[bytes]:
    """Stream raw PCM from OpenAI TTS as it is generated."""
    kwargs = dict(
        model=OPENAI_TTS_MODEL,
        voice=OPENAI_TTS_VOICE,
        input=text,
        response_format="pcm",
    )
    if OPENAI_TTS_INSTRUCTIONS:
        kwargs["instructions"] = OPENAI_TTS_INSTRUCTIONS

    with client.audio.speech.with_streaming_response.create(**kwargs) as resp:
        for chunk in resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
            if chunk:
                yield chunk


def _piper_pcm_stream(text: str) -> Iterator[bytes]:
    """Stream raw PCM from a local Piper process."""
    proc = subprocess.Popen(
        PIPER_CMD,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(text.encode("utf-8"))
    proc.stdin.close()
    while True:
        chunk = proc.stdout.read(STREAM_CHUNK_BYTES)
        if not chunk:
            break
        yield chunk
    proc.wait()


def _synth_stream(text: str) -> tuple[Iterator[bytes], int]:
    """
    Return (pcm_iterator, sample_rate). Tries OpenAI first; if no key or the
    request fails before any audio arrives, falls back to Piper if enabled.
    """
    if os.environ.get("OPENAI_API_KEY"):
        it = _openai_pcm_stream(text)
        try:
            first = next(it)
        except StopIteration:
            first = None
        except Exception as e:
            print(f"[tts] OpenAI TTS failed: {e}")
            first = None

        if first is not None:
            def chained():
                yield first
                try:
                    yield from it
                except Exception as e:
                    print(f"[tts] OpenAI TTS stream interrupted: {e}")
            return chained(), PCM_RATE
    else:
        print("[tts] OPENAI_API_KEY not set; skipping OpenAI TTS.")

    if PIPER_ENABLED:
        print("[tts] Using Piper fallback.")
        return _piper_pcm_stream(text), PIPER_RATE

    return iter(()), PCM_RATE


# ---------- PLAYER ----------

class _Player:
    """A single aplay process fed raw PCM via stdin."""

    def __init__(self, rate: int = PCM_RATE):
        cmd = list(APLAY_CMD)
        cmd[cmd.index("-r") + 1] = str(rate)
        self.rate = rate
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

    def write(self, data: bytes) -> bool:
        try:
            self.proc.stdin.write(data)
            return True
        except (BrokenPipeError, ValueError):
            return False

    def close(self, wait: bool = True) -> None:
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if wait:
            self.proc.wait()

    def kill(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass


# ---------- STREAMING SPEECH ----------

_DONE = object()


class SpeechStream:
    """
    Feed text in pieces (e.g. sentences as the LLM produces them) and hear
    each one as soon as possible.

        s = SpeechStream()
        s.say("Hello there.")
        s.say("General Kenobi.")
        s.finish()   # blocks until all audio has played

    Internals:
        fetch thread : text queue  -> OpenAI streaming TTS -> audio queue
        play thread  : audio queue -> aplay stdin
    The fetch thread starts synthesizing the next sentence while the current
    one is still playing.
    """

    def __init__(self, on_first_audio=None):
        self._text_q: "queue.Queue[object]" = queue.Queue()
        self._audio_q: "queue.Queue[object]" = queue.Queue(maxsize=400)
        self._stopped = threading.Event()
        self._on_first_audio = on_first_audio
        self._player: Optional[_Player] = None
        self._t_start = time.time()
        self._fetch_t = threading.Thread(target=self._fetch_loop, daemon=True)
        self._play_t = threading.Thread(target=self._play_loop, daemon=True)
        self._fetch_t.start()
        self._play_t.start()

    # -- public --
    def say(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            self._text_q.put(text)

    def finish(self) -> None:
        """Signal no more text and block until playback has fully drained."""
        self._text_q.put(_DONE)
        self._fetch_t.join()
        self._play_t.join()

    def stop(self) -> None:
        """Abort immediately (for barge-in / interruptions)."""
        self._stopped.set()
        if self._player:
            self._player.kill()
        self._text_q.put(_DONE)
        try:
            self._audio_q.put_nowait(_DONE)
        except queue.Full:
            pass

    # -- threads --
    def _fetch_loop(self) -> None:
        while not self._stopped.is_set():
            item = self._text_q.get()
            if item is _DONE:
                break
            pcm_iter, rate = _synth_stream(item)  # type: ignore[arg-type]
            self._audio_q.put(("rate", rate))
            for chunk in pcm_iter:
                if self._stopped.is_set():
                    break
                self._audio_q.put(chunk)
        self._audio_q.put(_DONE)

    def _play_loop(self) -> None:
        first = True
        while True:
            item = self._audio_q.get()
            if item is _DONE:
                break
            if isinstance(item, tuple) and item[0] == "rate":
                rate = item[1]
                # (Re)open aplay only if needed (e.g. Piper uses another rate)
                if self._player is None or self._player.rate != rate:
                    if self._player:
                        self._player.close()
                    self._player = _Player(rate)
                continue
            if self._player is None:
                self._player = _Player(PCM_RATE)
            if first:
                first = False
                print(f"[tts] First audio after {time.time() - self._t_start:.2f}s")
                if self._on_first_audio:
                    try:
                        self._on_first_audio()
                    except Exception:
                        pass
            if not self._player.write(item):  # type: ignore[arg-type]
                break
        if self._player:
            if self._stopped.is_set():
                self._player.kill()
            else:
                self._player.close(wait=True)  # wait for ALSA to drain


# ---------- PUBLIC ONE-SHOT API ----------

def speak(text: str, max_chars: int = 1000) -> None:
    """Speak `text` (streamed) and block until playback finishes."""
    text = (text or "").strip()
    if not text:
        return
    if len(text) > max_chars:
        print(f"[tts] Truncating text from {len(text)} to {max_chars} chars.")
        text = text[:max_chars]
    s = SpeechStream()
    s.say(text)
    s.finish()


def _cache_path(text: str) -> Path:
    key = f"{OPENAI_TTS_MODEL}|{OPENAI_TTS_VOICE}|{OPENAI_TTS_INSTRUCTIONS}|{text}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{h}.pcm"


def _play_pcm_file(path: Path) -> None:
    p = _Player(PCM_RATE)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(STREAM_CHUNK_BYTES * 4)
            if not chunk or not p.write(chunk):
                break
    p.close(wait=True)


def speak_cached(text: str) -> None:
    """
    For fixed phrases: play from disk if cached (instant), otherwise synthesize,
    play while streaming, and save the audio for next time.
    """
    text = (text or "").strip()
    if not text:
        return
    path = _cache_path(text)
    if path.exists() and path.stat().st_size > 0:
        _play_pcm_file(path)
        return

    pcm_iter, rate = _synth_stream(text)
    if rate != PCM_RATE:  # fallback engine; just play, don't cache
        p = _Player(rate)
        for chunk in pcm_iter:
            p.write(chunk)
        p.close()
        return

    CACHE_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    p = _Player(PCM_RATE)
    with open(tmp, "wb") as f:
        for chunk in pcm_iter:
            f.write(chunk)
            p.write(chunk)
    p.close(wait=True)
    if tmp.stat().st_size > 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)


def prewarm_cache(phrases) -> None:
    """Synthesize fixed phrases to disk (silently) so they play instantly later."""
    if not os.environ.get("OPENAI_API_KEY"):
        return
    CACHE_DIR.mkdir(exist_ok=True)
    for text in phrases:
        path = _cache_path(text)
        if path.exists():
            continue
        try:
            data = b"".join(_openai_pcm_stream(text))
            if data:
                path.write_bytes(data)
                print(f"[tts] Cached phrase: {text!r}")
        except Exception as e:
            print(f"[tts] Could not cache {text!r}: {e}")


if __name__ == "__main__":
    # Simple CLI test: python tts_backend.py "hello there"
    import sys
    test_text = " ".join(sys.argv[1:]) or "Hello, I am Cade. Streaming speech is online."
    t0 = time.time()
    speak(test_text)
    print(f"[tts] Total {time.time() - t0:.2f}s")
