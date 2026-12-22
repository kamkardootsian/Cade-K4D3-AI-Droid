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
from collections import deque
from typing import Iterator, Optional

import numpy as np

from openai import OpenAI

from audio_config import raw_player_cmd
import realtime_tts

# ---------- CONFIG ----------

# Voice engine:
#   "realtime" (default): gpt-realtime-2.1-mini via realtime_tts.py.
#   "speech": the old text-to-speech API. OpenAI shuts it down on 6 Jan 2027;
#             until then it's also the automatic fallback if Realtime fails.
TTS_ENGINE = os.environ.get("CADE_TTS", "realtime").strip().lower()
OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_VOICE = "onyx"
# Optional style steering for gpt-4o-mini-tts (set to None to disable)
OPENAI_TTS_INSTRUCTIONS: Optional[str] = None

# OpenAI "pcm" format: 24 kHz, signed 16-bit little-endian, mono
PCM_RATE = 24000
PCM_FORMAT = "S16_LE"
PCM_CHANNELS = 1

# The playback command (aplay, or pacat into the echo-cancel speaker) is built
# by audio_config.raw_player_cmd(). Change devices there, not here.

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

if TTS_ENGINE == "realtime" and not realtime_tts.AVAILABLE:
    print("[tts] WARNING: the 'websockets' package is missing, so the new Realtime "
          "voice can't be used. Install it: venv/bin/pip install websockets. "
          "Using the old voice API, which OpenAI shuts down on 6 Jan 2027.")
elif TTS_ENGINE == "realtime":
    print(f"[tts] Voice: {realtime_tts.REALTIME_MODEL}, '{realtime_tts.VOICE}'")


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


def _engines():
    """Voice sources to try, in order: (name, pcm-iterator factory)."""
    out = []
    if TTS_ENGINE == "realtime" and realtime_tts.AVAILABLE:
        out.append(("Realtime", realtime_tts.pcm_stream))
    out.append(("OpenAI TTS", _openai_pcm_stream))
    return out


def _synth_stream(text: str) -> tuple[Iterator[bytes], int]:
    """
    Return (pcm_iterator, sample_rate). Tries the Realtime voice, then the old
    TTS API, then Piper if enabled, moving on if one fails before any audio.
    """
    if os.environ.get("OPENAI_API_KEY"):
        for name, factory in _engines():
            it = factory(text)
            try:
                first = next(it)
            except StopIteration:
                first = None
            except Exception as e:
                print(f"[tts] {name} failed: {e}")
                first = None

            if first is not None:
                def chained(first=first, it=it, name=name):
                    yield first
                    try:
                        yield from it
                    except Exception as e:
                        print(f"[tts] {name} stream interrupted: {e}")
                return chained(), PCM_RATE
    else:
        print("[tts] OPENAI_API_KEY not set; skipping OpenAI voices.")

    if PIPER_ENABLED:
        print("[tts] Using Piper fallback.")
        return _piper_pcm_stream(text), PIPER_RATE

    return iter(()), PCM_RATE


# ---------- VOLUME ----------
#
# Cade's volume, 0-100.
#
# With echo cancellation (Cade plays through PipeWire), this is the Pi's real
# speaker volume: the same setting as the desktop volume control, so asking
# Cade to be louder actually makes him louder. On startup, any other volume
# stages in his path (the echo-cancel speaker, its link to the hardware, and
# an older saved software volume) are folded into that one setting without
# changing how loud he is, so there is only one knob.
#
# Without echo cancellation (aplay straight to the sound card), it is a
# software volume applied to every sample: 100 = the hardware level set in
# start_cade.sh, so it can only go down from there. Saved to
# cade_settings.json.

SETTINGS_FILE = Path(__file__).resolve().parent / "cade_settings.json"
VOLUME_MAX = 100
_volume_lock = threading.Lock()


def _read_settings() -> dict:
    import json
    try:
        return json.loads(SETTINGS_FILE.read_text()) if SETTINGS_FILE.exists() else {}
    except Exception:
        return {}


def _save_setting(key: str, value) -> None:
    import json
    data = _read_settings()
    data[key] = value
    try:
        SETTINGS_FILE.write_text(json.dumps(data, indent=2))
    except Exception as e:
        print(f"[volume] Couldn't save setting: {e}")


def _load_soft_volume() -> int:
    try:
        return max(10, min(VOLUME_MAX, int(_read_settings().get("volume", VOLUME_MAX))))
    except Exception:
        return VOLUME_MAX


# -- the Pi's speaker volume (PipeWire, via pactl) --

def _pactl(*args) -> str | None:
    try:
        r = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=3)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def _first_pct(text: str | None) -> int | None:
    import re
    m = re.search(r"(\d+)%", text or "")
    return int(m.group(1)) if m else None


def _sink_pct(sink: str) -> int | None:
    return _first_pct(_pactl("get-sink-volume", sink))


def _set_sink_pct(sink: str, pct: int) -> bool:
    return _pactl("set-sink-volume", sink, f"{int(pct)}%") is not None


def _stream_pct(node_name: str):
    """(sink-input index, volume %) of the PipeWire stream with this node.name."""
    out = _pactl("list", "sink-inputs") or ""
    for block in out.split("\n\n"):
        if f'node.name = "{node_name}"' not in block:
            continue
        idx = vol = None
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("Sink Input #"):
                idx = line.split("#", 1)[1].strip()
            elif line.startswith("Volume:") and vol is None:
                vol = _first_pct(line)
        return idx, vol
    return None, None


def _find_system_sink() -> str | None:
    """The real speaker behind the echo-cancel sink, if Cade plays through PipeWire."""
    if os.environ.get("CADE_SYSTEM_VOLUME", "1") == "0":
        return None
    try:
        from audio_config import USE_PACAT, _aec_targets
    except Exception:
        return None
    if not USE_PACAT:
        return None
    sink = _aec_targets()[1]
    if not sink or _sink_pct(sink) is None:
        return None
    return sink


def _fold_volumes(sink: str, soft: int) -> int:
    """
    Make the hardware speaker the only volume stage, keeping the loudness.
    pactl percentages are on a cubic scale, so stages multiply simply:
    a% x b% x c% = (a*b*c/10000)%. The old software volume was a squared
    scale, i.e. (v/100)^(2/3) on pactl's scale.
    """
    from audio_config import AEC_SINK
    a = _sink_pct(AEC_SINK) or 100
    idx, b = _stream_pct("cade-aec-playback")
    b = b or 100
    c = _sink_pct(sink) or 100
    soft_f = (soft / 100.0) ** (2.0 / 3.0)
    if a == 100 and b == 100 and soft >= VOLUME_MAX:
        return c
    eff = int(round(c * (a / 100.0) * (b / 100.0) * soft_f))
    eff = max(1, min(c, eff))
    print(f"[volume] Merging volume settings into the speaker volume: "
          f"echo-cancel speaker {a}%, link {b}%, speaker {c}%, old Cade volume {soft}% "
          f"-> speaker {eff}%")
    _set_sink_pct(sink, eff)          # lower the real speaker first...
    if a != 100:
        _set_sink_pct(AEC_SINK, 100)  # ...then open up the stages before it
    if idx is not None and b != 100:
        _pactl("set-sink-input-volume", idx, "100%")
    if soft < VOLUME_MAX:
        _save_setting("volume", VOLUME_MAX)
    return eff


SYSTEM_SINK = _find_system_sink()
if SYSTEM_SINK:
    VOLUME_MIN = 20       # pactl's scale: 20% is already very quiet
    try:
        _volume = _fold_volumes(SYSTEM_SINK, _load_soft_volume())
    except Exception as e:
        print(f"[volume] Couldn't tidy up volume settings: {e}")
        _volume = _sink_pct(SYSTEM_SINK) or VOLUME_MAX
    _soft = VOLUME_MAX
    _volume_at_start = max(1, _volume)
    print(f"[volume] Speaker volume {_volume}% (controls the Pi's speaker: {SYSTEM_SINK})")
else:
    VOLUME_MIN = 10       # never fully mute: you still need to hear "louder?"
    _soft = _volume = _load_soft_volume()
    _volume_at_start = None


def get_volume() -> int:
    """Current volume. With PipeWire, read live (the desktop slider may have moved it)."""
    global _volume
    if SYSTEM_SINK:
        v = _sink_pct(SYSTEM_SINK)
        if v is not None:
            _volume = v
    return _volume


def set_volume(percent) -> int:
    """Clamp, apply immediately (even mid-sentence) and save. Returns the new level."""
    global _volume, _soft
    v = max(VOLUME_MIN, min(VOLUME_MAX, int(round(float(percent)))))
    with _volume_lock:
        if SYSTEM_SINK:
            if not _set_sink_pct(SYSTEM_SINK, v):
                print("[volume] Couldn't change the speaker volume.")
                return get_volume()
            _volume = _sink_pct(SYSTEM_SINK) or v
        else:
            _volume = _soft = v
            _save_setting("volume", v)
    print(f"[volume] Set to {_volume}%")
    return _volume


def volume_gain() -> float:
    """Gain applied to Cade's samples (software volume; 1.0 when the Pi's volume is used)."""
    # Loudness isn't linear: squaring makes 50% sound about "half as loud"
    # (-12 dB) rather than barely quieter.
    return (_soft / 100.0) ** 2


def echo_scale() -> float:
    """How loud Cade's output is relative to full volume, for the barge-in echo estimate."""
    if SYSTEM_SINK:
        # Relative to the volume at startup, which the echo estimate starts
        # out calibrated for (pactl's scale is cubic)
        return (_volume / float(_volume_at_start or 100)) ** 3
    return volume_gain()


def _apply_volume(data: bytes) -> bytes:
    g = volume_gain()
    if g >= 0.999 or not data:
        return data
    a = np.frombuffer(data, dtype="<i2").astype(np.float32) * g
    return a.astype("<i2").tobytes()


# ---------- PLAYER ----------

class _Player:
    """A single player process (aplay, or pacat with echo cancellation) fed raw PCM via stdin."""

    def __init__(self, rate: int = PCM_RATE):
        cmd = raw_player_cmd(rate, aplay_extra=["--buffer-time=100000"])
        self.rate = rate
        self._odd = b""   # half a sample left over from the previous chunk
        # bufsize=0: unbuffered, so nothing is left to flush into a dead pipe
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
        )

    def write(self, data: bytes) -> bool:
        if self._odd:
            data = self._odd + data
        if len(data) % 2:
            data, self._odd = data[:-1], data[-1:]
        else:
            self._odd = b""
        try:
            self.proc.stdin.write(_apply_volume(data))
            return True
        except (BrokenPipeError, ValueError):
            return False

    def close(self, wait: bool = True) -> None:
        try:
            self.proc.stdin.close()
        except Exception:  # BrokenPipeError if aplay already exited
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

# Keep only this much audio queued ahead of the speaker. Small lead means
# stop() is near-instant and we know what is audible right now (needed for
# barge-in echo estimation).
PLAYBACK_LEAD_S = 0.2
# Rough extra delay of ALSA/DAC after the pipe (matches --buffer-time above)
ALSA_DELAY_S = 0.1


def _pcm_rms(chunk: bytes) -> float:
    """RMS of S16_LE PCM, normalized to 0..1 (same scale as the mic)."""
    if len(chunk) < 2:
        return 0.0
    a = np.frombuffer(chunk[: len(chunk) - (len(chunk) % 2)], dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(a * a)) / 32768.0)


class SpeechStream:
    """
    Feed text in pieces (e.g. sentences as the LLM produces them) and hear
    each one as soon as possible.

        s = SpeechStream()
        s.say("Hello there.")
        s.say("General Kenobi.")
        s.finish()   # blocks until all audio has played
        # or s.stop() to cut it off immediately (barge-in)

    Internals:
        fetch thread : text queue  -> OpenAI streaming TTS -> audio queue
        play thread  : audio queue -> aplay stdin (paced in real time)
    The fetch thread synthesizes sentence N+1 while sentence N plays.
    """

    def __init__(self, on_first_audio=None):
        self._text_q: "queue.Queue[object]" = queue.Queue()
        self._audio_q: "queue.Queue[object]" = queue.Queue(maxsize=400)
        self._stopped = threading.Event()
        self._on_first_audio = on_first_audio
        self._player: Optional[_Player] = None
        self._t_start = time.time()
        self.first_audio_at: Optional[float] = None   # any audio (incl. filler)
        self.first_speech_at: Optional[float] = None  # first real reply text
        self.text_queued = threading.Event()   # set once any text/clip is queued
        self.spoken: list[str] = []            # text pieces whose audio started
        self._ref_lock = threading.Lock()
        self._ref: "deque[tuple[float, float]]" = deque(maxlen=2000)  # (audible_time, rms)
        self._fetch_t = threading.Thread(target=self._fetch_loop, daemon=True)
        self._play_t = threading.Thread(target=self._play_loop, daemon=True)
        self._fetch_t.start()
        self._play_t.start()

    # -- public --
    def say(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            self.text_queued.set()
            self._text_q.put(text)

    def play_clip(self, pcm: bytes, label: str = "") -> None:
        """Queue pre-rendered 24 kHz PCM (e.g. a cached filler) in order."""
        if pcm:
            self.text_queued.set()
            self._text_q.put(("clip", pcm, label))

    def finish(self) -> None:
        """Signal no more text and block until playback has fully drained."""
        self._text_q.put(_DONE)
        self._fetch_t.join()
        self._play_t.join()

    def stop(self) -> None:
        """Cut speech off immediately (barge-in)."""
        if self._stopped.is_set():
            return
        self._stopped.set()
        if self._player:
            self._player.kill()
        self._text_q.put(_DONE)

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    def is_active(self) -> bool:
        return self._play_t.is_alive() and not self._stopped.is_set()

    def playback_level(self, window_s: float = 0.4) -> float:
        """Max RMS of the audio estimated to be coming out of the speaker now."""
        now = time.time()
        lo, hi = now - window_s, now + 0.05
        with self._ref_lock:
            vals = [r for (t, r) in self._ref if lo <= t <= hi]
        return max(vals) if vals else 0.0

    # -- threads --
    def _put_audio(self, item) -> bool:
        while not self._stopped.is_set():
            try:
                self._audio_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _fetch_loop(self) -> None:
        while not self._stopped.is_set():
            item = self._text_q.get()
            if item is _DONE:
                break
            if isinstance(item, tuple) and item[0] == "clip":
                _, pcm, label = item
                self._put_audio(("rate", PCM_RATE))
                self._put_audio(("label", label))
                for i in range(0, len(pcm), STREAM_CHUNK_BYTES):
                    if not self._put_audio(pcm[i:i + STREAM_CHUNK_BYTES]):
                        break
                continue
            pcm_iter, rate = _synth_stream(item)  # type: ignore[arg-type]
            self._put_audio(("rate", rate))
            self._put_audio(("label", item))
            for chunk in pcm_iter:
                if self._stopped.is_set() or not self._put_audio(chunk):
                    break
        self._audio_q.put(_DONE)

    def _play_loop(self) -> None:
        clock0 = None      # wall time corresponding to audio position 0
        written_s = 0.0    # seconds of audio written to the current player
        rate = PCM_RATE
        pending_label = None
        while not self._stopped.is_set():
            item = self._audio_q.get()
            if item is _DONE:
                break
            if isinstance(item, tuple):
                if item[0] == "rate":
                    if self._player is None or self._player.rate != item[1]:
                        if self._player:
                            self._player.close()
                        rate = item[1]
                        self._player = _Player(rate)
                        clock0, written_s = None, 0.0
                elif item[0] == "label":
                    pending_label = item[1]
                continue
            if self._player is None:
                self._player = _Player(rate)

            now = time.time()
            if clock0 is None or now > clock0 + written_s:
                # first write, or we underran: re-anchor the clock
                clock0 = now - written_s
            if self.first_audio_at is None:
                self.first_audio_at = now
                print(f"[tts] First audio after {now - self._t_start:.2f}s")
                if self._on_first_audio:
                    try:
                        self._on_first_audio()
                    except Exception:
                        pass
            if pending_label is not None:
                if pending_label:
                    self.spoken.append(pending_label)
                    if self.first_speech_at is None:
                        self.first_speech_at = now
                pending_label = None

            dur = len(item) / (2 * rate)  # type: ignore[arg-type]
            with self._ref_lock:
                self._ref.append((clock0 + written_s + ALSA_DELAY_S, _pcm_rms(item) * echo_scale()))  # type: ignore[arg-type]
            if not self._player.write(item):  # type: ignore[arg-type]
                break
            written_s += dur
            # Pace: don't get more than PLAYBACK_LEAD_S ahead of real time
            ahead = (clock0 + written_s) - time.time()
            if ahead > PLAYBACK_LEAD_S:
                self._stopped.wait(ahead - PLAYBACK_LEAD_S)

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
    if TTS_ENGINE == "realtime" and realtime_tts.AVAILABLE:
        key = f"{realtime_tts.REALTIME_MODEL}|{realtime_tts.VOICE}|{text}"
    else:
        key = f"{OPENAI_TTS_MODEL}|{OPENAI_TTS_VOICE}|{OPENAI_TTS_INSTRUCTIONS}|{text}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{h}.pcm"


def cached_pcm(text: str) -> Optional[bytes]:
    """Return cached 24 kHz PCM for a phrase, or None if not cached yet."""
    path = _cache_path((text or "").strip())
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    return None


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
            it, rate = _synth_stream(text)
            data = b"".join(it)
            if data and rate == PCM_RATE:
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
