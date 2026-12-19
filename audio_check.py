"""
audio_check.py

Measures how loud Cade's own voice is at each mic compared to *your* voice,
so you can pick the mic that hears you best and Cade least.

    python audio_check.py                 # every raw mic + channel, side by side
                                          # (or the echo-cancelled mic, if set up)
    CADE_AEC=off python audio_check.py    # force raw mics even if AEC is set up

All mics record at the same time (about 15 seconds):
  1. 2 s of silence           -> background noise level
  2. plays the startup chime  -> how much of the speaker leaks into each mic
  3. you talk for 4 s         -> your voice level at each mic
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from audio_config import AEC_ACTIVE, AEC_SINK, USE_PACAT, wav_player_cmd

ROOT = Path(__file__).resolve().parent
CHIME = ROOT / "windowsxpstartup.wav"
BLOCK_S = 0.1


# ---------- which mics to test ----------

def friendly(name: str, ch: int, nch: int) -> str:
    low = name.lower()
    if "wm8960" in low:
        base = "hat mic"
        return f"{base} {'left' if ch == 0 else 'right'}" if nch == 2 else f"{base} ch{ch}"
    if "camera" in low or "usb" in low:
        return "webcam mic" if nch == 1 else f"webcam mic ch{ch}"
    return f"{name.split(':')[0]} ch{ch}"


def candidates():
    """List of (device, n_channels, [labels per channel])."""
    if AEC_ACTIVE:
        return [("pulse", 1, ["echo-cancelled mic"])]
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and "(hw:" in d["name"]:
            n = min(int(d["max_input_channels"]), 2)
            out.append((i, n, [friendly(d["name"], c, n) for c in range(n)]))
    return out


# ---------- recording ----------

@contextlib.contextmanager
def _quiet_c_stderr():
    """Hide PortAudio's C-level 'paInvalidSampleRate' noise while probing rates."""
    fd = os.dup(2)
    try:
        with open(os.devnull, "w") as dn:
            os.dup2(dn.fileno(), 2)
            yield
    finally:
        os.dup2(fd, 2)
        os.close(fd)


class MicRecorder:
    """Records one device in a background thread; keeps per-block RMS per channel."""

    def __init__(self, device, nch, labels):
        self.device, self.nch, self.labels = device, nch, labels
        self.stream, self.sr = self._open()
        self.phase = None
        self.data = {}      # phase -> list of (rms per ch, peak per ch)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _open(self):
        for sr in (48000, 44100, 16000):
            try:
                with _quiet_c_stderr():
                    s = sd.InputStream(device=self.device, samplerate=sr, channels=self.nch,
                                       dtype="float32", blocksize=int(sr * BLOCK_S))
                return s, sr
            except Exception:
                continue
        raise RuntimeError(f"could not open {self.device!r}")

    def start(self):
        self.stream.start()
        self._t.start()

    def _run(self):
        n = int(self.sr * BLOCK_S)
        while not self._stop.is_set():
            block, _ = self.stream.read(n)
            if self.phase is None:
                continue
            block = block.reshape(len(block), -1)
            rms = np.sqrt(np.mean(block ** 2, axis=0))
            peak = np.max(np.abs(block), axis=0)
            self.data.setdefault(self.phase, []).append((rms, peak))

    def stop(self):
        self._stop.set()
        self._t.join(timeout=1)
        self.stream.stop()
        self.stream.close()

    def stats(self, phase, ch):
        rows = self.data.get(phase, [])
        rms = np.array([r[ch] for r, _ in rows]) if rows else np.zeros(1)
        peak = max((float(p[ch]) for _, p in rows), default=0.0)
        return rms, peak


def _pactl(*args) -> str:
    try:
        return subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return ""


def chime_sink(pid: int) -> str | None:
    """Which PipeWire sink is the chime player's stream connected to?"""
    time.sleep(0.8)  # let the stream appear
    sinks = {}
    for line in _pactl("list", "short", "sinks").splitlines():
        parts = line.split("\t")
        if len(parts) > 1:
            sinks[parts[0]] = parts[1]
    sink_id, found = None, None
    for line in _pactl("list", "sink-inputs").splitlines() + ["Sink Input #end"]:
        line = line.strip()
        if line.startswith("Sink Input #"):
            if found:
                return sinks.get(sink_id, sink_id)
            sink_id, found = None, False
        elif line.startswith("Sink:"):
            sink_id = line.split(":", 1)[1].strip()
        elif "application.process.id" in line and f'"{pid}"' in line:
            found = True
    return None


def print_pipewire_volumes():
    """Volumes above 100% boost the signal and can cause clipping."""
    print("PipeWire volumes:")
    for kind, cmd in (("sources", "get-source-volume"), ("sinks", "get-sink-volume")):
        for line in _pactl("list", "short", kind).splitlines():
            parts = line.split("\t")
            if len(parts) < 2 or parts[1].endswith(".monitor"):
                continue
            vol = _pactl(cmd, parts[1]).splitlines()
            pct = [w for w in (vol[0].split() if vol else []) if w.endswith("%")]
            print(f"  {kind[:-1]:6s} {parts[1][:60]:60s} {pct[0] if pct else '?'}")


def mixer_report():
    """Show the WM8960 settings that affect clipping before the Capture knob."""
    controls = ["Capture", "ALC Function", "Left Input Boost Mixer LINPUT1",
                "Right Input Boost Mixer RINPUT1", "Left Input Mixer Boost",
                "Right Input Mixer Boost", "ADC PCM"]
    print("WM8960 input settings:")
    for c in controls:
        try:
            out = subprocess.run(["amixer", "-c", "0", "sget", c],
                                 capture_output=True, text=True, timeout=3).stdout
        except Exception:
            continue
        vals = [l.strip() for l in out.splitlines()
                if l.strip().startswith(("Front Left", "Mono", "Item0"))]
        if vals:
            print(f"  {c:32s} {vals[0]}")
    print()


def main():
    if not CHIME.exists():
        raise SystemExit(f"Missing {CHIME}")
    with wave.open(str(CHIME)) as w:
        chime_s = w.getnframes() / w.getframerate()

    print(f"Echo cancellation: {'ON' if AEC_ACTIVE else 'OFF'}\n")
    mixer_report()

    recs = []
    for dev, n, labels in candidates():
        try:
            recs.append(MicRecorder(dev, n, labels))
            print(f"Testing: {', '.join(labels)}  (device {dev!r})")
        except RuntimeError as e:
            print(f"Skipping device {dev!r}: {e}")
    if not recs:
        raise SystemExit("No mics could be opened.")
    print()
    for r in recs:
        r.start()

    def phase(name, seconds):
        for r in recs:
            r.phase = name
        time.sleep(seconds)
        for r in recs:
            r.phase = None

    print("1/3  Stay quiet for 2 seconds...")
    phase("noise", 2.0)

    print("2/3  Playing the startup chime (stay quiet)...")
    p = subprocess.Popen(wav_player_cmd(str(CHIME)), stderr=subprocess.DEVNULL)
    routing = {}
    threading.Thread(target=lambda: routing.update(sink=chime_sink(p.pid)), daemon=True).start()
    phase("echo", chime_s + 0.3)
    p.wait()

    input("3/3  Press Enter, then talk at normal volume for 4 seconds, from where you'd\n"
          "     usually stand (e.g. 'Hey K4, what's the weather like today?')...")
    phase("voice", 4.0)
    for r in recs:
        r.stop()

    # ---------- results ----------
    rows = []
    for r in recs:
        for ch, label in enumerate(r.labels):
            noise_rms, _ = r.stats("noise", ch)
            echo_rms, echo_pk = r.stats("echo", ch)
            voice_rms, voice_pk = r.stats("voice", ch)
            noise = float(np.median(noise_rms))
            echo = float(np.percentile(echo_rms, 80))
            voice = float(np.percentile(voice_rms, 80))
            rows.append(dict(label=label, dev=r.device, ch=ch, nch=r.nch, noise=noise,
                             echo=echo, echo_pk=echo_pk, voice=voice, voice_pk=voice_pk,
                             ratio=voice / max(echo, 1e-6)))

    print("\n" + "=" * 78)
    print(f"{'mic':20s} {'noise':>7s} {'echo':>7s} {'(peak)':>7s} {'voice':>7s} {'(peak)':>7s}"
          f" {'voice/echo':>11s}")
    print("-" * 78)
    for x in rows:
        clip = " CLIP" if max(x["echo_pk"], x["voice_pk"]) > 0.98 else ""
        print(f"{x['label']:20s} {x['noise']:7.4f} {x['echo']:7.4f} {x['echo_pk']:7.2f}"
              f" {x['voice']:7.4f} {x['voice_pk']:7.2f} {x['ratio']:9.2f}x{clip}")
    print("=" * 78)

    if AEC_ACTIVE:
        sink = routing.get("sink") or "unknown"
        print(f"\nChime played through: {sink}  (player: {'paplay' if USE_PACAT else 'aplay'})")
        if sink != AEC_SINK:
            print(f"! It should be {AEC_SINK}. If it isn't, the echo canceller never hears what "
                  "Cade plays, so it can't remove it.")
        print_pipewire_volumes()

    best = max(rows, key=lambda x: (max(x["echo_pk"], x["voice_pk"]) <= 0.98, x["ratio"]))
    print(f"\nBest mic: {best['label']}  (voice is {best['ratio']:.2f}x Cade's echo)")
    if AEC_ACTIVE:
        pass
    elif "webcam" in best["label"]:
        print("  To use it:  set MIC = \"webcam\" in audio_config.py")
    elif "hat" in best["label"] and best["nch"] == 2:
        side = "left" if best["ch"] == 0 else "right"
        print(f"  To use it:  set MIC = \"hat\" and MIC_CHANNEL = \"{side}\" in audio_config.py")

    if max(best["echo_pk"], best["voice_pk"]) > 0.98:
        print("! Even the best mic clips while Cade talks. Lower SPEAKER_VOLUME in start_cade.sh "
              "(try 80%), or the boost/ALC settings above if this is the hat mic.")
    if best["ratio"] >= 2.0:
        print("OK: your voice is clearly louder than Cade's echo. Interrupting should work.")
    elif best["ratio"] >= 1.0:
        print("BORDERLINE: interrupting may work if you speak up; echo cancellation will help.")
    else:
        if AEC_ACTIVE:
            print("Cade's echo is still louder than you even with echo cancellation. "
                  "Paste these results to Claude.")
        else:
            arg = " webcam" if "webcam" in best["label"] else ""
            print("Cade's echo is still louder than you on every mic. Echo cancellation is needed "
                  f"for interrupting (./setup_echo_cancel.sh{arg}).")
    if best["voice"] > 0:
        # well above the noise, well below the voice
        thr = min(max(best["noise"] * 2, best["voice"] * 0.4), best["voice"] * 0.6)
        print(f"Suggested speech threshold for this mic (SILENCE_THRESHOLDS in audio_config.py): {thr:.3f}")
        if best["voice"] < best["noise"] * 2.5:
            print("  ! Your voice is barely above this mic's background noise; "
                  "speech detection will be unreliable.")


if __name__ == "__main__":
    main()
