"""
audio_check.py

Measures how loud Cade's own voice is at the mic compared to *your* voice,
using the same devices Cade uses (echo-cancelled if available).

    python audio_check.py                 # with echo cancellation (if set up)
    CADE_AEC=off python audio_check.py    # raw mic, for comparison

Steps (about 15 seconds):
  1. 2 s of silence           -> background noise level
  2. plays the startup chime  -> how much of the speaker leaks into the mic
  3. you talk for 4 s         -> your voice level
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from audio_config import AEC_ACTIVE, INPUT_DEVICE, APLAY_DEVICE_ARGS

ROOT = Path(__file__).resolve().parent
CHIME = ROOT / "windowsxpstartup.wav"
BLOCK_S = 0.1


def open_mic():
    for sr in (48000, 16000, 44100):
        for ch in (1, 2):
            try:
                with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
                    s = sd.InputStream(device=INPUT_DEVICE, samplerate=sr, channels=ch,
                                       dtype="float32", blocksize=int(sr * BLOCK_S))
                return s, sr
            except Exception:
                continue
    raise SystemExit(f"Could not open mic device {INPUT_DEVICE!r}")


def record(stream, sr, seconds):
    """Return per-block RMS values and overall peak."""
    n = int(sr * BLOCK_S)
    rms, peak = [], 0.0
    for _ in range(int(seconds / BLOCK_S)):
        block, _ = stream.read(n)
        mono = block.mean(axis=1) if block.ndim > 1 else block.flatten()
        rms.append(float(np.sqrt(np.mean(mono ** 2))))
        peak = max(peak, float(np.max(np.abs(mono))))
    return np.array(rms), peak


def loud(rms):
    """Typical level while sound is present (80th percentile of blocks)."""
    return float(np.percentile(rms, 80)) if len(rms) else 0.0


def db(ratio):
    return 20 * np.log10(max(ratio, 1e-9))


def main():
    print(f"Echo cancellation: {'ON' if AEC_ACTIVE else 'OFF'}  (mic device: {INPUT_DEVICE!r})\n")
    if not CHIME.exists():
        raise SystemExit(f"Missing {CHIME}")
    with wave.open(str(CHIME)) as w:
        chime_s = w.getnframes() / w.getframerate()

    stream, sr = open_mic()
    with stream:
        print("1/3  Stay quiet for 2 seconds...")
        noise_rms, noise_peak = record(stream, sr, 2.0)

        print("2/3  Playing the startup chime (stay quiet)...")
        p = subprocess.Popen(["aplay", "-q", *APLAY_DEVICE_ARGS, str(CHIME)],
                             stderr=subprocess.DEVNULL)
        echo_rms, echo_peak = record(stream, sr, chime_s + 0.3)
        p.wait()

        input("3/3  Press Enter, then say something at normal volume for 4 seconds "
              "(e.g. 'Hey K4, what's the weather like today?')...")
        stream.read(stream.read_available)  # drop audio buffered while waiting
        voice_rms, voice_peak = record(stream, sr, 4.0)

    noise, echo, voice = float(np.median(noise_rms)), loud(echo_rms), loud(voice_rms)
    print("\n================ RESULTS ================")
    print(f"Background noise : {noise:.4f}")
    print(f"Cade's echo      : {echo:.4f}   (peak {echo_peak:.2f})")
    print(f"Your voice       : {voice:.4f}   (peak {voice_peak:.2f})")
    ratio = voice / max(echo, 1e-6)
    print(f"Voice vs echo    : {ratio:.2f}x  ({db(ratio):+.1f} dB)")
    print("=========================================")

    if max(echo_peak, voice_peak) > 0.98:
        print("! CLIPPING: the mic is maxing out. Echo cancellation can't undo that.")
        print("  Lower the mic gain:   amixer -c 0 sset Capture 70%")
        print("  and/or speaker:       amixer -c 0 sset Speaker 85%   (then re-run)")
    if ratio >= 2.0:
        print("OK: your voice is clearly louder than Cade's echo. Interrupting should work.")
    elif ratio >= 1.0:
        print("BORDERLINE: interrupting may work if you speak up. Try lowering the speaker a bit.")
    else:
        print("NO: Cade's echo is louder than you. Interrupting would trigger on itself.")
        if not AEC_ACTIVE:
            print("  Set up echo cancellation:  ./setup_echo_cancel.sh")
    if voice < 0.05:
        print(f"Note: your voice ({voice:.3f}) is below SILENCE_THRESHOLD (0.05) in "
              "voice_recognizer.py. Lower it to about "
              f"{max(noise * 3, voice * 0.4):.3f} or Cade may not notice you talking.")


if __name__ == "__main__":
    main()
