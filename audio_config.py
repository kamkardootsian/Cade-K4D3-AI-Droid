"""
audio_config.py

Decides which audio devices Cade uses.

If PipeWire's WebRTC echo canceller is set up (see setup_echo_cancel.sh),
Cade records from the echo-cancelled mic and plays through the matching
echo-cancel speaker, so the mic no longer hears Cade's own voice and
barge-in (interrupting Cade) can be enabled.

Otherwise it falls back to the raw WM8960 device, exactly like before.

Override with the CADE_AEC environment variable:
    CADE_AEC=auto  (default) use echo cancellation if it's available
    CADE_AEC=on    same, but warn loudly if it isn't available
    CADE_AEC=off   never use it (raw device, barge-in disabled)
"""

from __future__ import annotations

import os
import shutil
import subprocess

AEC_MODE = os.environ.get("CADE_AEC", "auto").lower()
AEC_SOURCE = "echo-cancel-source"   # node names created by setup_echo_cancel.sh
AEC_SINK = "echo-cancel-sink"

RAW_INPUT_DEVICE = 0   # hw:0,0 = WM8960 (from sd.query_devices())


def _pactl_list(kind: str) -> str:
    try:
        return subprocess.run(
            ["pactl", "list", "short", kind],
            capture_output=True, text=True, timeout=3,
        ).stdout
    except Exception:
        return ""


def _detect_aec() -> bool:
    if AEC_MODE == "off":
        return False
    if not shutil.which("pactl"):
        ok = False
    else:
        ok = AEC_SOURCE in _pactl_list("sources") and AEC_SINK in _pactl_list("sinks")
    if not ok and AEC_MODE == "on":
        print("[audio] WARNING: CADE_AEC=on but echo cancellation isn't available. "
              "Run ./setup_echo_cancel.sh first. Falling back to the raw device.")
    return ok


AEC_ACTIVE = _detect_aec()

if AEC_ACTIVE:
    # libpulse (used by the ALSA "pulse" device) honors these as default devices,
    # for this process and any aplay it starts.
    os.environ["PULSE_SOURCE"] = AEC_SOURCE
    os.environ["PULSE_SINK"] = AEC_SINK
    INPUT_DEVICE = "pulse"              # sounddevice: ALSA "pulse" -> PipeWire
    APLAY_DEVICE_ARGS = ["-D", "pulse"]
    print("[audio] Echo cancellation ON (mic: echo-cancel-source, speaker: echo-cancel-sink)")
else:
    INPUT_DEVICE = RAW_INPUT_DEVICE
    APLAY_DEVICE_ARGS = []
    print("[audio] Echo cancellation OFF (raw WM8960 mic)")
