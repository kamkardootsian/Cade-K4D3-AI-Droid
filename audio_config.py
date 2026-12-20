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

# ---- Which mic Cade listens with (run audio_check.py to compare) ----
#   "hat"    : the WM8960 hat mics inside the head (left + right)
#   "webcam" : the USB webcam's mic under the eye
# Override without editing: CADE_MIC=webcam ./start_cade.sh
MIC = os.environ.get("CADE_MIC", "webcam").lower()   # webcam measured ~4x better than hat

# For the stereo hat mic: "left", "right", or "both" (average of the two)
MIC_CHANNEL = os.environ.get("CADE_MIC_CHANNEL", "both").lower()

MIC_DEVICES = {
    "hat": 0,                    # hw:0,0 = WM8960
    "webcam": "HD Web Camera",   # matched by name, so USB order doesn't matter
}
RAW_INPUT_DEVICE = MIC_DEVICES.get(MIC, MIC)

# "Someone is talking" level for each mic (block RMS). Must sit clearly above
# that mic's background noise and below your voice; audio_check.py suggests one.
# Measured on the Pi: hat noise ~0.01 / voice ~0.08; webcam noise ~0.07 / voice ~0.22;
# echo-cancelled webcam: noise ~0.005, Cade's leftover echo ~0.055, voice ~0.31.
SILENCE_THRESHOLDS = {
    "hat": 0.05,
    "webcam": 0.13,
    "aec": 0.12,     # echo-cancelled mic: above Cade's leftover echo, below your voice
}


def _pactl_list(kind: str) -> str:
    try:
        return subprocess.run(
            ["pactl", "list", "short", kind],
            capture_output=True, text=True, timeout=3,
        ).stdout
    except Exception:
        return ""


# Written by setup_echo_cancel.sh. If it exists, echo cancellation is
# *supposed* to be there, so at boot we wait for PipeWire to finish loading
# it instead of silently running the whole session without it.
AEC_CONF_FILE = os.path.expanduser(
    "~/.config/pipewire/pipewire.conf.d/60-cade-echo-cancel.conf")
AEC_WAIT_S = float(os.environ.get("CADE_AEC_WAIT", "20"))


def _aec_present() -> bool:
    if not shutil.which("pactl"):
        return False
    return AEC_SOURCE in _pactl_list("sources") and AEC_SINK in _pactl_list("sinks")


def _detect_aec() -> bool:
    if AEC_MODE == "off":
        return False
    ok = _aec_present()
    expected = AEC_MODE == "on" or os.path.exists(AEC_CONF_FILE)
    if not ok and expected and shutil.which("pactl") and AEC_WAIT_S > 0:
        import time
        print(f"[audio] Waiting up to {AEC_WAIT_S:.0f}s for echo cancellation "
              "to come up (PipeWire may still be starting)...", flush=True)
        deadline = time.monotonic() + AEC_WAIT_S
        while not ok and time.monotonic() < deadline:
            time.sleep(1.0)
            ok = _aec_present()
        print("[audio] Echo cancellation " + ("ready." if ok else
              "never appeared; continuing without it."), flush=True)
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
    print(f"[audio] Echo cancellation OFF (raw mic: {MIC}, channel: {MIC_CHANNEL})")

# ---------- make sure the canceller is wired to the right devices ----------
#
# At boot PipeWire can load the echo canceller before the USB webcam exists.
# Its input then falls back to some other mic (e.g. the clipping hat mic) and
# cancellation barely works for the whole session. Check what it's actually
# connected to and move it to the devices setup_echo_cancel.sh chose.

def _aec_targets() -> tuple:
    try:
        conf = open(AEC_CONF_FILE).read()
    except OSError:
        return None, None
    import re
    def target(props):
        m = re.search(props + r'\s*=\s*\{[^}]*target\.object\s*=\s*"([^"]+)"', conf)
        return m.group(1) if m else None
    return target("capture.props"), target("playback.props")


def _stream_device(kind: str, node_name: str):
    """(stream index, connected device index) for the stream with this node.name."""
    try:
        out = subprocess.run(["pactl", "list", kind], capture_output=True,
                             text=True, timeout=3).stdout
    except Exception:
        return None, None
    key = "Source:" if kind == "source-outputs" else "Sink:"
    for block in out.split("\n\n"):
        if f'node.name = "{node_name}"' not in block:
            continue
        idx = dev = None
        for line in block.splitlines():
            line = line.strip()
            if line.startswith(("Source Output #", "Sink Input #")):
                idx = line.split("#", 1)[1].strip()
            elif line.startswith(key):
                dev = line.split(":", 1)[1].strip()
        return idx, dev
    return None, None


def _device_names(kind: str) -> dict:
    """index -> name, from `pactl list short sources|sinks`."""
    names = {}
    for line in _pactl_list(kind).splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            names[parts[0]] = parts[1]
    return names


def ensure_aec_links(wait_s: float = 10.0) -> None:
    import time
    want = dict(zip(("capture", "playback"), _aec_targets()))
    jobs = [("capture", "source-outputs", "sources", "cade-aec-capture", "move-source-output", "mic"),
            ("playback", "sink-inputs", "sinks", "cade-aec-playback", "move-sink-input", "speaker")]
    for key, kind, devkind, node, move_cmd, label in jobs:
        target = want.get(key)
        if not target:
            continue
        deadline = time.monotonic() + wait_s
        names = _device_names(devkind)
        while target not in names.values() and time.monotonic() < deadline:
            time.sleep(1.0)  # e.g. USB webcam still being detected
            names = _device_names(devkind)
        if target not in names.values():
            print(f"[audio] WARNING: echo-cancel {label} '{target}' not found; "
                  "is it plugged in?", flush=True)
            continue
        idx, dev = _stream_device(kind, node)
        current = names.get(dev or "", dev)
        if idx is None:
            continue
        if current == target:
            print(f"[audio] Echo-cancel {label}: {target} (ok)", flush=True)
            continue
        print(f"[audio] Echo-cancel {label} was on '{current}', moving it to "
              f"'{target}'.", flush=True)
        try:
            subprocess.run(["pactl", move_cmd, idx, target], timeout=3,
                           capture_output=True)
        except Exception as e:
            print(f"[audio] Couldn't move it: {e}", flush=True)


if AEC_ACTIVE and os.environ.get("CADE_AEC_FIX_LINKS", "1") != "0":
    ensure_aec_links()

# With echo cancellation, play through the echo-cancel speaker *explicitly*
# (pacat/paplay name the device), so the canceller always gets the reference
# audio it subtracts. Relying on PULSE_SINK alone isn't guaranteed.
USE_PACAT = AEC_ACTIVE and bool(shutil.which("pacat")) and bool(shutil.which("paplay"))


def raw_player_cmd(rate: int, aplay_extra=()) -> list:
    """Command that plays raw S16_LE mono PCM from stdin at `rate`."""
    if USE_PACAT:
        return ["pacat", "--playback", f"--device={AEC_SINK}", "--format=s16le",
                f"--rate={rate}", "--channels=1", "--latency-msec=60",
                "--client-name=Cade", "--stream-name=Cade voice"]
    return ["aplay", "-q", *APLAY_DEVICE_ARGS, "-t", "raw", "-f", "S16_LE",
            "-r", str(rate), "-c", "1", *aplay_extra, "-"]


def wav_player_cmd(path: str) -> list:
    """Command that plays a WAV file through Cade's speaker."""
    if USE_PACAT:
        return ["paplay", f"--device={AEC_SINK}", path]
    return ["aplay", "-q", *APLAY_DEVICE_ARGS, path]


_CHANNEL_INDEX = {"left": 0, "right": 1}.get(MIC_CHANNEL)

if os.environ.get("CADE_SILENCE_THRESHOLD"):
    SILENCE_THRESHOLD = float(os.environ["CADE_SILENCE_THRESHOLD"])
else:
    SILENCE_THRESHOLD = SILENCE_THRESHOLDS.get("aec" if AEC_ACTIVE else MIC, 0.05)
print(f"[audio] Speech threshold: {SILENCE_THRESHOLD}")


def to_mono(block):
    """Turn a (frames, channels) mic block into mono, honoring MIC_CHANNEL."""
    if block.ndim == 1:
        return block
    if block.shape[1] == 1:
        return block[:, 0]
    if _CHANNEL_INDEX is not None and not AEC_ACTIVE and block.shape[1] > _CHANNEL_INDEX:
        return block[:, _CHANNEL_INDEX]
    return block.mean(axis=1)
