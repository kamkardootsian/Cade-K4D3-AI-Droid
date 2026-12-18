#!/bin/bash

# WM8960 speaker volume. Lower it (e.g. 85%) if audio_check.py reports
# clipping or that Cade's echo is louder than your voice.
SPEAKER_VOLUME=100%

amixer -c 0 cset name='Playback Volume' $SPEAKER_VOLUME >/dev/null 2>&1 || true
amixer -c 0 cset name='Headphone Playback Volume' $SPEAKER_VOLUME >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker Playback Volume' $SPEAKER_VOLUME >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker AC Volume' 100% >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker DC Volume' 100% >/dev/null 2>&1 || true

# Let Cade reach your PipeWire session (needed for echo cancellation) even
# when started from cron/boot rather than a terminal.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# Activate venv and run Cade
cd /home/seanakutagawa/Droid
source venv/bin/activate
exec python -u cade_brain.py
exec python -u cade_console.py
