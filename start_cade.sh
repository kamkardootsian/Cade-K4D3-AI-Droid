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

cd /home/seanakutagawa/Droid

# Optional: put OPENAI_API_KEY=sk-... in a .env file next to this script
# (it's in .gitignore, so it never gets pushed). systemd services don't read
# ~/.bashrc, so this is the reliable place for the key.
if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

# At boot Wi-Fi can take a while. Wait (up to 60s) until OpenAI's hostname
# resolves, instead of crashing/looping on the first request.
for i in $(seq 1 60); do
    if getent hosts api.openai.com >/dev/null 2>&1; then
        break
    fi
    [ "$i" = 1 ] && echo "[start] Waiting for the network..."
    sleep 1
done

# Activate venv and run Cade
source venv/bin/activate

# Checked after the venv, since some setups export the key in venv/bin/activate.
if [ -z "$OPENAI_API_KEY" ]; then
    echo "[start] WARNING: OPENAI_API_KEY is not set - Cade won't be able to think or talk."
fi
exec python -u cade_brain.py
