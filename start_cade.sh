#!/bin/bash

#force WM8960 volume to max

amixer -c 0 cset name='Playback Volume' 100% >/dev/null 2>&1 || true
amixer -c 0 cset name='Headphone Playback Volume' 100% >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker Playback Volume' 100% >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker AC Volume' 100% >/dev/null 2>&1 || true
amixer -c 0 cset name='Speaker DC Volume' 100% >/dev/null 2>&1 || true

# Activate venv and run Cade
cd /home/seanakutagawa/Droid
source venv/bin/activate
exec python -u cade_brain.py
exec python -u cade_console.py
