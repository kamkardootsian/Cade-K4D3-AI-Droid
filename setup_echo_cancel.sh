#!/bin/bash
#
# setup_echo_cancel.sh
#
# Turns on PipeWire's WebRTC echo canceller for the WM8960 sound card, so
# Cade's mic stops hearing Cade's own voice. Creates two virtual devices:
#   echo-cancel-source : the cleaned-up mic   (Cade records from this)
#   echo-cancel-sink   : the speaker it plays to (Cade plays through this)
#
# Run once as your normal user (NOT with sudo):
#   ./setup_echo_cancel.sh          # use the hat mic (WM8960)
#   ./setup_echo_cancel.sh webcam   # use the USB webcam's mic
# Undo:
#   ./setup_echo_cancel.sh --remove

set -e

CONF_DIR="$HOME/.config/pipewire/pipewire.conf.d"
CONF="$CONF_DIR/60-cade-echo-cancel.conf"

restart_pipewire() {
    systemctl --user restart pipewire pipewire-pulse wireplumber
    sleep 3
}

if [ "$1" = "--remove" ]; then
    rm -f "$CONF"
    restart_pipewire
    echo "Removed echo cancellation config. Cade will use the raw mic again."
    exit 0
fi

if [ "$(id -u)" = "0" ]; then
    echo "Run this as your normal user, not with sudo."
    exit 1
fi

# Remove any previous config first, so we detect the *real* devices
rm -f "$CONF"
restart_pipewire

# The WM8960 shows up in PipeWire as e.g. "alsa_output.platform-soc_107c000000_sound..."
WM8960_PATTERN="wm8960|platform-soc.*_sound"
SINK=$(pactl list short sinks | awk -v pat="$WM8960_PATTERN" 'tolower($2) ~ pat && tolower($2) !~ /hdmi/ {print $2; exit}')
if [ -z "$SINK" ]; then
    # Fallback: the only non-HDMI hardware speaker
    SINK=$(pactl list short sinks | awk '$2 ~ /^alsa_output/ && tolower($2) !~ /hdmi/ {print $2}' | head -n 1)
fi
MIC_CHOICE="${1:-hat}"
if [ "$MIC_CHOICE" = "webcam" ]; then
    MIC_PATTERN="camera|usb"
else
    MIC_PATTERN="$WM8960_PATTERN"
fi
SOURCE=$(pactl list short sources | awk -v pat="$MIC_PATTERN" 'tolower($2) ~ pat && $2 !~ /monitor/ {print $2; exit}')

if [ -z "$SINK" ] || [ -z "$SOURCE" ]; then
    echo "Couldn't find the speaker or the '$MIC_CHOICE' mic in PipeWire. Here's what it sees:"
    echo "--- sinks ---";   pactl list short sinks
    echo "--- sources ---"; pactl list short sources
    exit 1
fi

echo "Speaker: $SINK"
echo "Mic:     $SOURCE"

mkdir -p "$CONF_DIR"
cat > "$CONF" <<EOF
# Created by Cade's setup_echo_cancel.sh
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name = aec/libspa-aec-webrtc
      aec.args = {
        webrtc.high_pass_filter  = true
        webrtc.noise_suppression = true
        webrtc.gain_control      = false
        webrtc.extended_filter   = true
        webrtc.delay_agnostic    = true
      }
      capture.props  = { node.name = "cade-aec-capture"  target.object = "$SOURCE" node.passive = true }
      source.props   = { node.name = "echo-cancel-source" node.description = "Cade echo-cancelled mic" }
      sink.props     = { node.name = "echo-cancel-sink"   node.description = "Cade echo-cancelled speaker" }
      playback.props = { node.name = "cade-aec-playback" target.object = "$SINK" node.passive = true }
    }
  }
]
EOF

restart_pipewire

if pactl list short sources | grep -q echo-cancel-source && \
   pactl list short sinks   | grep -q echo-cancel-sink; then
    echo
    echo "Echo cancellation is ON."
    echo "Next: python audio_check.py   (measures how well it works)"
else
    echo
    echo "PipeWire didn't create the echo-cancel devices. Recent PipeWire logs:"
    journalctl --user -u pipewire -n 30 --no-pager
    exit 1
fi

# Help find how Cade auto-starts (it needs to run inside your user session
# to reach PipeWire)
echo
echo "--- Looking for how Cade auto-starts ---"
crontab -l 2>/dev/null | grep -iE "cade|droid" && echo "(found in crontab)"
grep -rlsiE "cade|start_cade" "$HOME/.config/autostart" /etc/xdg/autostart /etc/rc.local \
    "$HOME/.config/systemd/user" "$HOME/.config/lxsession" "$HOME/.config/wayfire.ini" \
    "$HOME/.config/labwc" /etc/systemd/system 2>/dev/null || true
systemctl --user list-units --type=service --all 2>/dev/null | grep -iE "cade|droid|k4" || true
