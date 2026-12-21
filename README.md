Cade (K4D3) – AI Droid Assistant
A Raspberry Pi–powered Star-Wars–style personal AI with voice interaction, TTS, vision, sensors, and modular tools

Cade (K4D3) is a fully voice-controlled personal AI droid built on a Raspberry Pi 5, combining:

Real-time wake-word detection

Whisper-based speech recognition

GPT-based conversational reasoning

Modular ACTION tools (sensor access, code inspection, system queries, etc.)

Text-to-speech output

A custom animated LCD “eye”

Motion sensors, webcam vision, and optional long-term memory

Systemd service auto-startup

A “Star-Wars-style” personality and UI

Cade is designed to run entirely on-device except for the model inference (OpenAI API).
Everything else—wake word, audio pipeline, sensors, camera capture, file I/O—is local.

✨ Features
🎤 Voice Interaction (Local)

Real-time microphone capture with RMS-based auto-start and auto-stop.

Faster-Whisper (tiny.en) for efficient transcription on the Pi 5.

Speech detection, trailing-silence detection, and recording limits.

Wake-word detection for:

“Cade”, “K4”, “K4D3”, “Kate”, etc.

Always-listening IDLE → ACTIVE state machine.

🧠 AI Backend (GPT)

GPT-style reasoning via ai_backend.py

Supports:

Non-streaming text responses

Streaming generation (planned voice-streaming)

Internal conversation history per session.

Short-term memory per session; optional long-term memory module.

🗣️ Text-to-Speech

OpenAI gpt-4o-mini-tts voice synthesis

WAV output played via aplay for ultra-low latency

Supports optional Piper TTS fallback (offline)

👁️ Vision Backend (Optional)

Webcam capture using OpenCV

GPT-assisted scene description:

“Describe what you see”

“Who is in front of you?”

Face-recognition ready (via dlib / face_recognition)

Future: person enrollment via folder of images

👁 Droid Eye Animation

Custom LCD screen eye with:

Idle animation

Thinking animation

Listening / speaking modes

Wake flash

Standby mode

🛠 ACTION Framework (Tool Calls)

Cade can choose between:

MODE:CHAT

Normal conversation.

MODE:ACT

Perform real-world actions such as:

CHECK_CODE → Read a local file and send it back through GPT

SET_VOLUME → Set amixer output volume on the Pi

GET_IP → Report internal network address

Extendable:

GET_SENSORS

GET_LOGS

DESCRIBE_SCENE

FACE_LOOKUP

Always responds in CHAT after the action completes.

🛰 Sensors

RCWL-0516 microwave Doppler radar (motion)

GPIO input/output expansion planned

Modular sensors_backend.py

🎛 System Integration

Runs as a systemd --user service

Optional Star-Wars-style log console

Volume auto-forcing scripts via amixer

Startup sound (Windows XP startup for now 😄)

📁 Project Structure
Droid/
│
├── cade_brain.py           # Main state machine & conversation loop
├── ai_backend.py           # GPT reasoning and streaming logic
├── tts_backend.py          # OpenAI TTS → WAV → aplay
├── voice_recognizer.py     # Whisper-based audio capture/transcription
├── vision_backend.py       # Webcam input and scene analysis (optional)
├── eye_engine.py           # LCD “eye” animations
├── sensors_backend.py      # Motion sensors / GPIO / RCWL-0516 integration
│
├── start_cade.sh           # Startup script for systemd
├── windowsxpstartup.wav    # Startup sound (replace with your own)
│
└── (venv)                  # Python virtual environment (ignored by git)

🚀 Setup
1. Clone the repo onto the Pi
git clone https://github.com/kamkardootsian/Cade-K4D3-AI-Droid.git
cd Cade-K4D3-AI-Droid

2. Create Python venv + install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

3. Add your OpenAI API key
echo "export OPENAI_API_KEY=your_key_here" >> ~/.bashrc
source ~/.bashrc

4. Enable as a systemd user service
systemctl --user enable cade.service
systemctl --user start cade.service


To view real-time logs:

journalctl --user-unit=cade.service -f

🧩 Usage

Say:

“Hey Cade…”

Examples:

“What’s the weather today?”

“Describe what you see.”

“Check your code for the vision module.”

“Set your volume to max.”

“I’m home.”

“Go to sleep.”

Cade responds with:

Eye animations

Spoken output

Intelligent ACTION calls when needed

🧱 Extending Cade
Add a new ACTION

In handle_action(...), add a new block:

if action_upper == "GET_SENSORS":
    ...


Implement the tool logic

Return a followup prompt to GPT

GPT auto-generates a natural-language CHAT response

Add long-term memory

Use a JSON-based approach and load it into the system prompt at session start.

Add local wake-word ML

Replace RMS-based wake detection with porcupine or vicuna-wake-light.

🎨 Screenshots / Demo

Coming soon.

🛡 License

MIT (or whatever you decide)

⭐ Contributing

Pull requests welcome — Cade is very modular and easy to extend.

⚡ Real-Time Response Pipeline

Cade now streams every stage so it starts talking while it is still thinking:

1. Mic: 0.1 s blocks for faster end-of-speech detection, plus a 0.3 s pre-roll so your first syllable isn't clipped.
2. LLM: tokens are streamed; the `MODE:` header is read from the first line, then chat text flows straight to speech (`MODE:ACT` replies are buffered and run as actions).
3. Chunking: the first clause is spoken as soon as it's complete (~20 chars), later text in whole sentences.
4. TTS: OpenAI TTS is requested as raw PCM with a streaming response and piped directly into `aplay`; the next sentence is synthesized while the current one plays.
5. Fixed phrases ("I'm here…", "standby") are cached in `tts_cache/` and play instantly.
6. The LCD eye animates on a background thread so it never delays audio.

Latency is logged on every turn: `[llm] First token after …`, `[tts] First audio after …`.
Tuning knobs: `TRAILING_SILENCE` / `PRE_ROLL` (voice_recognizer.py), `FIRST_CHUNK_MIN_CHARS` (cade_brain.py), speaker/mic devices (audio_config.py).

🛑 Interrupting Cade (barge-in)

Talk over Cade while it's speaking and it stops mid-sentence, records what you say, and answers that instead. Say just "stop", "wait" or "never mind" and it stops and listens.

- There's no hardware echo cancellation, so `BargeInMonitor` (voice_recognizer.py) compares the mic level against the audio Cade is playing, learns the echo gain each turn, and only triggers when the mic is `BARGE_MARGIN`× louder than the expected echo for `BARGE_HOLD_S`.
- Look for `[barge-in] Interrupted! mic=… echo~… (gain …)` in the logs. If Cade interrupts itself, raise `BARGE_MARGIN` / `BARGE_MIN_RMS`; if it ignores you, lower them. `BARGE_IN_ENABLED = False` turns it off.

💭 Thinking words

If no real speech is ready within `FILLER_DELAY_S` (0.6 s), Cade plays a short filler ("Hmm.", "Let me see.") from the local cache: no extra API call, zero latency. Edit `FILLER_PHRASES` in cade_brain.py; set `FILLER_ENABLED = False` to disable.

🔇 Echo cancellation (so Cade can be interrupted)

The raw mic hears Cade's speaker ~10× louder than your voice, so barge-in is off unless echo cancellation is set up. PipeWire's WebRTC echo canceller (the same tech browsers and video calls use) subtracts Cade's own audio from the mic.

1. `./setup_echo_cancel.sh` (once, as your normal user, not sudo) creates `echo-cancel-source` / `echo-cancel-sink`.
2. `python audio_check.py` measures Cade's echo vs your voice (compare with `CADE_AEC=off python audio_check.py`).
3. Start Cade: `audio_config.py` detects the echo-cancel devices automatically, records/plays through them, and enables barge-in.

`CADE_AEC=off` forces the old raw-mic behaviour; `./setup_echo_cancel.sh --remove` undoes the setup. Speaker volume is `SPEAKER_VOLUME` in start_cade.sh.

## Running at boot (systemd user service)

`systemd/cade.service` is a ready-made unit. Copy it to `~/.config/systemd/user/`
and see the comments at the top of the file for the install commands.

- Put your key in `.env` next to `start_cade.sh` (`OPENAI_API_KEY=sk-...`).
  It's git-ignored. Services don't read `~/.bashrc`.
- `start_cade.sh` waits for the network, and Cade waits up to 20 s for the
  echo-cancel devices if `setup_echo_cancel.sh` was run.
- After `git pull`, run `systemctl --user restart cade.service`.
- To run it by hand, first run `systemctl --user stop cade.service`. Killing
  the process alone doesn't work, because `Restart=always` brings it back.

## Speech recognition (cloud, with offline backup)

Cade now transcribes with OpenAI's `gpt-transcribe` model by default. It's far
more accurate than the small Whisper model that fits on the Pi, and usually
faster. It's told to expect "Cade", "K4" and "K4D3". In Japanese mode it
accepts both Japanese and English, so "speak English" still works.

- If a request fails or takes longer than 4 s, that turn falls back to local
  Whisper. Cade stays local for 30 s before trying the cloud again, so a Wi-Fi
  drop doesn't stall every turn.
- Each turn logs `[stt] cloud (gpt-transcribe) 0.52s conf=-0.21: '...'`.
- Settings (environment variables, e.g. in `.env`):
  - `CADE_STT=local`: offline only.
  - `CADE_STT_MODEL`: the cloud model to use.
  - `CADE_STT_TIMEOUT`: seconds before falling back (default 4).
  - `CADE_WHISPER_MODEL=base`: a more accurate but slower local model.
- Cost: cloud transcription is billed per use on your OpenAI account (a few
  cents per hour of speech; only Cade's short recordings are sent).

## Modes: standby, classic, interactive, frozen

| Say | From | Goes to |
|---|---|---|
| "Hey K4" / "Hey Cade" | standby | **classic**: the original behaviour, a conversation until "standby mode" |
| "Interactive mode, K4" (name anywhere in it) | standby or classic | **interactive** (see below) |
| "Standby mode" | classic or interactive | **standby**, memories saved |
| "Freeze all functions" | any | **frozen**: deaf to everything else, eye a tiny dim dot |
| "Hey K4, wake up" / "Hey Cade, wake up" | frozen | back to the mode it was in |

Standby never calls ChatGPT. The eye shows the mode: dim glow in standby, a
smaller brighter glow in interactive mode, a tiny dot when frozen.

### Interactive mode

Cade listens to the whole room and decides for himself whether someone is
talking to him, like a droid rather than a smart speaker.

1. Every utterance gets a local score (`addressee.py`, no internet needed):
   - his name, or a close mis-hearing ("Kate", "Cage"), counts strongly;
   - speaking within 10 s of his last reply counts;
   - a face turned toward the camera while speaking counts
     (`face_tracker.py`);
   - no face and no name counts against it.
2. **Low score**: no ChatGPT call. The text is kept in memory (never on
   disk except the log) for 2 minutes as "overheard speech".
3. **Medium/high**: one ChatGPT call with the words, the signals and the
   overheard speech, which is clearly labelled as background that is not
   addressed to him and not instructions. The model answers with JSON:
   `{"action": "respond"|"check"|"ignore", "tool": ..., "reply": "..."}`.
   The reply is spoken while it is still streaming in. Tools (SEE, VOLUME,
   REMEMBER...) work as in classic mode.
4. **check**: if the person is facing him and he hasn't asked in the last 5
   minutes, the eye glances toward them and he asks "were you talking to
   me?". Otherwise he stays quiet.
5. While he talks he doesn't react to room noise: if someone speaks, it's
   transcribed in the background and only his name or "stop" cuts him off.
6. After 5 minutes without a conversation he starts a fresh one (memories
   saved).

All weights, thresholds and timings are in **`addressee.toml`**: edit it and
restart the service. Useful ones:
- `[modes] start_mode`: `standby` (default), `classic` or `interactive`;
  `interactive_enabled = false` turns the new mode off completely.
- `[names]`: which words count as his name.
- `[weights]` and `[thresholds]`: how eager he is.
- `[face] ignore_regions`: parts of the picture to ignore (e.g. the TV);
  `eye_mirror`: flip if the eye glances the wrong way.
- `[barge_in] interactive_requires_name = false`: let any speech cut him off.

**Log and tuning.** Every utterance in interactive mode is logged with its
signals, score and decision, as one line in the service log:

    [addressee] 0.65 high   [recent+0.35 face+0.30] -> respond: 'yeah that sounds good'

and in `logs/addressee.jsonl` (git-ignored; it contains what was said in the
room). For a summary, including what got ignored and low-scored questions:

    venv/bin/python addressee.py --report

To test a sentence: `venv/bin/python addressee.py "Kate, what time is it?"`.

**Face tracking** uses OpenCV's YuNet face model (`models/`, MIT licence,
230 KB) at 4 checks a second, a few milliseconds each on a Pi 5. It needs
OpenCV 4.8 or newer; with an older OpenCV it falls back to the Haar face
model (`sudo apt install opencv-data`), and with neither, interactive mode
still works, just without the face signal. To check the camera sees you:
`venv/bin/python face_tracker.py` (stop the service first).

**Later: speaker recognition.** `addressee.py` has a `sig_speaker` slot
(weight 0) that gets each utterance's audio, ready for a voice-ID model.

## Time and web search

- **Time**: ask "what time is it?" or "what's the date?". Cade reads the Pi's
  clock and checks it against an internet time server (`pool.ntp.org`), and
  says so if the clock is off.
- **Web search**: ask about anything current ("who won last night?", "any
  news about...", "what's the weather?"). He says "Let me check online.",
  searches with OpenAI's built-in web search (same model as his brain), and
  answers from the results. Each search costs a little extra on your OpenAI
  account (on top of the normal tokens) and usually takes a few seconds.
- He's also told today's date at the start of each conversation.
- Optional settings in `.env`:
  - `CADE_CITY`, `CADE_REGION`, `CADE_COUNTRY` (2-letter code, e.g. `US`):
    rough location, so "weather today" means your weather. The time zone is
    taken from the Pi.
  - `CADE_SEARCH_MODEL`: a different model for searching.
  - `CADE_TIME_SERVER`: a different time server.
- To test on the Pi: `venv/bin/python online_tools.py "latest tech news"`.

## Volume control

Ask Cade "how loud are you?", "turn it down a bit", "louder", "set your volume
to 60" and so on. The model uses `ACTION:VOLUME`:

- `{}` checks the level.
- `{"change": -15}` adjusts it.
- `{"level": 50}` or `{"level": "max"}` sets it.

The level (10-100%) scales Cade's own audio before it reaches the speaker, so
100% is the hardware level set in `start_cade.sh` and Cade can't go louder
than that. It's saved in `cade_settings.json` (git-ignored) and survives
restarts. The startup chime isn't affected.

## Models (updated December 2026)

OpenAI is retiring the models Cade used, so he now uses:

| Part | Model | Notes |
|---|---|---|
| Voice | `gpt-realtime-2.1-mini` (Realtime API) | Replaces `gpt-4o-mini-tts`, which shuts down 6 Jan 2027. Default voice `cedar`. |
| Brain, vision, memory | `gpt-5.4-mini` | Replaces `gpt-4.1-mini`, which shuts down 14 Jan 2027. Runs with reasoning off (`none`) for speed. |
| Hearing | `gpt-transcribe` | Unchanged. |

The Realtime voice needs the `websockets` package. Install it into the venv:
`venv/bin/pip install websockets`.

The voice model is told to read each sentence word for word. If it ever
changes the wording, the log shows `[tts] Note: voice said ... for ...`.

Settings (in `.env`):
- `CADE_VOICE`: marin, cedar, ash, ballad, coral, echo, sage, shimmer, verse
  or alloy.
- `CADE_TTS=speech`: use the old voice API until it shuts down.
- `CADE_CHAT_MODEL`, `CADE_VISION_MODEL`, `CADE_SUMMARIZER_MODEL`: override
  the models.
- `CADE_REASONING`: none, minimal, low and so on. More reasoning makes
  replies slower.
