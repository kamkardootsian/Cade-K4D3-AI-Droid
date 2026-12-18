"""
cade_brain.py

Conversation / state machine layer for K4D3 ("Cade").

Responsibilities:
- IDLE state: wait for a wake word ("K4", "K4D3", "Cade", etc.)
- When woken, create a new conversation history via ai_backend.new_history()
- ACTIVE state: carry on a back-and-forth conversation using ai_backend.generate_response()
- Detect shutdown phrases ("shut down", "thank you", "goodbye", etc.) and
  return to IDLE when heard.

Audio input is handled by voice_recognizer.listen_and_transcribe_auto(),
which:
- waits for you to start talking
- stops after trailing silence
- returns one utterance as text
"""
from __future__ import annotations


import json
from pathlib import Path

import re
from typing import List, Dict
from vision_backend import describe_scene
from voice_recognizer import listen_and_transcribe_auto, BargeInMonitor, transcribe
from ai_backend import new_history, generate_response, generate_response_streaming

from tts_backend import speak, speak_cached, prewarm_cache, cached_pcm, SpeechStream
import subprocess
import threading
import queue
import time
import os
import shutil
import random
import socket

from eye_engine import DroidEye   # ?? add this

def get_internal_ip():
    """Return the Pi's internal LAN IP address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Doesn't need to be reachable — just forces OS to pick the right adapter
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "Unknown"


# --------- CONFIG: wake words & shutdown phrases ---------

# All the ways you might say the assistant's name
WAKE_WORDS = [
    "k4",
    "k 4",
    "k4d3",
    "k4 d3",
    "cade",
    "kade",
    "kayde",
    "kadee",
    "kate"
]

# Phrases that end an active conversation session
SHUTDOWN_PHRASES = [
    "shutdown",
    "go to sleep",
    "you can sleep",
    "stand by",
    "standby",
    "that'll be all",
    "that will be all",
    "goodbye",
    "good bye",
    "bye cade",
    "bye kate",
    "bye kade",
    "see you later"
]
THINKING_PHRASES = [
    "Hmm...",
    ""
]

def quick_thinking_ack(eye=None):
    """Short filler while we spin up the real response."""
    return
#    phrase = random.choice(THINKING_PHRASES)
#    if eye:
        # quick little flicker so it feels alive
#        eye.thinking(cycles=3)
#    speak(phrase)

def play_sound(path: str) -> None:
    """
    Play a WAV file using aplay (most reliable on Raspberry Pi).
    aplay does NOT support MP3, so file must be .wav.
    """
    # Confirm file exists
    if not os.path.exists(path):
        print(f"[play_sound] File not found: {path}")
        return

    # Confirm aplay is installed
    if not shutil.which("aplay"):
        print("[play_sound] 'aplay' not found. Install with: sudo apt install alsa-utils")
        return

    try:
        subprocess.Popen(
            ["aplay", "-q", path],   # -q makes it quiet (no ALSA spam)
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"[play_sound] Playing {path} with aplay")
    except Exception as e:
        print(f"[play_sound] Failed to play {path}: {e}")

# --------- TEXT NORMALIZATION HELPERS ---------

def normalize(text: str) -> str:
    """
    Normalize text for matching:
    - lowercase
    - strip non alphanumerics to spaces
    - collapse multiple spaces
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_wake_word(text: str) -> bool:
    """
    Returns True if the utterance contains a wake word.

    This is intentionally a bit permissive so that:
    - "cade"
    - "hey cade"
    - "okay k4d3"
    - "yo k4, what's up"
    all count.
    """
    norm = normalize(text)
    if not norm:
        return False

    padded = f" {norm} "
    for ww in WAKE_WORDS:
        ww_norm = normalize(ww)
        if ww_norm == "":
            continue

        # exact match: "cade"
        if norm == ww_norm:
            return True

        # at start: "cade what's the weather"
        if norm.startswith(ww_norm + " "):
            return True

        # in middle: "hey cade what's up"
        if f" {ww_norm} " in padded:
            return True

    return False

def strip_wake_word(text: str) -> str:
    """
    Remove the FIRST occurrence of a wake word and return ONLY what comes
    *after* it in the utterance.

    Examples (normalized):
        "cade what's the weather"        -> "what's the weather"
        "hey cade what's up"             -> "what's up"
        "okay k4d3 tell me a joke"       -> "tell me a joke"
        "cade"                           -> ""
    """
    norm = normalize(text)
    if not norm:
        return ""

    padded = f" {norm} "

    for ww in WAKE_WORDS:
        ww_norm = normalize(ww)
        if not ww_norm:
            continue

        marker = f" {ww_norm} "
        idx = padded.find(marker)
        if idx != -1:
            # everything AFTER the wake word
            after = padded[idx + len(marker):].strip()
            return after

    # no wake word found, just return normalized text
    return norm


def is_shutdown(text: str) -> bool:
    """
    True if this utterance should end the ACTIVE session and return to IDLE.
    """
    norm = normalize(text)
    if not norm:
        return False

    for phrase in SHUTDOWN_PHRASES:
        phrase_norm = normalize(phrase)
        if phrase_norm and phrase_norm in norm:
            return True

    return False

def get_streamed_reply(history, user_text: str) -> str:
    """Collect a full streamed reply as one string (no speech)."""
    return "".join(generate_response_streaming(history, user_text))


# --------- REAL-TIME STREAMING: LLM tokens -> sentences -> TTS ---------

# Fixed phrases are cached to disk so they play with ~zero latency.
WAKE_REPLY = "I'm here. What can I do for you?"
STANDBY_REPLY = "Okay, going into standby mode."

_SENTENCE_END = re.compile(r'([.!?]+["\')\]]?)(\s+)')
_SOFT_BREAK = re.compile(r'([,;:\u2014])(\s+)')
FIRST_CHUNK_MIN_CHARS = 20   # speak the first clause early to cut latency
CHUNK_MIN_CHARS = 40         # later chunks can be longer (fewer TTS calls)


class SentenceChunker:
    """
    Accumulates streamed tokens and emits speakable chunks.

    The first chunk is released at the first sentence end OR a comma/colon
    after FIRST_CHUNK_MIN_CHARS, so Cade starts talking ASAP. Later chunks
    are whole sentences (merged up to CHUNK_MIN_CHARS) so the voice keeps
    natural prosody.
    """

    def __init__(self):
        self.buf = ""
        self.emitted_any = False

    def feed(self, text: str) -> List[str]:
        self.buf += text
        out: List[str] = []
        while True:
            min_len = CHUNK_MIN_CHARS if self.emitted_any else FIRST_CHUNK_MIN_CHARS
            cut = None
            for m in _SENTENCE_END.finditer(self.buf):
                if m.end(1) >= min_len or not self.emitted_any:
                    cut = m.end(1)
                    break
            if cut is None and not self.emitted_any:
                for m in _SOFT_BREAK.finditer(self.buf):
                    if m.end(1) >= FIRST_CHUNK_MIN_CHARS:
                        cut = m.end(1)
                        break
            if cut is None and "\n" in self.buf:
                idx = self.buf.index("\n")
                if self.buf[:idx].strip():
                    cut = idx
            if cut is None:
                break
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:].lstrip()
            if piece:
                out.append(piece)
                self.emitted_any = True
        return out

    def flush(self) -> List[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []


# --- "Thinking words": instant, pre-cached filler clips ---
# If no real speech is ready after FILLER_DELAY_S, play a short filler from
# disk (no API call, zero latency) while the LLM/TTS catch up.
FILLER_ENABLED = True
FILLER_DELAY_S = 0.6
FILLER_PHRASES = [
    "Hmm.",
    "Let me see.",
    "Ah.",
    "Right.",
    "Processing.",
    "One sec.",
]

# Interruptions that mean "stop talking" rather than a new request
STOP_PHRASES = {
    "stop", "stop it", "stop talking", "never mind", "nevermind", "quiet",
    "be quiet", "shut up", "enough", "that s enough", "ok stop", "okay stop",
    "wait", "hold on", "cade stop", "k4 stop", "kate stop",
}


def is_stop_phrase(text: str) -> bool:
    return normalize(text) in STOP_PHRASES


def stream_reply_and_speak(history, user_text: str, eye=None,
                           original_user_text: str | None = None) -> str | None:
    """
    Stream the model's reply and speak it sentence-by-sentence while it is
    still being generated. The user can interrupt (barge in) at any time.

    - Peeks at the first line for the MODE header.
    - MODE:CHAT (or no header): streams the text straight into TTS.
    - MODE:ACT: buffers silently, then runs handle_action().

    Returns:
        None            -> Cade finished speaking normally
        str (maybe "")  -> the user interrupted; this is what they said
    """
    t0 = time.time()
    raw = ""
    mode = None            # None = undecided, "CHAT", "ACT"
    pending = ""           # text received before the mode is decided
    chunker = SentenceChunker()
    spoken_any = False
    queue_lock = threading.Lock()
    monitor = None

    def on_first_audio():
        nonlocal monitor
        if eye:
            eye.speaking()
        monitor = BargeInMonitor(speech.playback_level, on_trigger=speech.stop).start()

    speech = SpeechStream(on_first_audio=on_first_audio)

    def say(piece: str):
        with queue_lock:
            speech.say(piece)
        print(f"[speak] {piece}")

    def filler_timer():
        time.sleep(FILLER_DELAY_S)
        with queue_lock:
            if speech.text_queued.is_set() or speech.stopped:
                return
            choices = [p for p in FILLER_PHRASES if cached_pcm(p)]
            if not choices:
                return
            phrase = random.choice(choices)
            print(f"[filler] {phrase}")
            speech.play_clip(cached_pcm(phrase), label="")

    if FILLER_ENABLED:
        threading.Thread(target=filler_timer, daemon=True).start()

    gen = generate_response_streaming(history, user_text)
    first_token = True
    for token in gen:
        if speech.stopped:
            break
        if first_token:
            first_token = False
            print(f"[llm] First token after {time.time() - t0:.2f}s")
        raw += token

        if mode is None:
            pending += token
            head = pending.lstrip()
            upper = head.upper()
            if upper.startswith("MODE:"):
                if "\n" not in head:
                    continue  # wait for the full header line
                header, rest = head.split("\n", 1)
                mode = "ACT" if header.upper().startswith("MODE:ACT") else "CHAT"
                pending = rest
            elif len(head) >= 5 or (head and not "MODE:".startswith(upper[:5])):
                mode = "CHAT"   # model skipped the header; treat as chat
            else:
                continue
            if mode == "CHAT":
                token = pending
                pending = ""
            else:
                continue

        if mode == "CHAT":
            for piece in chunker.feed(token):
                say(piece)
                spoken_any = True

    # ---------- interrupted while generating / speaking ----------
    def handle_interrupt() -> str:
        gen.close()  # stop pulling tokens (history append is skipped)
        heard = " ".join(speech.spoken).strip()
        # Keep history honest: user msg is already in; record what was said.
        if history and history[-1]["role"] == "user":
            history.append({
                "role": "assistant",
                "content": (heard + " [interrupted by user]").strip(),
            })
        audio = monitor.wait_for_utterance() if monitor else None
        said = transcribe(audio) if audio is not None and audio.size else ""
        print(f"[barge-in] User said: {said!r}")
        return said

    if speech.stopped:
        return handle_interrupt()

    print(f"[llm] Reply complete after {time.time() - t0:.2f}s")

    if mode == "ACT":
        speech.finish()            # let any filler finish
        if monitor:
            monitor.stop()
            if monitor.wait_for_utterance() is not None:
                return handle_interrupt()
        _, action, args, _ = parse_model_reply(raw)
        print(f"[stream] MODE:ACT action={action} args={args}")
        return handle_action(action, args, history, original_user_text or user_text, eye)

    # CHAT (or undecided with very short reply)
    if mode is None and pending.strip() and not pending.strip().upper().startswith("MODE:"):
        chunker.feed(pending)
    for piece in chunker.flush():
        say(piece)
        spoken_any = True
    if not spoken_any:
        say("I'm not sure what to say.")

    print(f"Cade: {raw}")
    speech.finish()  # block until audio done (or until interrupted)
    if speech.stopped:
        # The full reply is already in history; replace it with what was heard.
        if history and history[-1]["role"] == "assistant":
            heard = " ".join(speech.spoken).strip()
            history[-1]["content"] = (heard + " [interrupted by user]").strip()
        audio = monitor.wait_for_utterance() if monitor else None
        said = transcribe(audio) if audio is not None and audio.size else ""
        print(f"[barge-in] User said: {said!r}")
        return said
    if monitor:
        monitor.stop()
        monitor.wait_for_utterance()
    return None


class AsyncEye:
    """
    Runs DroidEye animations on a background thread so SPI drawing never
    delays the audio/LLM pipeline. Only the most recent request is kept.
    """

    def __init__(self, eye):
        self._eye = eye
        self._q: "queue.Queue" = queue.Queue(maxsize=1)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            name, args, kwargs = self._q.get()
            try:
                getattr(self._eye, name)(*args, **kwargs)
            except Exception as e:
                print(f"[eye] {name} failed: {e}")

    def __getattr__(self, name):
        def call(*args, **kwargs):
            item = (name, args, kwargs)
            try:
                self._q.put_nowait(item)
            except queue.Full:
                try:
                    self._q.get_nowait()   # drop the stale request
                except queue.Empty:
                    pass
                try:
                    self._q.put_nowait(item)
                except queue.Full:
                    pass
        return call


def parse_model_reply(content: str):
    """
    Parse the model reply into:
    - mode: "CHAT" or "ACT"
    - action: str or None
    - args: dict or None
    - chat_text: str or None

    Expected formats:

    MODE:CHAT
    <text to speak>

    or

    MODE:ACT
    ACTION:<ACTION_NAME>
    ARGS:<JSON>
    """
    if not content:
        return "CHAT", None, None, ""

    lines = [l.strip() for l in content.splitlines() if l.strip()]
    if not lines:
        return "CHAT", None, None, ""

    first = lines[0].upper()
    # Default fallback
    if not first.startswith("MODE:"):
        return "CHAT", None, None, content

    if first.startswith("MODE:CHAT"):
        chat_text = "\n".join(lines[1:]).strip()
        if not chat_text:
            chat_text = ""  # avoid None
        return "CHAT", None, None, chat_text

    if first.startswith("MODE:ACT"):
        action = None
        args = {}
        for line in lines[1:]:
            if line.upper().startswith("ACTION:"):
                action = line.split(":", 1)[1].strip()
            elif line.upper().startswith("ARGS:"):
                arg_str = line.split(":", 1)[1].strip()
                try:
                    args = json.loads(arg_str) if arg_str else {}
                except Exception as e:
                    print(f"[parse_model_reply] Failed to parse ARGS JSON: {e}")
                    args = {}
        return "ACT", action, args, None

    # Unknown mode -> treat as normal chat
    return "CHAT", None, None, content
    
def handle_action(action: str | None,
                  args: Dict | None,
                  history,
                  user_text: str,
                  eye: DroidEye | None):
    """
    Handle MODE:ACT frames.

    - Reads a file
    - Sends its contents back through the model as a follow-up
    - Speaks the final result

    add more actions here (GET_SENSORS, GET_LOGS, etc.).
    """
    if not action:
        print("[handle_action] No ACTION provided, ignoring.")
        return None

    args = args or {}
    action_upper = action.upper()
    print(f"[handle_action] ACTION={action_upper}, ARGS={args}")

    followup_prompt = None

    if action_upper == "CHECK_CODE":
        file_path = args.get("file", "cade_brain.py")
        try:
            path = Path(file_path)
            if not path.exists():
                tool_result = f"[CHECK_CODE] File not found: {file_path}"
            else:
                code = path.read_text(encoding="utf-8", errors="ignore")
                tool_result = (
                    f"Here is the current content of {file_path}:\n\n"
                    f"{code}"
                )
        except Exception as e:
            tool_result = f"[CHECK_CODE] Error reading {file_path}: {e}"

        followup_prompt = (
            "You previously requested ACTION:CHECK_CODE.\n"
            f"The file contents are below:\n\n{tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode."
        )

    elif action_upper == "SEE":
        # Let the user know we're working; the camera + vision call takes a moment.
        speak_cached("One moment, let me look.")
        try:
            desc = describe_scene()
            tool_result = f"The camera sees: {desc}"
        except Exception as e:
            tool_result = f"[SEE] Error using camera: {e}"

        followup_prompt = (
            "You previously requested ACTION:SEE.\n"
            f"Vision result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, briefly."
        )

    if followup_prompt is None:
        fallback = f"I tried to perform an action called {action}, but I don't know how to handle that yet."
        print(f"[handle_action] Unknown action '{action}', falling back to chat.")
        if eye:
            eye.speaking()
        speak(fallback)
        return None

    if eye:
        eye.thinking()
    # Stream the follow-up straight into speech
    return stream_reply_and_speak(history, followup_prompt, eye, original_user_text=user_text)


def handle_model_reply(history,
                       user_text: str,
                       reply: str,
                       eye: DroidEye | None):
    """
    Central place to interpret the model reply and decide whether to:
    - speak it (MODE:CHAT)
    - run an internal action (MODE:ACT)
    """
    mode, action, args, chat_text = parse_model_reply(reply)
    print(f"[handle_model_reply] mode={mode}, action={action}, args={args}")

    if mode == "ACT":
        # Do NOT send anything to TTS yet; run the action pipeline instead
        handle_action(action, args, history, user_text, eye)
        return

    # Default / MODE:CHAT
    text_to_speak = chat_text if chat_text is not None else reply
    if not text_to_speak:
        text_to_speak = "I'm not sure what to say."

    print(f"Cade: {text_to_speak}")
    if eye:
        eye.speaking()
    speak(text_to_speak)
# --------- MAIN CONVERSATION LOOP ---------

def cade_loop() -> None:
    print("Cade is online. Say its name to wake it up.")

    # ?? Try to bring up the eye, but don't die if it fails
    eye = None
    if DroidEye is not None:
        try:
            eye = AsyncEye(DroidEye())
            print("[eye] DroidEye initialized (async).")
            eye.idle()
        except Exception as e:
            print(f"[eye] Failed to init DroidEye: {e}")
            eye = None
    else:
        print("[eye] DroidEye class not available; running headless.")

    # ?? Play startup sound once on boot
    startup_sound = os.path.join(os.path.dirname(__file__), "windowsxpstartup.wav")
    print(f"[main] Startup sound path: {startup_sound}")
    play_sound(startup_sound)

    # Pre-synthesize fixed phrases in the background so they play instantly.
    threading.Thread(
        target=prewarm_cache,
        args=([WAKE_REPLY, STANDBY_REPLY, "One moment, let me look."] + FILLER_PHRASES,),
        daemon=True,
    ).start()

    while True:
        # -------- IDLE STATE --------
        print("\n[STATE] IDLE waiting for wake word...")
        if eye:
            eye.idle()

        utterance = listen_and_transcribe_auto()
        if not utterance:
            continue

        print(f"[IDLE] Heard: {utterance!r}")

        if not has_wake_word(utterance):
            print("[wake] No wake word detected (ignoring).")
            continue

        # Visual: wake flash
        if eye:
            eye.wake_flash()

        command = strip_wake_word(utterance)
        print(f"[wake] Wake word detected. Initial command after strip: {command!r}")

        history = new_history()

        # Eye: active listening posture
        if eye:
            eye.listening()

        # -------- FIRST RESPONSE --------
        next_utterance = None   # set when the user interrupts Cade
        if command:
            if eye:
                eye.thinking()
            next_utterance = stream_reply_and_speak(history, command, eye)
        else:
            # No explicit command after wake word (cached -> instant)
            print(f"Cade: {WAKE_REPLY}")
            if eye:
                eye.speaking()
            speak_cached(WAKE_REPLY)


        # Back to active listening glow
        if eye:
            eye.listening()

        # -------- ACTIVE STATE --------
        active = True
        while active:
            print("\n[STATE] ACTIVE listening for next instruction...")
            if eye:
                eye.listening()

            if next_utterance is not None:
                # User barged in: use what they said instead of listening again
                user_utterance, next_utterance = next_utterance, None
                if not user_utterance or is_stop_phrase(user_utterance):
                    print("[barge-in] Stopped talking; listening.")
                    continue
            else:
                user_utterance = listen_and_transcribe_auto()
            if not user_utterance:
                continue

            print(f"[ACTIVE] Heard: {user_utterance!r}")

            if "your internal ip" in user_utterance.lower() or "your local ip" in user_utterance.lower():
                ip = get_internal_ip()
                reply = f"My internal IP address is {ip}."
                speak(reply)
                continue


            if is_shutdown(user_utterance):
                print("Cade: Okay, shutting down. Thank you.")
                if eye:
                    eye.standby()
                speak_cached(STANDBY_REPLY)
                active = False
                break

            if has_wake_word(user_utterance):
                user_utterance = strip_wake_word(user_utterance)
                print(f"[ACTIVE] Wake word stripped mid-session: {user_utterance!r}")
                if not user_utterance:
                    continue

            if not user_utterance:
                continue

            if eye:
                eye.thinking()

            # Stream reply -> speech in real time (returns text if interrupted)
            next_utterance = stream_reply_and_speak(history, user_utterance, eye)

            # Back to listening glow for next turn
            if eye:
                eye.listening()


if __name__ == "__main__":
    try:
        cade_loop()
    except KeyboardInterrupt:
        print("\n[main] Interrupted, exiting.")
