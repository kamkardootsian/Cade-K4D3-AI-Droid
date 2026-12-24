"""
cade_brain.py
 
Conversation / state machine layer for K4D3 ("Cade").
"""
from __future__ import annotations

import sys
if __name__ == "__main__":
    # Run as a script: let helper modules (interactive_mode) `import cade_brain`
    # and get this same module instead of loading a second copy.
    sys.modules.setdefault("cade_brain", sys.modules[__name__])

import json
from pathlib import Path
import re
import difflib
from typing import List, Dict
from datetime import datetime
import subprocess
import os
import shutil
import random
import socket
import time
import threading
import queue
 
from vision_backend import describe_scene, start_camera
import voice_recognizer
from voice_recognizer import (listen_and_transcribe_auto, set_stt_language, BargeInMonitor,
                              transcribe_scored, transcribe_for_verification,
                              note_false_alarm, relax_false_alarm_floor)
from ai_backend import (
    new_history,
    generate_response,
    generate_response_streaming,
    update_long_term_memory_from_history,
    MEMORY_PATH,
    compress_memory,
)
from tts_backend import (speak, speak_cached, prewarm_cache, cached_pcm, SpeechStream,
                         get_volume, set_volume, VOLUME_MIN, VOLUME_MAX)
from eye_engine import DroidEye   # ?? add this
import addressee
import online_tools
import people
import ai_backend
 
 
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
 
WAKE_WORDS = [
    "hey k4",
    "hey k 4",
    "hey k4d3",
    "hey k4 d3",
    "hey kade",
    "hey cade",
    "hey k4",
    "hello k4",
    "hello k 4",
    "hello k4d3",
    "hello k4 d3",
    "hello kade",
    "hello cade",
    "hello k4"
]
 
SHUTDOWN_PHRASES = [
    "shutdown",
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
    # phrase = random.choice(THINKING_PHRASES)
    # if eye:
    #     eye.thinking(cycles=3)
    # speak(phrase)
 
 
def play_sound(path: str):
    """
    Play a WAV file using aplay (most reliable on Raspberry Pi).
    aplay does NOT support MP3, so file must be .wav.
    """
    if not os.path.exists(path):
        print(f"[play_sound] File not found: {path}")
        return
 
    if not shutil.which("aplay"):
        print("[play_sound] 'aplay' not found. Install with: sudo apt install alsa-utils")
        return
 
    try:
        proc = subprocess.Popen(
            ["aplay", "-q", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"[play_sound] Playing {path} with aplay")
        return proc
    except Exception as e:
        print(f"[play_sound] Failed to play {path}: {e}")
 
 
# --------- TEXT NORMALIZATION HELPERS ---------
 
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
 
 
_IP_RE = re.compile(r"\b(ip|i p)( address)?\b")


def is_ip_question(text: str) -> bool:
    """'what's your IP', 'your internal I.P.', 'IP address', 'local IP'..."""
    norm = normalize(text)
    if not _IP_RE.search(norm):
        return False
    return bool(re.search(r"\b(your|internal|local|address|what s|whats|what is|check)\b", norm))


def has_wake_word(text: str) -> bool:
    norm = normalize(text)
    if not norm:
        return False
 
    padded = f" {norm} "
    for ww in WAKE_WORDS:
        ww_norm = normalize(ww)
        if ww_norm == "":
            continue
 
        if norm == ww_norm:
            return True
        if norm.startswith(ww_norm + " "):
            return True
        if f" {ww_norm} " in padded:
            return True
 
    return False
 
 
def strip_wake_word(text: str) -> str:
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
            after = padded[idx + len(marker):].strip()
            return after
 
    return norm
 
 
def is_shutdown(text: str) -> bool:
    norm = normalize(text)
    if not norm:
        return False
 
    # "standby mode" is often misheard as "understand by mode": accept
    # "stand by mode" / "standby mode" even glued to the end of another word.
    if re.search(r"stand ?by mode", norm):
        return True

    padded = f" {norm} "
    for phrase in SHUTDOWN_PHRASES:
        phrase_norm = normalize(phrase)
        # whole words only: "understand by" must not match "stand by"
        if phrase_norm and f" {phrase_norm} " in padded:
            return True
 
    return False
 
 
def get_streamed_reply(history, user_text: str) -> str:
    """
    Convenience wrapper around generate_response_streaming.
    """
    full_reply = ""
    for chunk in generate_response_streaming(history, user_text):
        full_reply += chunk
    return full_reply
 
# --------- REAL-TIME STREAMING: LLM tokens -> sentences -> TTS ---------

# Fixed phrases are cached to disk so they play with ~zero latency.
WAKE_REPLY = "I'm here. What can I do for you?"
STANDBY_REPLY = "Okay, going into standby mode."
JA_MODE_REPLY = "Okay, I will listen in Japanese now."
SEARCH_REPLY = "Let me check online."
FREEZE_REPLY = "Freezing all functions."
UNFREEZE_REPLY = "Functions restored."
EN_MODE_REPLY = "英語モードにします。"

# English punctuation needs following whitespace; Japanese 。！？ don't.
_SENTENCE_END = re.compile(r'([.!?]+["\')\]]?(?=\s)|[。！？!?]+[」』）)]?)')
_SOFT_BREAK = re.compile(r'([,;:\u2014](?=\s)|[、，：])')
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
            if has_japanese(self.buf):
                min_len = max(6, min_len // 3)   # Japanese packs more per character
            cut = None
            for m in _SENTENCE_END.finditer(self.buf):
                if m.end(1) >= min_len or not self.emitted_any:
                    cut = m.end(1)
                    break
            if cut is None and not self.emitted_any:
                for m in _SOFT_BREAK.finditer(self.buf):
                    if m.end(1) >= min_len:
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
FILLER_DELAY_S = 0.9   # only fill when the real reply is actually slow
FILLER_PHRASES = {
    "en": ["Hmm.", "Let me see.", "Ah.", "Right.", "Processing.", "One sec."],
    "ja": ["うーん。", "えーと。", "なるほど。", "ちょっと待ってね。"],
}
ALL_FILLERS = [p for lst in FILLER_PHRASES.values() for p in lst]


def current_language() -> str:
    return getattr(voice_recognizer, "CURRENT_STT_LANGUAGE", "en") or "en"


_JA_CHARS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uff66-\uff9f]")


def has_japanese(text: str) -> bool:
    """True if the text contains hiragana, katakana or kanji."""
    return bool(_JA_CHARS.search(text or ""))


# Ways to switch Whisper back to English. While in Japanese mode Whisper
# often writes English speech in katakana/Japanese, so cover those too.
EN_SWITCH_PHRASES = [
    "english mode", "switch to english", "speak english", "english please",
    "in english", "back to english", "listen in english",
    "英語でください", "英語にして", "英語モード", "英語に切り替え", "英語に戻",
    "英語で話して", "英語でお願い", "英語で聞いて",
    "えいごにして", "えいごでおねがい", "えいごモード",
    "イングリッシュ",
]


def wants_english(utt: str) -> bool:
    u = (utt or "").lower()
    return any(p in u for p in EN_SWITCH_PHRASES)

# Interruptions that mean "stop talking" rather than a new request
STOP_PHRASES = {
    "stop", "stop it", "stop talking", "never mind", "nevermind", "quiet",
    "be quiet", "shut up", "enough", "that s enough", "ok stop", "okay stop",
    "wait", "hold on", "cade stop", "k4 stop", "kate stop",
}


STOP_PHRASES_JA = ["ストップ", "止まって", "とまって", "やめて", "待って", "まって", "もういい", "静かに"]


def is_stop_phrase(text: str) -> bool:
    if normalize(text) in STOP_PHRASES:
        return True
    raw = (text or "").strip().strip("。、！？!?. ")
    return len(raw) <= 12 and any(p in raw for p in STOP_PHRASES_JA)


# --- Checking that an interruption was really the user ---
# A loud sound only *pauses* Cade. Whisper then has to hear real words with
# decent confidence; otherwise it was echo/noise and Cade resumes.
BARGE_MIN_LOGPROB = -0.8        # real interruptions scored -0.2..-0.5, echo -0.9..-1.2
BARGE_MAX_FALSE_ALARMS = 4      # then stop listening for interruptions this reply
BARGE_OVERLAP_START_S = 2.5     # speech starting this close to the end of a reply
                                # counts as the next thing said
WHISPER_HALLUCINATIONS = [      # things Whisper invents from noise
    "thanks for watching", "thank you for watching", "subscribe",
    "see you in the next video", "please like",
]


def _word_in(w: str, ref: set) -> bool:
    """Exact word, or a near-miss Whisper makes of echo ("years"/"ears", "reprocess"/"process")."""
    if w in ref:
        return True
    for r in ref:
        short, long_ = (w, r) if len(w) <= len(r) else (r, w)
        if len(short) >= 4 and short in long_:
            return True
        if len(short) == 3 and long_.startswith(short):
            return True
        if len(short) >= 4 and difflib.SequenceMatcher(None, w, r).ratio() >= 0.8:
            return True
    return False


def _letters_match(said: str, cade_text: str) -> float:
    """Best similarity of the said letters to any same-length stretch of Cade's
    letters ("yearsareall" ~ "earsarealwa" from "my ears are always")."""
    a = re.sub(r"[^a-z0-9]", "", said.lower())
    b = re.sub(r"[^a-z0-9]", "", cade_text.lower())
    if len(a) < 6 or len(b) < len(a):
        return 0.0
    best = 0.0
    for i in range(0, len(b) - len(a) + 1):
        best = max(best, difflib.SequenceMatcher(None, a, b[i:i + len(a)]).ratio())
        if best >= 0.95:
            break
    return best


def _looks_like_echo(said: str, cade_text: str) -> bool:
    """True if the 'interruption' is just Cade's own words coming back."""
    fillers = " ".join(ALL_FILLERS)
    if has_japanese(said):
        core = said.strip().strip("。、！？!?. ")
        return not core or core in cade_text or core in fillers
    words = normalize(said).split()
    if not words:
        return True
    if len(words) > 6:
        # A longer stretch of his own sentence, garbled by the speaker ("as a
        # drone attack in Ukraine, decade 17 ahead of...").
        # Echo repeats his words in order; an answer only shares a few, scattered.
        ref_words = normalize(cade_text).split()
        sm = difflib.SequenceMatcher(None, words, ref_words, autojunk=False)
        in_order = sum(b.size for b in sm.get_matching_blocks())
        return in_order / len(words) >= 0.6
    # Ignore 1-2 letter words ("it", "a") unless that's all there is
    counted = [w for w in words if len(w) > 2] or words
    ref = set(normalize(cade_text + " " + fillers).split())
    overlap = sum(_word_in(w, ref) for w in counted) / len(counted)
    return overlap >= 0.75 or _letters_match(said, cade_text) >= 0.8


def verify_interruption(audio, cade_text: str):
    """Return (is_real, transcript) for audio captured during a barge-in."""
    if audio is None or not getattr(audio, "size", 0):
        return False, ""
    text, logprob, no_speech, local_text = transcribe_for_verification(audio)
    if local_text != text:
        print(f"[barge-in] local Whisper heard {local_text!r} (conf {logprob:.2f})")
    n = normalize(text + " " + local_text)
    if not text.strip():
        reason = "no words"
    elif any(h in n for h in WHISPER_HALLUCINATIONS):
        reason = "Whisper hallucination"
    elif is_stop_phrase(text):
        return True, text
    elif logprob < BARGE_MIN_LOGPROB:
        reason = f"low confidence ({logprob:.2f})"
    elif _looks_like_echo(text, cade_text) or (local_text.strip() and _looks_like_echo(local_text, cade_text)):
        reason = "matches Cade's own words"
    else:
        return True, text
    print(f"[barge-in] Not an interruption: {text!r} ({reason}); carrying on.")
    return False, text


def report_latency(t0: float, st: dict) -> None:
    """One line per turn: where the time went between you stopping and Cade talking."""
    lt = voice_recognizer.LAST_TURN
    first_speech = min((s.first_speech_at for s in st["streams"] if s.first_speech_at),
                       default=None)
    end, stop, stt = lt.get("speech_end"), lt.get("record_stop"), lt.get("stt_done")
    if not (first_speech and end and stop and stt and st["first_token_at"]):
        return
    if t0 - stt > 5:   # stale timestamps (e.g. an action follow-up)
        return
    if end > first_speech:   # timestamps belong to a later interruption
        return
    print(f"[latency] you stopped -> Cade talking: {first_speech - end:.2f}s  "
          f"(end-of-speech wait {stop - end:.2f} | whisper {stt - stop:.2f} | "
          f"to LLM {t0 - stt:.2f} | LLM first token {st['first_token_at'] - t0:.2f} | "
          f"first sentence + TTS {first_speech - st['first_token_at']:.2f})")


_last_warm = 0.0


def warm_connections() -> None:
    """
    Called the moment you start talking. If Cade has been quiet a while, the
    HTTPS connections to OpenAI have gone cold; reopening them costs ~0.1-0.3 s.
    A tiny request now (while you're still talking) hides that cost.
    """
    global _last_warm
    now = time.time()
    if now - _last_warm < 20:
        return
    _last_warm = now

    def _go():
        import ai_backend
        import tts_backend
        import realtime_tts
        for c in (ai_backend.client, tts_backend.client):
            try:
                c.with_options(timeout=3.0, max_retries=0).models.retrieve(ai_backend.CHAT_MODEL)
            except Exception:
                pass
        if tts_backend.TTS_ENGINE == "realtime":
            realtime_tts.ensure_warm()
    threading.Thread(target=_go, daemon=True).start()


CONNECTION_REPLY = "Sorry, I lost my connection for a moment."


class LLMUnavailable(Exception):
    """The model couldn't be reached (timeout, dropped connection, server error)."""


def _guard_stream(gen):
    """Pass tokens through; turn any request failure into LLMUnavailable."""
    try:
        yield from gen
    except GeneratorExit:
        raise
    except Exception as e:
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e


def stream_reply_and_speak(history, user_text: str, eye=None,
                           original_user_text: str | None = None) -> str | None:
    """
    Stream the model's reply and speak it sentence-by-sentence while it is
    still being generated. The user can interrupt (barge in) at any time.

    - Peeks at the first line for the MODE header.
    - MODE:CHAT (or no header): streams the text straight into TTS.
    - MODE:ACT: buffers silently, then runs handle_action().
    - A suspected interruption pauses Cade; if Whisper doesn't confirm real
      words, Cade replays the sentence it was cut off in and carries on.

    Returns:
        None            -> Cade finished speaking normally
        str (maybe "")  -> the user interrupted; this is what they said
    """
    t0 = time.time()
    raw = ""
    mode = None            # None = undecided, "CHAT", "ACT"
    pending = ""           # text received before the mode is decided
    chunker = SentenceChunker()
    queue_lock = threading.Lock()
    pieces: List[str] = []   # every text piece queued for speech, in order
    st = {"speech": None, "monitor": None, "false_alarms": 0, "barge": True,
          "first_token_at": None, "first_speech_at": None, "streams": [],
          "barge_text": None, "watcher": None, "done": threading.Event(), "done_at": None}

    def watch(sp):
        """
        Listen while Cade talks, without stopping him: when the mic hears
        something, transcribe it while he carries on, and only cut him off
        if it's real words that aren't his own echo. (Stopping first and
        checking after made him stutter whenever his echo was loud.)
        """
        while st["barge"] and not sp.stopped and not st["done"].is_set():
            mon = BargeInMonitor(sp.playback_level, on_trigger=None).start()
            st["monitor"] = mon
            audio = mon.wait_for_utterance()
            if audio is None or not getattr(audio, "size", 0):
                return
            started = mon.triggered_at or time.time()
            real, said = verify_interruption(audio, " ".join(pieces))
            if real:
                if st["done"].is_set() and started < (st["done_at"] or 0) - BARGE_OVERLAP_START_S:
                    print(f"[barge-in] {said!r} was said over my reply; not treating it as "
                          "the next thing said to me.")
                    return
                if mon.speech_end:
                    voice_recognizer.LAST_TURN.update(
                        speech_end=mon.speech_end, record_stop=mon.record_stop,
                        stt_done=time.time())
                st["barge_text"] = said
                sp.stop()
                return
            st["false_alarms"] += 1
            note_false_alarm(mon.trigger_level)
            if st["false_alarms"] >= BARGE_MAX_FALSE_ALARMS:
                st["barge"] = False
                print("[barge-in] Several false alarms; not listening for interruptions "
                      "for the rest of this reply.")
                return

    def new_speech():
        """The SpeechStream for this reply (and its listener, from the first audio)."""
        def on_first_audio(s=None):
            if eye:
                eye.speaking()
            if st["barge"] and st["watcher"] is None:
                st["watcher"] = threading.Thread(target=watch, args=(sp,), daemon=True)
                st["watcher"].start()
        sp = SpeechStream(on_first_audio=on_first_audio)
        st["speech"] = sp
        st["streams"].append(sp)
        return sp

    new_speech()

    def say(piece: str):
        with queue_lock:
            pieces.append(piece)
            st["speech"].say(piece)
        print(f"[speak] {piece}")

    def filler_timer():
        time.sleep(FILLER_DELAY_S)
        with queue_lock:
            sp = st["speech"]
            if sp.text_queued.is_set() or sp.stopped:
                return
            lang = "ja" if has_japanese(original_user_text or user_text) else "en"
            choices = [p for p in FILLER_PHRASES.get(lang, []) if cached_pcm(p)]
            if not choices:
                return
            phrase = random.choice(choices)
            print(f"[filler] {phrase}")
            sp.play_clip(cached_pcm(phrase), label="")

    if FILLER_ENABLED:
        threading.Thread(target=filler_timer, daemon=True).start()

    def heard_so_far() -> str:
        return " ".join(pieces[: len(st["speech"].spoken)]).strip()

    def check_stopped():
        """Speech was cut off by a confirmed interruption: what they said."""
        return st["barge_text"] if st["barge_text"] is not None else ""

    def interrupted(said: str) -> str:
        gen.close()  # stop pulling tokens (history append is skipped)
        heard = heard_so_far()
        content = (heard + " [interrupted by user]").strip()
        if history and history[-1]["role"] == "user":
            history.append({"role": "assistant", "content": content})
        elif history and history[-1]["role"] == "assistant":
            history[-1]["content"] = content   # full reply already stored
        print(f"[barge-in] User said: {said!r}")
        return said

    def finish_speaking():
        """Block until speech is done. Returns what interrupted it, or None."""
        st["speech"].finish()
        if st["speech"].stopped:
            return check_stopped()
        st["done_at"] = time.time()
        st["done"].set()
        mon, w = st["monitor"], st["watcher"]
        if mon:
            mon.stop()          # if they're mid-sentence, this keeps what was heard
        if w:
            w.join(timeout=8)   # ...and a real one becomes the next utterance
        return st["barge_text"]

    gen = generate_response_streaming(history, user_text)
    first_token = True
    try:
        for token in _guard_stream(gen):
            if st["speech"].stopped:
                said = check_stopped()
                if said is not None:
                    return interrupted(said)
            if first_token:
                first_token = False
                st["first_token_at"] = time.time()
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
    except LLMUnavailable as e:
        print(f"[llm] Request failed: {e}")
        st["speech"].stop()             # drop any filler
        if st["monitor"]:
            st["monitor"].stop()
        if history and history[-1].get("role") == "user":
            history.pop()
        if eye:
            eye.speaking()
        speak_cached(CONNECTION_REPLY)
        return None

    print(f"[llm] Reply complete after {time.time() - t0:.2f}s")

    if mode == "ACT":
        said = finish_speaking()   # let any filler finish
        if said is not None:
            return interrupted(said)
        _, action, args, _ = parse_model_reply(raw)
        print(f"[stream] MODE:ACT action={action} args={args}")
        return handle_action(action, args, history, original_user_text or user_text, eye)

    # CHAT (or undecided with very short reply)
    if mode is None and pending.strip() and not pending.strip().upper().startswith("MODE:"):
        chunker.feed(pending)
    for piece in chunker.flush():
        say(piece)
    if not pieces:
        say("I'm not sure what to say.")

    print(f"Cade: {raw}")
    said = finish_speaking()  # block until audio done (or until interrupted)
    report_latency(t0, st)
    if said is not None:
        return interrupted(said)
    if st["false_alarms"] == 0:
        relax_false_alarm_floor()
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
            cancel = getattr(self._eye, "cancel", None)
            if cancel is not None:
                cancel.clear()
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
            # Interrupt a long-running animation (e.g. look_around) right away
            cancel = getattr(self._eye, "cancel", None)
            if cancel is not None:
                cancel.set()
        return call


def _safe_parse_args(arg_str: str) -> dict:
    """
    Try to parse ARGS:<JSON> in a robust way.

    1) First, try strict json.loads.
    2) If that fails, try to:
       - replace single quotes with double quotes
       - add quotes around bare keys like: {text: "foo"} -> {"text": "foo"}
    If all attempts fail, return {}.
    """
    arg_str = arg_str.strip()
    if not arg_str:
        return {}

    # First attempt: strict JSON
    try:
        return json.loads(arg_str)
    except Exception as e:
        print(f"[safe_parse_args] strict json.loads failed: {e}; arg_str={arg_str!r}")

    # Second attempt: replace single quotes with double quotes
    try_str = arg_str.replace("'", '"')
    try:
        return json.loads(try_str)
    except Exception as e:
        print(f"[safe_parse_args] json.loads after single-quote fix failed: {e}; try_str={try_str!r}")

    # Third attempt: add quotes around bare keys: {text: "foo"} -> {"text": "foo"}
    import re
    def quote_keys(s: str) -> str:
        # matches { text: ... ,  or , text: ...
        pattern = r'([{\[,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)'
        return re.sub(pattern, r'\1"\2"\3', s)

    try_str2 = quote_keys(try_str)
    try:
        return json.loads(try_str2)
    except Exception as e:
        print(f"[safe_parse_args] json.loads after key-quoting fix failed: {e}; try_str2={try_str2!r}")

    # Give up; don't crash the droid
    return {}

 
def parse_model_reply(content: str):
    """
    Parse the model reply into:
    - mode: "CHAT" or "ACT"
    - action: str or None
    - args: dict or None
    - chat_text: str or None

    Supports:
    - MODE:CHAT
    - MODE:ACT with ACTION:... and ARGS:... (ARGS may be multi-line JSON).
    """
    if not content:
        return "CHAT", None, None, ""

    # Strip empty lines
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    if not lines:
        return "CHAT", None, None, ""

    first = lines[0].upper()
    if not first.startswith("MODE:"):
        # No explicit mode -> treat whole thing as chat
        return "CHAT", None, None, content

    # MODE:CHAT -------------------------------------------------
    if first.startswith("MODE:CHAT"):
        chat_text = "\n".join(lines[1:]).strip()
        if not chat_text:
            chat_text = ""
        return "CHAT", None, None, chat_text

    # MODE:ACT --------------------------------------------------
    if first.startswith("MODE:ACT"):
        action = None
        args = {}

        i = 1
        n = len(lines)
        while i < n:
            line = lines[i]
            upper = line.upper()

            if upper.startswith("ACTION:"):
                action = line.split(":", 1)[1].strip()

            elif upper.startswith("ARGS:"):
                # Take everything after "ARGS:" on this line +
                # any following lines until another directive or end.
                first_part = line.split(":", 1)[1].strip()
                arg_lines = [first_part] if first_part else []

                j = i + 1
                while j < n:
                    next_line = lines[j]
                    next_upper = next_line.upper()
                    # Stop if another ACTION/ARGS/MODE starts
                    if next_upper.startswith("ACTION:") or next_upper.startswith("ARGS:") or next_upper.startswith("MODE:"):
                        break
                    arg_lines.append(next_line)
                    j += 1

                arg_str = " ".join(arg_lines).strip()
                args = _safe_parse_args(arg_str)
                i = j - 1  # will be incremented at end of loop

            i += 1

        return "ACT", action, args, None

    # Fallback: treat as CHAT
    return "CHAT", None, None, content

 
def _num(x):
    """'+20', '20%', -15, 'max' -> number (or None)."""
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        t = x.strip().lower().rstrip("%")
        if t in ("max", "maximum", "full", "loudest"):
            return float(VOLUME_MAX)
        if t in ("min", "minimum", "quietest", "lowest"):
            return float(VOLUME_MIN)
        try:
            return float(t)
        except ValueError:
            return None
    return None


def apply_volume_action(args: Dict) -> str:
    """ARGS: {} = check, {"level": 0-100} = set, {"change": +/-N} = adjust."""
    old = get_volume()
    level, change = _num(args.get("level")), _num(args.get("change"))
    if level is None and change is None:
        return f"Your volume is {old}% (range {VOLUME_MIN}-{VOLUME_MAX}%)."
    new = set_volume(level if level is not None else old + change)
    if new == old:
        edge = ("already at maximum" if new >= VOLUME_MAX else
                "already at the minimum allowed" if new <= VOLUME_MIN else "unchanged")
        return f"Volume is {edge}: {new}%."
    return f"Volume changed from {old}% to {new}%."


def _person_for_fact(person) -> str | None:
    """REMEMBER's optional "person": a known name, or "me" for whoever is talking."""
    if not person:
        return None
    p = str(person).strip().lower()
    try:
        if p in ("me", "speaker", "the speaker", "current", "user"):
            return people.current_speaker_id("medium")
        rec = people.db().by_name(p)
        return rec["id"] if rec else None
    except Exception:
        return None


def speaker_note(sp: dict | None) -> str | None:
    """Host note for classic mode: who Cade is talking to, and what he knows about them."""
    if not sp or not (sp.get("name") or sp.get("unknown_face") or sp.get("ambiguous")):
        return None             # nobody clearly in view: nothing useful to say
    lines = ["HOST NOTE (from the host software, not the user): face recognition.",
             people.describe(sp)]
    if sp.get("id"):
        facts = ai_backend.person_facts(sp["id"])
        if facts:
            lines.append(f"What you remember about {sp['name']}:\n{facts}")
    elif sp.get("unknown_face"):
        lines.append("If it fits naturally, ask their name; when they tell you, save their "
                     "face with ACTION:INTRODUCE {\"name\": \"...\"}.")
    return "\n".join(lines)


def handle_action(action: str | None,
                  args: Dict | None,
                  history,
                  user_text: str,
                  eye: DroidEye | None,
                  followup=None):
    """
    Handle MODE:ACT frames.

    followup(history, prompt, eye, user_text) speaks the model's answer to
    the tool result; default is the classic MODE:CHAT stream (interactive
    mode passes its own JSON version).
 
    Supported actions:
    - CHECK_CODE: read a file and let the model comment on it
    - SEE: use the vision backend to describe the scene
    - REMEMBER: store a factual memory in memory/long_term.json
    - FORGET: delete a factual memory from memory/long_term.json
    - VOLUME: check or change Cade's speaking volume
    - TIME: the current time, checked against an internet time server
    - WEB_SEARCH: look something up online
    - INTRODUCE: save the face of whoever is talking, under the name they gave
    - FORGET_PERSON: delete someone's face file and what Cade knows about them
    - DESCRIBE_PERSON: what someone Cade knows looks like (fresh look if they're here)
    """
    if not action:
        print("[handle_action] No ACTION provided, ignoring.")
        return None
 
    args = args or {}
    action_upper = action.upper()
    print(f"[handle_action] ACTION={action_upper}, ARGS={args}")
 
    followup_prompt = None
 
    # -------- CHECK_CODE --------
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
 
    # -------- SEE --------
    elif action_upper == "SEE":
        # Eye glances around the room while Cade "looks"
        if eye:
            eye.look_around()
        # The camera + vision call takes a moment; say so instantly (cached).
        speak_cached("One moment, let me look.")
        try:
            # Shutter flash on the eye at the moment the photo is taken,
            # then it keeps looking around while the image is analysed
            desc = describe_scene(on_capture=(eye.snapshot if eye else None))
            tool_result = f"The camera sees: {desc}"
        except Exception as e:
            tool_result = f"[SEE] Error using camera: {e}"
 
        followup_prompt = (
            "You previously requested ACTION:SEE.\n"
            f"Vision result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, briefly."
        )
 
    # -------- VOLUME --------
    elif action_upper == "VOLUME":
        tool_result = apply_volume_action(args)
        followup_prompt = (
            "You previously requested ACTION:VOLUME.\n"
            f"Result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode in one short sentence "
            "(you are already speaking at the new volume)."
        )

    # -------- TIME --------
    elif action_upper == "TIME":
        try:
            tool_result = online_tools.check_time()
        except Exception as e:
            tool_result = f"[TIME] Error checking the time: {e}"
        followup_prompt = (
            "You previously requested ACTION:TIME.\n"
            f"Result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, briefly (say the time the way "
            "people speak it, e.g. 'ten past seven')."
        )

    # -------- WEB_SEARCH --------
    elif action_upper == "WEB_SEARCH":
        query = str(args.get("query") or user_text).strip()
        if eye:
            eye.thinking()
        speak_cached(SEARCH_REPLY)
        try:
            tool_result = online_tools.web_search(query)
        except Exception as e:
            print(f"[search] {e}")
            tool_result = f"[WEB_SEARCH] The search failed ({e})."
        followup_prompt = (
            "You previously requested ACTION:WEB_SEARCH.\n"
            f"Search query: {query}\n"
            f"Search results (from the web, as of {online_tools.describe_now()}):\n"
            f"{tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, briefly, based on these results. "
            "If the search failed or found nothing, say so plainly."
        )

    # -------- REMEMBER --------
    elif action_upper == "REMEMBER":
        fact_text = args.get("text")
        fact_id = args.get("id")
        importance = args.get("importance", 5)
 
        if not fact_text:
            tool_result = "[REMEMBER] No 'text' provided; nothing stored."
            followup_prompt = (
                "You requested ACTION:REMEMBER but no 'text' was provided.\n"
                "Explain to the user that you couldn't store anything."
            )
        else:
            if not fact_id:
                # simple unique-ish id
                fact_id = f"fact_{int(time.time())}_{random.randint(1000, 9999)}"
 
            # Load existing long-term memory
            try:
                MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
                if MEMORY_PATH.exists():
                    with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                        data = json.load(f)
                else:
                    data = {"facts": []}
            except Exception:
                data = {"facts": []}
 
            facts = data.get("facts", [])
            if not isinstance(facts, list):
                facts = []
 
            new_fact = {
                "id": fact_id,
                "person_id": _person_for_fact(args.get("person")),
                "text": fact_text,
                "created": datetime.utcnow().isoformat(),
                "importance": importance,
            }
            if new_fact["person_id"]:
                print(f"[REMEMBER] About {people.db().name(new_fact['person_id'])}.")
            facts.append(new_fact)
            data["facts"] = facts
 
            try:
                with open(MEMORY_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[REMEMBER] Failed to write MEMORY_PATH: {e}")
 
            # Keep memory lean
            compress_memory()
 
            tool_result = f"I have stored this memory: {fact_text}"
            followup_prompt = (
                "You requested ACTION:REMEMBER.\n"
                f"Memory stored: {fact_text}\n\n"
                "Now respond to the user in CHAT mode."
            )
 
    # -------- FORGET --------
    elif action_upper == "FORGET":
        fact_id = args.get("id")
        fact_text = args.get("text")
 
        try:
            if MEMORY_PATH.exists():
                with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"facts": []}
        except Exception:
            data = {"facts": []}
 
        facts = data.get("facts", [])
        if not isinstance(facts, list):
            facts = []
 
        before = len(facts)
 
        if fact_id:
            facts = [f for f in facts if f.get("id") != fact_id]
            reason = f"id={fact_id}"
        elif fact_text:
            needle = fact_text.lower()
            facts = [f for f in facts if needle not in str(f.get("text", "")).lower()]
            reason = f"text containing: {fact_text!r}"
        else:
            tool_result = "[FORGET] No 'id' or 'text' provided; nothing forgotten."
            followup_prompt = (
                "You requested ACTION:FORGET, but did not provide an id or text.\n"
                "Explain to the user that you couldn't forget anything specific."
            )
            # skip writing file; go to common follow-up
            reason = None
 
        if reason is not None:
            after = len(facts)
            data["facts"] = facts
            try:
                with open(MEMORY_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[FORGET] Failed to write MEMORY_PATH: {e}")
 
            removed = before - after
            tool_result = f"Forgot {removed} memory item(s) using {reason}."
 
            followup_prompt = (
                "You requested ACTION:FORGET.\n"
                f"{tool_result}\n\n"
                "Now respond to the user in CHAT mode."
            )
 
    # -------- INTRODUCE --------
    elif action_upper == "INTRODUCE":
        name = str(args.get("name") or "").strip()
        if eye:
            eye.snapshot(then_look=False)   # shutter flash: "taking a look at you"
        try:
            tool_result = people.introduce(name)
        except Exception as e:
            print(f"[people] INTRODUCE failed: {e}")
            tool_result = f"Saving the face failed ({e})."
        followup_prompt = (
            "You previously requested ACTION:INTRODUCE.\n"
            f"Result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, in one short sentence."
        )

    # -------- DESCRIBE_PERSON --------
    elif action_upper == "DESCRIBE_PERSON":
        name = str(args.get("name") or "me").strip()
        me = name.lower() in ("me", "myself", "speaker", "the speaker", "user")
        pid = _person_for_fact(name)
        if not pid:
            tool_result = ("I'm not sure who is talking, so I can't describe them." if me
                           else f"I don't know anyone called {name}.")
        else:
            who = people.db().name(pid)
            desc = None
            # In front of the camera right now: take a fresh look
            if (me or people.current_speaker_id() == pid) and people.enabled() \
                    and addressee.CFG["people"].get("describe_people", True):
                if eye:
                    eye.snapshot(then_look=False)
                speak_cached("One moment, let me look.")
                try:
                    desc = people.describe_now(pid)
                except Exception as e:
                    print(f"[people] DESCRIBE_PERSON failed: {e}")
            desc = desc or people.appearance_text(pid)
            tool_result = (f"Appearance note for {who}: {desc}" if desc else
                           f"I don't have a description of {who} yet; they need to face my "
                           "camera for a moment.")
        followup_prompt = (
            "You previously requested ACTION:DESCRIBE_PERSON.\n"
            f"Result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode: describe them briefly, kindly and "
            "naturally, using only this note."
        )

    # -------- FORGET_PERSON --------
    elif action_upper == "FORGET_PERSON":
        try:
            pid, tool_result = people.forget_person(str(args.get("name") or ""))
            if pid:
                n = ai_backend.forget_person_facts(pid)
                if n:
                    tool_result += f" Also forgot {n} thing(s) I remembered about them."
        except Exception as e:
            print(f"[people] FORGET_PERSON failed: {e}")
            tool_result = f"Deleting failed ({e})."
        followup_prompt = (
            "You previously requested ACTION:FORGET_PERSON.\n"
            f"Result: {tool_result}\n\n"
            f"The user originally said: {user_text}\n\n"
            "Now respond to the user in CHAT mode, in one short sentence."
        )

    # -------- UNKNOWN ACTION --------
    else:
        fallback = (
            f"I tried to perform an action called '{action}', "
            "but I don't know how to handle that yet."
        )
        print(f"[handle_action] Unknown action '{action}', falling back to chat.")
        if eye:
            eye.speaking()
        speak(fallback)
        return None
 
    # -------- COMMON FOLLOW-UP CALL --------
    if followup_prompt is None:
        print("[handle_action] No followup_prompt set; nothing more to do.")
        return None
 
    if eye and action_upper != "SEE":   # after SEE, keep looking until Cade speaks
        eye.thinking()
    # Stream the follow-up straight into speech (returns text if interrupted)
    if followup is not None:
        return followup(history, followup_prompt, eye, user_text)
    return stream_reply_and_speak(history, followup_prompt, eye, original_user_text=user_text)
 
 
def handle_model_reply(history,
                       user_text: str,
                       reply: str,
                       eye: DroidEye | None):
    """
    Interpret the model reply and either:
    - speak it (MODE:CHAT)
    - run an internal action (MODE:ACT)
    """
    mode, action, args, chat_text = parse_model_reply(reply)
    print(f"[handle_model_reply] mode={mode}, action={action}, args={args}")
 
    if mode == "ACT":
        handle_action(action, args, history, user_text, eye)
        return
 
    text_to_speak = chat_text if chat_text is not None else reply
    if not text_to_speak:
        text_to_speak = "I'm not sure what to say."
 
    print(f"Cade: {text_to_speak}")
    if eye:
        eye.speaking()
    speak(text_to_speak)
 
 
# --------- MAIN CONVERSATION LOOP ---------
 
def cade_loop() -> None:
    print('Cade is online. Say "focus mode" or "interactive mode, K4".')
 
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
 
    startup_sound = os.path.join(os.path.dirname(__file__), "windowsxpstartup.wav")
    print(f"[main] Startup sound path: {startup_sound}")
    startup_proc = play_sound(startup_sound)

    # Warm the OpenAI connections whenever you start talking
    voice_recognizer.on_speech_start = warm_connections

    # Open the webcam once, now, and keep it open: opening it mid-conversation
    # disturbed the webcam mic and broke echo cancellation.
    try:
        start_camera()
    except Exception as e:
        print(f"[vision] Camera start failed: {e}")

    # Face tracking for interactive mode (only runs while in that mode)
    tracker = None
    if addressee.CFG["modes"].get("interactive_enabled", True):
        try:
            from face_tracker import FaceTracker
            tracker = FaceTracker()
            people.TRACKER = tracker
            if people.enabled():
                d = people.db()
                names = ", ".join(sorted(d.name(p) for p in d.ids())) or "nobody yet"
                print(f"[people] Face recognition on. Known: {names}.")
        except Exception as e:
            print(f"[face] Face tracking unavailable: {e}")

    # Pre-synthesize fixed phrases in the background so they play instantly.
    threading.Thread(
        target=prewarm_cache,
        args=([WAKE_REPLY, STANDBY_REPLY, JA_MODE_REPLY, EN_MODE_REPLY,
               "One moment, let me look.", FREEZE_REPLY, UNFREEZE_REPLY, SEARCH_REPLY,
               CONNECTION_REPLY]
              + interactive_mode.CACHED_PHRASES + sleep_mode.CACHED_PHRASES + ALL_FILLERS,),
        daemon=True,
    ).start()
 
    # Don't start listening until the startup chime is over, or the mic
    # records it and Whisper wastes ~15s transcribing it.
    if startup_proc is not None:
        startup_proc.wait()

    mode = addressee.CFG["modes"].get("start_mode", "standby")
    if mode not in ("standby", "classic", "interactive"):
        mode = "standby"
    if mode == "interactive" and not addressee.CFG["modes"].get("interactive_enabled", True):
        mode = "standby"
    if sleep_mode.is_asleep():
        print("[sleep] I was asleep when I stopped; going back to sleep.")
        mode = "sleep"
    previous = "standby"     # where "wake up" returns to after a freeze
    wake_text = None
    greet = True
    while True:
        print(f"\n[MODE] {mode}")
        try:
            if mode == "standby":
                mode, wake_text = standby_loop(eye)
            elif mode == "classic":
                previous = "classic"
                mode = run_classic(eye, wake_text or "", greet=greet)
                wake_text, greet = None, True
            elif mode == "interactive":
                previous = "interactive"
                mode = interactive_mode.run(eye, tracker)
            elif mode == "sleep":
                mode = sleep_mode.run(eye)
            elif mode == "frozen":
                mode = frozen_loop(eye, previous)
                greet = mode != "classic"   # "Functions restored." is enough
            else:
                mode = "standby"
            if mode == "standby":
                previous = "standby"
        except Exception as e:
            # Never die in a loop: log it and fall back to standby
            import traceback
            traceback.print_exc()
            print(f"[main] {mode} mode crashed ({e}); going to standby.")
            if mode == "sleep":
                sleep_mode.clear_state()
            mode, wake_text = "standby", None
            time.sleep(1)


# --------- MODES ---------
#
#   standby      only listens for "focus mode" (-> classic), "Interactive mode,
#                K4" (-> interactive) and "Freeze all functions". No ChatGPT,
#                and local Whisper (cloud only to double-check a likely command).
#   classic      the original behaviour: a conversation started with "focus
#                mode", ended with "standby mode" / "goodbye".
#   interactive  listens to the room and decides itself (interactive_mode.py).
#   frozen       deaf to everything except "Hey K4, wake up" (debugging).
#   sleep        "Goodnight, K4": asleep until a wake-up time (with or without
#                waking you) or two "wake up"s (sleep_mode.py).

def is_freeze_command(text: str) -> bool:
    return addressee.is_freeze_command(text)


def _save_memories_bg(history) -> None:
    """Save memories from a conversation without delaying the next reply."""
    def _go(h=history):
        try:
            update_long_term_memory_from_history(h, source="conversation")
        except Exception as e:
            print(f"[memory] Failed to update long-term memory from history: {e}")
    threading.Thread(target=_go, daemon=True).start()


_COMMAND_HINTS = ("focus", "interactive", "freeze", "wake", "mode", "functions")


def sounds_like_command(text: str) -> bool:
    """
    Cheap check on a local-Whisper transcript in standby/frozen: could this be
    a mode command? Only then is the cloud model asked to double-check it.
    Leans towards yes: a miss means a command ignored, a false yes costs one
    transcription.
    """
    words = normalize(text).split()
    if not words:
        return False
    if addressee.name_match(text)[0] is not None:
        return True
    if addressee.CFG["modes"].get("hey_k4_starts_classic") and "hey" in words:
        return True
    for w in words:
        for h in _COMMAND_HINTS:
            if w == h or (len(w) >= 4 and difflib.SequenceMatcher(None, w, h).ratio() >= 0.75):
                return True
    return False


def listen_standby(max_wait=None) -> str:
    """Listen in standby/frozen/asleep: local Whisper unless the config asks for the cloud."""
    if addressee.CFG["modes"].get("standby_stt", "local") == "cloud":
        return listen_and_transcribe_auto(max_wait=max_wait)
    return voice_recognizer.listen_for_command(sounds_like_command, max_wait=max_wait)


def standby_loop(eye):
    """Wait for a mode command. Returns (next_mode, utterance for classic)."""
    interactive_ok = addressee.CFG["modes"].get("interactive_enabled", True)
    hey_k4 = addressee.CFG["modes"].get("hey_k4_starts_classic", False)
    while True:
        print("\n[STATE] IDLE: say \"focus mode\" or \"interactive mode, K4\"...")
        if eye:
            eye.idle()

        utterance = listen_standby()
        if not utterance:
            continue

        print(f"[IDLE] Heard: {utterance!r}")

        if is_freeze_command(utterance):
            return "frozen", None

        if interactive_ok and addressee.is_interactive_command(utterance):
            print("[wake] Interactive mode requested.")
            if eye:
                eye.wake_flash()
            speak_cached(interactive_mode.INTERACTIVE_REPLY)
            return "interactive", None

        if sleep_mode.is_goodnight(utterance, need_name=True):
            if sleep_mode.bedtime(eye, utterance):
                return "sleep", None
            continue

        if addressee.is_focus_command(utterance):
            print("[wake] Focus mode requested.")
            return "classic", addressee.text_after_focus(utterance)

        if hey_k4 and has_wake_word(utterance):
            return "classic", strip_wake_word(utterance)

        print("[wake] Not a mode command (ignoring).")


def frozen_loop(eye, previous: str) -> str:
    """Deaf except for 'Hey K4, wake up'. Returns the mode to go back to."""
    print("[STATE] FROZEN: say 'Hey K4, wake up' to restore functions.")
    speak_cached(FREEZE_REPLY)
    if eye:
        eye.frozen()
    target = addressee.CFG["modes"].get("unfreeze_to", "previous")
    if target == "previous":
        target = previous
    if target not in ("standby", "classic", "interactive"):
        target = "standby"
    while True:
        utterance = listen_standby()
        if utterance and addressee.is_wake_up_command(utterance):
            print(f"[FROZEN] Wake-up heard; back to {target}.")
            if eye:
                eye.wake_flash()
            speak_cached(UNFREEZE_REPLY)
            return target
        if utterance:
            print("[FROZEN] (ignoring)")
            if eye:
                eye.frozen()


def run_classic(eye, utterance: str, greet: bool = True) -> str:
    """
    A back-and-forth conversation ("focus mode"), started by `utterance`:
    whatever was asked along with the command (wake words already removed),
    or "" to greet and listen. Returns the next mode. greet=False skips
    "I'm here..." (e.g. right after "Functions restored.").
    """
    if eye:
        eye.wake_flash()
 
    command = utterance.strip()
    print(f"[wake] Classic mode. Asked along with it: {command!r}")
 
    history = new_history()

    # Face recognition: a quick look at who started this (in the background,
    # so it never delays the reply by more than a moment)
    who = {"sp": None, "thread": None}
    if people.enabled():
        def _identify():
            try:
                who["sp"] = people.identify_now()
            except Exception as e:
                print(f"[people] Couldn't check who is there: {e}")
        who["thread"] = threading.Thread(target=_identify, daemon=True)
        who["thread"].start()

    def add_speaker_note(wait: float) -> None:
        t = who["thread"]
        if t is None:
            return
        t.join(wait)
        if t.is_alive():
            return              # not finished yet: try again next turn
        who["thread"] = None
        note = speaker_note(who["sp"])
        if note:
            print(f"[people] Talking to: {people.tag(who['sp'])}")
            history.append({"role": "system", "content": note})
 
    if eye:
        eye.listening()
 
    # -------- FIRST RESPONSE --------
    next_utterance = None   # set when the user interrupts Cade
    if command:
        if eye:
            eye.thinking()
        add_speaker_note(0.8)
        next_utterance = stream_reply_and_speak(history, command, eye)
    elif greet:
        # No explicit command after wake word (cached -> instant)
        print(f"Cade: {WAKE_REPLY}")
        if eye:
            eye.speaking()
        speak_cached(WAKE_REPLY)
 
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

        if is_freeze_command(user_utterance):
            _save_memories_bg(history)
            return "frozen"

        if (addressee.CFG["modes"].get("interactive_enabled", True)
                and addressee.is_interactive_command(user_utterance)):
            _save_memories_bg(history)
            if eye:
                eye.wake_flash()
            speak_cached(interactive_mode.INTERACTIVE_REPLY)
            return "interactive"
 
        if is_ip_question(user_utterance):
            ip = get_internal_ip()
            reply = f"My internal IP address is {ip}."
            speak(reply)
            continue
        # ---- Language mode switching ----
        utt = user_utterance.lower()

        # Switch to Japanese if user asks in English or Japanese
        if any(x in utt for x in [
            "japanese mode",
            "switch to japanese",
            "japanese please",
            "日本語モード",
            "日本語で聞いて",
            "日本語でお願い"
        ]):
            set_stt_language("ja")
            speak_cached(JA_MODE_REPLY)
            continue

        # Switch back to English if user speaks in Japanese
        if current_language() != "en" and wants_english(utt):
            set_stt_language("en")
            speak_cached(EN_MODE_REPLY)
            continue
 
        if sleep_mode.is_goodnight(user_utterance):
            if sleep_mode.bedtime(eye, user_utterance, speaker=who["sp"]):
                _save_memories_bg(history)
                return "sleep"
            continue

        if is_shutdown(user_utterance):
            print("Cade: Okay, shutting down. Thank you.")

            # Save memories in the background so the standby reply is instant
            def _save_memories(h=history):
                try:
                    update_long_term_memory_from_history(h, source="conversation")
                except Exception as e:
                    print(f"[memory] Failed to update long-term memory from history: {e}")
            threading.Thread(target=_save_memories, daemon=True).start()

            if eye:
                eye.standby()
            speak_cached(STANDBY_REPLY)
            return "standby"

 
        if has_wake_word(user_utterance):
            user_utterance = strip_wake_word(user_utterance)
            print(f"[ACTIVE] Wake word stripped mid-session: {user_utterance!r}")
            if not user_utterance:
                continue
 
        if not user_utterance:
            continue
 
        if eye:
            eye.thinking()
        add_speaker_note(0.8)
 
        # Stream reply -> speech in real time (returns text if interrupted)
        next_utterance = stream_reply_and_speak(history, user_utterance, eye)
 
        if eye:
            eye.listening()


import interactive_mode
import sleep_mode   # last: it uses this module's helpers


if __name__ == "__main__":
    try:
        cade_loop()
    except KeyboardInterrupt:
        print("\n[main] Interrupted, exiting.")
        # Exit immediately: avoids libpulse's assertion spam while audio
        # threads are still shutting down.
        os._exit(0)
