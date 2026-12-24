# interactive_mode.py
#
# "Interactive mode": Cade listens to the whole room and decides for himself
# whether he's being spoken to, instead of waiting for "Hey K4".
#
#   heard something
#     -> addressee.score_utterance(): name? just spoke? someone facing camera?
#     -> low score:  don't call ChatGPT; keep it as "overheard" context (2 min)
#     -> medium/high: one streaming ChatGPT call that returns JSON:
#          {"action": "respond"|"check"|"ignore", "tool": ..., "reply": "..."}
#        The decision arrives first, so a "respond" reply is spoken while it
#        is still streaming in, as in classic mode.
#     -> "check": glance at the speaker and ask "were you talking to me?",
#        only if they're facing him and he hasn't asked in 5 minutes.
#
# While Cade talks he doesn't react to room noise ("listen-through"): sound
# that might be speech is transcribed in the background, and only his name or
# a stop phrase cuts him off.
#
# Entered with "Interactive mode, K4"; "Standby mode" leaves it. All weights
# and thresholds are in addressee.toml.

from __future__ import annotations

import json
import random
import threading
import time
from typing import List

import addressee
import ai_backend
import cade_brain as cb
import sleep_mode
import people
import voice_recognizer
from voice_recognizer import BargeInMonitor, set_stt_language

INTERACTIVE_REPLY = "Interactive mode on."
ALREADY_INTERACTIVE_REPLY = "I'm already in interactive mode."
CHECK_FALLBACK = "Sorry, were you talking to me?"
CACHED_PHRASES = [INTERACTIVE_REPLY, ALREADY_INTERACTIVE_REPLY, CHECK_FALLBACK]

JA_SWITCH = ["japanese mode", "switch to japanese", "japanese please",
             "日本語モード", "日本語で聞いて", "日本語でお願い"]

LISTEN_THROUGH_MAX_S = 6.0   # longest interruption recorded while Cade talks
OVERLAP_START_S = 2.5        # speech starting this close to the end of his reply
                             # counts as the next thing said to him


# ---------------------------------------------------------------------------
# Incremental JSON reader
# ---------------------------------------------------------------------------

class JsonTurnParser:
    """
    Reads {"action": ..., "tool": ..., "reply": "..."} as it streams in.
    feed() returns newly decoded reply text, so speech can start before the
    JSON is finished. Completed values appear in .values.

    If the model doesn't send JSON at all (e.g. a model without JSON support),
    everything is treated as the reply and .not_json is set.
    """

    _ESC = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "t": " ", "r": "", "b": "", "f": ""}

    def __init__(self):
        self.raw = ""
        self.values: dict = {}
        self.reply = ""
        self.not_json = False
        self.done = False
        self._state = "start"
        self._key = ""
        self._vbuf = ""
        self._depth = 0
        self._in_str = False
        self._esc = False
        self._uni = None        # hex digits of a \uXXXX escape in progress
        self._high = None       # pending high surrogate

    def feed(self, chunk: str) -> str:
        self.raw += chunk
        if self.not_json:
            self.reply += chunk
            return chunk
        out: List[str] = []
        i = 0
        while i < len(chunk):
            c = chunk[i]
            st = self._state
            if st == "start":
                if c.isspace():
                    pass
                elif c == "{":
                    self._state = "key_wait"
                else:
                    self.not_json = True
                    rest = chunk[i:]
                    self.reply += rest
                    out.append(rest)
                    break
            elif st == "key_wait":
                if c == '"':
                    self._key, self._state = "", "key"
                elif c == "}":
                    self._state, self.done = "done", True
            elif st == "key":
                if self._esc:
                    self._key += c
                    self._esc = False
                elif c == "\\":
                    self._esc = True
                elif c == '"':
                    self._state = "colon"
                else:
                    self._key += c
            elif st == "colon":
                if c == ":":
                    self._state = "value_start"
            elif st == "value_start":
                if c.isspace():
                    pass
                elif c == '"' and self._key == "reply":
                    self._state, self.reply = "reply_str", ""
                else:
                    self._vbuf, self._in_str, self._esc = c, c == '"', False
                    self._depth = 1 if c in "{[" else 0
                    self._state = "value_raw"
                    if c == '"' or c in "{[":
                        pass
            elif st == "value_raw":
                if self._value_char(c):
                    continue          # scalar ended on this char: reprocess it
            elif st == "reply_str":
                text = self._reply_char(c)
                if text:
                    self.reply += text
                    out.append(text)
            elif st == "after_value":
                if c == ",":
                    self._state = "key_wait"
                elif c == "}":
                    self._state, self.done = "done", True
            i += 1
        return "".join(out)

    def _value_char(self, c: str) -> bool:
        """Add c to a non-reply value. Returns True if c must be re-read."""
        first = self._vbuf[0]
        if first not in '"{[':           # number / true / false / null
            if c in ",}" or c.isspace():
                self._complete()
                return True
            self._vbuf += c
            return False
        self._vbuf += c
        if self._in_str:
            if self._esc:
                self._esc = False
            elif c == "\\":
                self._esc = True
            elif c == '"':
                self._in_str = False
                if first == '"' and self._depth == 0:
                    self._complete()
            return False
        if c == '"':
            self._in_str = True
        elif c in "{[":
            self._depth += 1
        elif c in "}]":
            self._depth -= 1
            if self._depth == 0:
                self._complete()
        return False

    def _complete(self) -> None:
        try:
            self.values[self._key] = json.loads(self._vbuf)
        except Exception:
            self.values[self._key] = self._vbuf
        self._state = "after_value"

    def _reply_char(self, c: str) -> str:
        if self._uni is not None:
            self._uni += c
            if len(self._uni) < 4:
                return ""
            try:
                code = int(self._uni, 16)
            except ValueError:
                code = 0xFFFD
            self._uni = None
            if 0xD800 <= code < 0xDC00:
                self._high = code
                return ""
            if 0xDC00 <= code < 0xE000 and self._high is not None:
                code = 0x10000 + ((self._high - 0xD800) << 10) + (code - 0xDC00)
            self._high = None
            return chr(code)
        if self._esc:
            self._esc = False
            if c == "u":
                self._uni = ""
                return ""
            return self._ESC.get(c, c)
        if c == "\\":
            self._esc = True
            return ""
        if c == '"':
            self.values["reply"] = self.reply
            self._state = "after_value"
            return ""
        return c

    def result(self) -> dict:
        """Final values, preferring a full json.loads of the whole reply."""
        vals = dict(self.values)
        if not self.not_json:
            try:
                full = json.loads(self.raw)
                if isinstance(full, dict):
                    vals.update(full)
            except Exception:
                pass
        if "reply" not in vals:
            vals["reply"] = self.reply
        if self.not_json:
            vals.setdefault("action", "respond")
        return vals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_names(text: str) -> str:
    words = addressee.normalize(text).split()
    cfg = addressee.CFG["names"]
    names = {addressee.normalize(n) for n in cfg["strong"] + cfg["near"]} | {"hey", "hi", "ok", "okay"}
    return " ".join(w for w in words if w not in names)


def is_stop(text: str) -> bool:
    """'stop', 'Cade, stop', 'K4 be quiet'..."""
    return cb.is_stop_phrase(text) or (bool(_strip_names(text)) and
                                       cb.is_stop_phrase(_strip_names(text)))


def wants_to_interrupt(text: str, cade_text: str) -> bool:
    """While Cade talks: should what we just heard cut him off?"""
    if not text or not text.strip():
        return False
    n = cb.normalize(text)
    if any(h in n for h in cb.WHISPER_HALLUCINATIONS):
        return False
    if cb._looks_like_echo(text, cade_text):
        return False
    if is_stop(text):
        return True
    # Mode commands always work, even mid-sentence ("standby mode", "freeze
    # all functions"); the main loop then carries them out
    if addressee.is_explicit_standby(text) or addressee.is_freeze_command(text):
        return True
    if addressee.CFG["barge_in"].get("interactive_requires_name", True):
        return addressee.name_match(text)[0] is not None
    return True


def _save_memories(history) -> None:
    if len(history) <= 1:
        return

    def _go(h=list(history)):
        try:
            ai_backend.update_long_term_memory_from_history(h, source="conversation")
        except Exception as e:
            print(f"[memory] Failed to update long-term memory from history: {e}")
    threading.Thread(target=_go, daemon=True).start()


def build_context(result: dict, utt: addressee.Utterance, buffer,
                  extra_lines: List[str] = None) -> dict:
    lines = ["HOST NOTE about the next message (from the host software, not the user):",
             addressee.describe_signals(result, utt)]
    lines += extra_lines or []
    block = buffer.as_block() if buffer is not None else ""
    if block:
        lines += ["", block]
    return {"role": "system", "content": "\n".join(lines)}


# ---------------------------------------------------------------------------
# One turn: stream JSON -> decide -> speak
# ---------------------------------------------------------------------------

def run_turn(history, user_text: str, context: dict | None, eye=None, gate=None,
             original_user_text: str | None = None, gen_factory=None) -> dict:
    """
    Ask the model about one utterance and act on its JSON answer.

    gate(action) -> True to go ahead and speak, False to stay silent. Called
    once, as soon as the action is known (default: speak only on "respond").

    Returns a dict:
        action       the model's action
        spoke        True if Cade said something
        reply        what he said (or would have said)
        tool         tool call or None
        interrupted  text that cut him off (None if not interrupted)
        overlap      speech that started near the end of his reply, for the
                     main loop to treat as the next utterance (or None)
        first_token  seconds until the first token
    """
    t0 = time.time()
    gate = gate or (lambda a: a == "respond")
    user_msg = {"role": "user", "content": user_text}
    history.append(user_msg)
    ai_backend.trim_history(history)
    messages = history[:-1] + ([context] if context else []) + [history[-1]]

    if gen_factory is None:
        gen = ai_backend.stream_chat(messages, response_format=ai_backend.INTERACTIVE_SCHEMA)
    else:
        gen = gen_factory(messages)

    parser = JsonTurnParser()
    chunker = cb.SentenceChunker()
    pieces: List[str] = []
    st = {"speech": None, "monitors": [], "barge_text": None, "overlap": None,
          "done": threading.Event(), "watchers": [], "first_token_at": None,
          "streams": [], "eye_hold": False}
    speech_lock = threading.Lock()
    out = {"action": None, "spoke": False, "reply": "", "tool": None,
           "interrupted": None, "overlap": None, "first_token": None}
    decided = None      # None until the action is known; then True/False

    def start_listen_through(sp):
        if not voice_recognizer.BARGE_IN_ENABLED:
            return

        def watch():
            while not st["done"].is_set() and not sp.stopped:
                mon = BargeInMonitor(sp.playback_level, on_trigger=None)
                mon.max_record_s = LISTEN_THROUGH_MAX_S
                with speech_lock:
                    if st["done"].is_set():
                        return          # speech finished meanwhile: don't re-arm
                    st["monitors"].append(mon)
                mon.start()
                audio = mon.wait_for_utterance()
                if audio is None or not getattr(audio, "size", 0):
                    return
                try:
                    text = voice_recognizer.transcribe_text(audio)
                except Exception as e:
                    print(f"[listen-through] transcription failed: {e}")
                    continue
                cade_text = " ".join(pieces)
                if st["done"].is_set():
                    # Cade finished while this was being transcribed. If they
                    # started talking near the end of his reply, it's probably
                    # an answer to it: hand it to the main loop as the next
                    # utterance. If it started well before (and has no name),
                    # it was said over him: his own echo, noise, or someone
                    # else, so the usual listen-through rule applies.
                    started = mon.triggered_at or time.time()
                    near_end = started >= st.get("done_at", time.time()) - OVERLAP_START_S
                    if (text.strip() and not cb._looks_like_echo(text, cade_text)
                            and (near_end or wants_to_interrupt(text, cade_text))):
                        st["overlap"] = (text, started, mon.speech_end or time.time(), audio)
                    else:
                        print(f"[listen-through] Heard {text!r} over my reply; not for me.")
                    return
                if wants_to_interrupt(text, cade_text):
                    print(f"[listen-through] {text!r} is for me: stopping.")
                    st["barge_text"] = text
                    if mon.speech_end:
                        voice_recognizer.LAST_TURN.update(
                            speech_end=mon.speech_end, record_stop=mon.record_stop,
                            stt_done=time.time())
                    sp.stop()
                    return
                print(f"[listen-through] Heard {text!r} while talking; not for me, carrying on.")

        w = threading.Thread(target=watch, daemon=True)
        st["watchers"].append(w)
        w.start()

    def speech():
        """The one SpeechStream for this turn (created on first use, thread-safe)."""
        with speech_lock:
            if st["speech"] is None:
                def on_first_audio():
                    if eye and not st["eye_hold"]:
                        eye.speaking()
                    start_listen_through(sp)
                sp = cb.SpeechStream(on_first_audio=on_first_audio)
                st["speech"] = sp
                st["streams"].append(sp)
            return st["speech"]

    def say(piece: str):
        pieces.append(piece)
        speech().say(piece)
        out["spoke"] = True
        print(f"[speak] {piece}")

    def filler_timer():
        wait = cb.FILLER_DELAY_S - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)
        sp = speech()
        if sp.text_queued.is_set() or sp.stopped or parser.values.get("tool"):
            return
        lang = "ja" if cb.has_japanese(original_user_text or user_text) else "en"
        choices = [p for p in cb.FILLER_PHRASES.get(lang, []) if cb.cached_pcm(p)]
        if choices:
            phrase = random.choice(choices)
            print(f"[filler] {phrase}")
            sp.play_clip(cb.cached_pcm(phrase), label="")

    def finish():
        """Wait for speech to end. Returns the interrupting text or None."""
        sp = st["speech"]
        if sp is None:
            return None
        sp.finish()
        st["done_at"] = time.time()
        with speech_lock:
            st["done"].set()
            monitors = list(st["monitors"])
        for mon in monitors:        # stop listening for interruptions
            mon.stop()
        for w in list(st["watchers"]):
            w.join(timeout=LISTEN_THROUGH_MAX_S + 5)
        return st["barge_text"]

    def stopped_by_user() -> bool:
        return st["speech"] is not None and st["speech"].stopped

    interrupted = None
    try:
        for token in gen:
            if st["first_token_at"] is None:
                st["first_token_at"] = time.time()
                out["first_token"] = st["first_token_at"] - t0
                print(f"[llm] First token after {out['first_token']:.2f}s")
            text = parser.feed(token)
            if decided is None:
                action = parser.values.get("action")
                if parser.not_json:
                    action = "respond"
                if action is None and parser._state == "reply_str":
                    action = "respond"      # no action key: treat as respond
                if action is not None:
                    out["action"] = action
                    decided = bool(gate(action))
                    print(f"[interactive] Model says {action!r}"
                          f"{'' if decided else ' (staying quiet)'}")
                    if not decided:
                        break               # no need for the rest
                    st["eye_hold"] = action == "check"
                    if eye and action == "respond":
                        eye.thinking()
                    speech()        # create it here, before the filler thread could
                    if cb.FILLER_ENABLED and action == "respond":
                        threading.Thread(target=filler_timer, daemon=True).start()
            if decided and text:
                for piece in chunker.feed(text):
                    say(piece)
            if stopped_by_user():
                interrupted = st["barge_text"] or ""
                break
    except Exception:
        # Model unreachable mid-turn: stop any filler/speech and the barge-in
        # listeners before giving up, so nothing keeps running after the turn
        if st["speech"] is not None:
            st["speech"].stop()
            finish()
        raise
    finally:
        try:
            gen.close()
        except Exception:
            pass

    vals = parser.result()
    out["reply"] = vals.get("reply") or ""
    out["tool"] = vals.get("tool") if isinstance(vals.get("tool"), dict) else None
    if out["action"] is None:
        out["action"] = vals.get("action") or ("respond" if out["reply"] else "ignore")
        decided = bool(gate(out["action"]))
    print(f"[llm] Reply complete after {time.time() - t0:.2f}s: {parser.raw!r}")

    if not decided:
        # Not for Cade: forget this exchange (the caller files it as overheard)
        if history and history[-1] is user_msg:
            history.pop()
        return out

    if interrupted is None:
        for piece in chunker.flush():
            say(piece)
        if out["action"] == "check" and not pieces:
            say(CHECK_FALLBACK)
            out["reply"] = CHECK_FALLBACK
        interrupted = finish()
    else:
        finish()

    if st["speech"] is not None:
        cb.report_latency(t0, st | {"first_token_at": st["first_token_at"]})

    if interrupted is not None:
        heard = " ".join(pieces[:len(st["speech"].spoken)]) if st["speech"] else ""
        content = json.dumps({"action": out["action"], "tool": None,
                              "reply": (heard + " [interrupted by user]").strip()})
        history.append({"role": "assistant", "content": content})
        out["interrupted"] = interrupted
        print(f"[barge-in] User said: {interrupted!r}")
        return out

    history.append({"role": "assistant", "content": parser.raw.strip() or json.dumps(vals)})
    out["overlap"] = st["overlap"]

    tool = out["tool"]
    if tool and out["action"] == "respond":
        name = str(tool.get("name") or "").upper()
        try:
            args = json.loads(tool.get("args_json") or "{}")
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = cb._safe_parse_args(str(tool.get("args_json") or ""))
        print(f"[interactive] Tool {name} {args}")

        def followup(h, prompt, e, utext):
            r = run_turn(h, prompt, None, e, gate=lambda a: True,
                         original_user_text=utext, gen_factory=gen_factory)
            out["followup"] = r
            if r.get("overlap"):
                out["overlap"] = r["overlap"]
            return r["interrupted"]

        said = cb.handle_action(name, args, history, original_user_text or user_text, eye,
                                followup=followup)
        if said is not None:
            out["interrupted"] = said
        f = out.get("followup")
        if f and f.get("spoke"):
            out["spoke"] = True
            out["reply"] = (out["reply"] + " " + f["reply"]).strip()
    return out


# ---------------------------------------------------------------------------
# The interactive session
# ---------------------------------------------------------------------------

class Session:
    """State that lives for one interactive-mode stint."""

    def __init__(self, eye=None, tracker=None, cfg: dict = None, listen=None,
                 gen_factory=None, speak_cached=None, speak=None):
        self.cfg = cfg or addressee.CFG
        self.eye = eye
        self.tracker = tracker
        self.listen = listen or self._listen
        self.gen_factory = gen_factory
        self.speak_cached = speak_cached or cb.speak_cached
        self.speak = speak or cb.speak
        self.history = ai_backend.new_interactive_history()
        self.buffer = addressee.OverheardBuffer(self.cfg)
        self.limiter = addressee.CheckLimiter(self.cfg)
        self.last_reply_end = None
        self.last_exchange = time.time()
        self.pending = None
        self.speakers = people.SpeakerState()

    # -- input --
    @staticmethod
    def _listen():
        text = cb.listen_and_transcribe_auto()
        lt = voice_recognizer.LAST_TURN
        now = time.time()
        t_end = lt.get("speech_end") or now
        t_start = lt.get("speech_start") or t_end
        if t_start > t_end:
            t_start = t_end
        return text, t_start, t_end, voice_recognizer.LAST_AUDIO

    # -- who is speaking (face recognition) --
    def _recognition_on(self) -> bool:
        pc = self.cfg.get("people") or {}
        return bool(pc.get("enabled", True) and self.tracker is not None and
                    getattr(self.tracker, "recognizer", None) is not None)

    def _identify(self, t_start: float, t_end: float):
        """
        -> (speaker, fingerprints of the speaker's face, identify_window result)
        speaker is None when face recognition is off.
        """
        if not self._recognition_on():
            return None, [], None
        try:
            pc = self.cfg["people"]
            obs = self.tracker.observations(t_start, t_end)
            seen = people.identify_window(obs, people.db(), self.cfg)
            # voice=None until voice recognition (step 2) exists
            sp = people.resolve_speaker(seen, None, self.cfg, self.speakers)
        except Exception as e:
            print(f"[people] Recognition failed: {e}")
            return None, [], None
        embs = []
        if sp.get("id"):
            embs = next((p["embs"] for p in seen["people"] if p["id"] == sp["id"]), [])
            # Quietly learn new angles of someone clearly recognised on their own
            if (seen["facing_faces"] == 1 and sp.get("source", "").startswith("face")
                    and (sp.get("score") or 0) >= float(pc.get("learn_threshold", 0.6))):
                try:
                    people.db().learn(sp["id"], embs)
                    people.describe_in_background(sp["id"])   # only if missing or old
                except Exception as e:
                    print(f"[people] Couldn't learn: {e}")
        elif sp.get("unknown_face") and seen.get("unknown"):
            embs = seen["unknown"]["embs"]
        return sp, embs, seen

    def _should_ask_name(self, sp, embs, seen) -> bool:
        pc = self.cfg.get("people") or {}
        unk = (seen or {}).get("unknown")
        return bool(sp and sp.get("unknown_face") and unk and pc.get("ask_name", True)
                    and seen["facing_faces"] == 1
                    and unk["frames"] >= int(pc.get("ask_min_frames", 2))
                    and unk["w"] >= float(pc.get("ask_min_face_frac", 0.12))
                    and not self.speakers.recently_asked(embs, self.cfg))

    def _speaker_lines(self, sp, ask_name: bool) -> List[str]:
        if sp is None:
            return []
        lines = [people.describe(sp)]
        if sp.get("id") and sp.get("confidence") in ("high", "medium"):
            try:
                facts = ai_backend.person_facts(sp["id"])
            except Exception:
                facts = ""
            if facts:
                lines.append(f"- What you remember about {sp['name']}:\n{facts}")
        if ask_name:
            lines.append("- They are facing you and you haven't met them. If you respond and "
                         "it fits naturally, ask their name (once). When they tell you, use "
                         'the INTRODUCE tool with {"name": "..."} to remember their face.')
        return lines

    def _log(self, utt, result, decision, **extra):
        addressee.log_utterance("interactive", utt, result, decision, self.cfg, **extra)

    def _said(self):
        self.last_reply_end = time.time()
        self.last_exchange = self.last_reply_end

    def _idle_eye(self):
        if self.eye:
            self.eye.interactive_idle()

    def _gate(self, face):
        def gate(action):
            if action == "respond":
                return True
            if action != "check":
                return False
            facing = bool(face and face.get("frames") and
                          face.get("facing_frac", 0) >= float(self.cfg["face"]["facing_min_frac"]))
            if not facing:
                print("[interactive] Model unsure, but nobody is facing me: staying quiet.")
                return False
            if not self.limiter.allowed():
                print("[interactive] Model unsure; asked recently, so staying quiet.")
                return False
            self.limiter.mark()
            center = face.get("center")
            if self.eye and center:
                nx, ny = center
                if not self.cfg["face"].get("eye_mirror", False):
                    nx = -nx     # person on the image's right is on Cade's right
                self.eye.glance_at(nx, ny)
            return True
        return gate

    # -- main loop --
    def run(self) -> str:
        """Run until a mode change. Returns 'standby' or 'frozen'."""
        if self.tracker:
            self.tracker.resume()
        try:
            while True:
                nxt = self.step()
                if nxt:
                    return nxt
        finally:
            if self.tracker:
                self.tracker.pause()

    def step(self):
        """Handle one utterance. Returns a mode name to leave, else None."""
        cfg = self.cfg
        if self.pending is not None:
            text, t_start, t_end, audio = self.pending
            self.pending = None
        else:
            print("\n[STATE] INTERACTIVE listening to the room...")
            self._idle_eye()
            text, t_start, t_end, audio = self.listen()
        if not text or not text.strip():
            return None
        print(f"[INTERACTIVE] Heard: {text!r}")

        # Long quiet: start a fresh conversation (memories saved)
        if (len(self.history) > 1 and
                time.time() - self.last_exchange > float(cfg["timing"]["conversation_reset_s"])):
            print("[interactive] Quiet for a while; starting a fresh conversation.")
            _save_memories(self.history)
            self.history = ai_backend.new_interactive_history()

        face = self.tracker.summary(t_start, t_end) if self.tracker else None
        utt = addressee.Utterance(text, t_start, t_end, audio=audio,
                                  last_reply_end=self.last_reply_end, face=face)

        # ---- mode commands: always obeyed ----
        if addressee.is_freeze_command(text):
            self._log(utt, None, "command:freeze")
            _save_memories(self.history)
            return "frozen"
        if addressee.is_explicit_standby(text):
            self._log(utt, None, "command:standby")
            _save_memories(self.history)
            if self.eye:
                self.eye.standby()
            self.speak_cached(cb.STANDBY_REPLY)
            return "standby"
        if addressee.is_focus_command(text):
            self._log(utt, None, "command:focus")
            _save_memories(self.history)
            return "classic"
        if addressee.is_interactive_command(text):
            self._log(utt, None, "command:interactive")
            self.speak_cached(ALREADY_INTERACTIVE_REPLY)
            self._said()
            return None

        # ---- who said it? (face recognition) ----
        speaker, sp_embs, seen = self._identify(t_start, t_end)
        if speaker is not None:
            utt.extra["speaker"] = speaker
        label = people.tag(speaker)
        tagged = f"{label} {text}" if label else text

        result = addressee.score_utterance(utt, cfg)
        tier = result["tier"]

        if tier == "low":
            self.buffer.add(tagged, t_end)
            self._log(utt, result, "buffer")
            return None

        # ---- quick local answers (only when it's probably for Cade) ----
        if cb.is_ip_question(text):
            reply = f"My internal IP address is {cb.get_internal_ip()}."
            self._log(utt, result, "local:ip", reply=reply)
            self.speak(reply)
            self._said()
            return None
        low = text.lower()
        if any(x in low for x in JA_SWITCH):
            self._log(utt, result, "local:japanese")
            set_stt_language("ja")
            self.speak_cached(cb.JA_MODE_REPLY)
            self._said()
            return None
        if cb.current_language() != "en" and cb.wants_english(low):
            self._log(utt, result, "local:english")
            set_stt_language("en")
            self.speak_cached(cb.EN_MODE_REPLY)
            self._said()
            return None
        if tier == "high" and sleep_mode.is_goodnight(text):
            self._log(utt, result, "command:goodnight")
            if sleep_mode.bedtime(self.eye, text, speaker=speaker):
                _save_memories(self.history)
                return "sleep"
            self._said()
            return None
        if tier == "high" and cb.is_shutdown(text):
            self._log(utt, result, "command:goodbye")
            _save_memories(self.history)
            if self.eye:
                self.eye.standby()
            self.speak_cached(cb.STANDBY_REPLY)
            return "standby"
        if is_stop(text):
            self._log(utt, result, "local:stop")
            return None

        # ---- ask the model ----
        ask_name = self._should_ask_name(speaker, sp_embs, seen)
        if speaker is not None:
            people.set_current(speaker, sp_embs)
        context = build_context(result, utt, self.buffer,
                                self._speaker_lines(speaker, ask_name))
        try:
            out = run_turn(self.history, tagged, context, self.eye, gate=self._gate(face),
                           original_user_text=text, gen_factory=self.gen_factory)
        except Exception as e:
            print(f"[interactive] Model call failed: {type(e).__name__}: {e}")
            self._log(utt, result, "error", error=f"{type(e).__name__}: {e}")
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()
            if tier == "high":          # clearly talking to him: say so
                if self.eye:
                    self.eye.speaking()
                self.speak_cached(cb.CONNECTION_REPLY)
                self._said()
            return None

        action = out["action"]
        if out["spoke"] or out["tool"]:
            decision = "check" if action == "check" else "respond"
            self._said()
            if ask_name:
                self.speakers.mark_asked(sp_embs)     # don't ask this face again soon
        else:
            decision = "ignore" if action == "ignore" else f"{action}:quiet"
            self.buffer.add(tagged, t_end)
        self._log(utt, result, decision, llm_action=action, reply=out["reply"] or None,
                  tool=(out["tool"] or {}).get("name"),
                  first_token=round(out["first_token"], 2) if out["first_token"] else None,
                  interrupted=out["interrupted"])

        if out["interrupted"] is not None:
            said = out["interrupted"]
            if said.strip() and not is_stop(said):
                lt = voice_recognizer.LAST_TURN
                end = lt.get("speech_end") or time.time()
                self.pending = (said, end - 1.0, end, None)
            else:
                print("[barge-in] Stopped talking; listening.")
        elif out.get("overlap"):
            self.pending = out["overlap"]
        return None


def run(eye=None, tracker=None) -> str:
    """Interactive mode until 'standby mode', 'focus mode' or 'freeze all functions'."""
    return Session(eye=eye, tracker=tracker).run()
