"""
cade_brain.py
 
Conversation / state machine layer for K4D3 ("Cade").
"""
from __future__ import annotations
 
import json
from pathlib import Path
import re
from typing import List, Dict
from datetime import datetime
import subprocess
import os
import shutil
import random
import socket
import time
 
from vision_backend import describe_scene
from voice_recognizer import listen_and_transcribe_auto, set_stt_language
from ai_backend import (
    new_history,
    generate_response,
    generate_response_streaming,
    update_long_term_memory_from_history,
    MEMORY_PATH,
    compress_memory,
)
from tts_backend import speak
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
    # phrase = random.choice(THINKING_PHRASES)
    # if eye:
    #     eye.thinking(cycles=3)
    # speak(phrase)
 
 
def play_sound(path: str) -> None:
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
        subprocess.Popen(
            ["aplay", "-q", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"[play_sound] Playing {path} with aplay")
    except Exception as e:
        print(f"[play_sound] Failed to play {path}: {e}")
 
 
# --------- TEXT NORMALIZATION HELPERS ---------
 
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
 
 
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
 
    for phrase in SHUTDOWN_PHRASES:
        phrase_norm = normalize(phrase)
        if phrase_norm and phrase_norm in norm:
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

 
def handle_action(action: str | None,
                  args: Dict | None,
                  history,
                  user_text: str,
                  eye: DroidEye | None):
    """
    Handle MODE:ACT frames.
 
    Supported actions:
    - CHECK_CODE: read a file and let the model comment on it
    - SEE: use the vision backend to describe the scene
    - REMEMBER: store a factual memory in memory/long_term.json
    - FORGET: delete a factual memory from memory/long_term.json
    """
    if not action:
        print("[handle_action] No ACTION provided, ignoring.")
        return
 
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
                "text": fact_text,
                "created": datetime.utcnow().isoformat(),
                "importance": importance,
            }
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
        return
 
    # -------- COMMON FOLLOW-UP CALL --------
    if followup_prompt is None:
        print("[handle_action] No followup_prompt set; nothing more to do.")
        return
 
    if eye:
        eye.thinking()
    followup_reply = get_streamed_reply(history, followup_prompt)
    print(f"Cade (follow-up): {followup_reply}")
    handle_model_reply(history, user_text, followup_reply, eye)
    return
 
 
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
    print("Cade is online. Say its name to wake it up.")
 
    eye = None
    if DroidEye is not None:
        try:
            eye = DroidEye()
            print("[eye] DroidEye initialized.")
            eye.idle()
        except Exception as e:
            print(f"[eye] Failed to init DroidEye: {e}")
            eye = None
    else:
        print("[eye] DroidEye class not available; running headless.")
 
    startup_sound = os.path.join(os.path.dirname(__file__), "windowsxpstartup.wav")
    print(f"[main] Startup sound path: {startup_sound}")
    play_sound(startup_sound)
 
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
 
        if eye:
            eye.wake_flash()
 
        command = strip_wake_word(utterance)
        print(f"[wake] Wake word detected. Initial command after strip: {command!r}")
 
        history = new_history()
 
        if eye:
            eye.listening()
 
        # -------- FIRST RESPONSE --------
        if command:
            if eye:
                eye.thinking()
            reply = get_streamed_reply(history, command)
            handle_model_reply(history, command, reply, eye)
        else:
            reply = "I'm here. What can I do for you?"
            print(f"Cade: {reply}")
            if eye:
                eye.speaking()
            speak(reply)
 
        if eye:
            eye.listening()
 
        # -------- ACTIVE STATE --------
        active = True
        while active:
            print("\n[STATE] ACTIVE listening for next instruction...")
            if eye:
                eye.listening()
 
            user_utterance = listen_and_transcribe_auto()
            if not user_utterance:
                continue
 
            print(f"[ACTIVE] Heard: {user_utterance!r}")
 
            if "your internal ip" in user_utterance.lower() or "your local ip" in user_utterance.lower():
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
                speak("Okay, I will listen in Japanese now.")
                continue

            # Switch back to English if user speaks in Japanese
            if any(x in utt for x in [
                "英語でください",
                "英語にして",
                "英語モードにして",
                "えいごにして",
                "えいごでおねがい",
            ]):
                set_stt_language("en")
                speak("英語モードにします。")
                continue
 
            if is_shutdown(user_utterance):
                print("Cade: Okay, shutting down. Thank you.")

                # Let the AI backend extract & store any durable memories from this session
                try:
                    update_long_term_memory_from_history(history, source="conversation")
                except Exception as e:
                    print(f"[memory] Failed to update long-term memory from history: {e}")

                if eye:
                    eye.standby()
                speak("Okay, going into standby mode")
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
 
            reply = get_streamed_reply(history, user_utterance)
            handle_model_reply(history, user_utterance, reply, eye)
 
            if eye:
                eye.listening()
 
 
if __name__ == "__main__":
    try:
        cade_loop()
    except KeyboardInterrupt:
        print("\n[main] Interrupted, exiting.")
