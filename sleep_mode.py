"""
sleep_mode.py

"Goodnight, K4": Cade asks when to wake up and whether to wake you, then
goes to sleep.

  asleep       deaf except "wake up" with his name. The first one gets a
               protest ("It's only 7, I'm still tired"); a second within
               wake_window_s gets him up (-> standby).
  wake time    with an alarm: he wakes you ("Wake up, Sean! It's 9 AM...")
               until you say you're up (-> good morning, standby) or ask for
               more time (snooze). Without one: he gets up quietly (-> standby).

The plan is kept in sleep_state.json, so a restart doesn't wake him up (or
lose the alarm). Knobs: [sleep] in addressee.toml.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import addressee
import people

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "sleep_state.json"     # git-ignored: holds a name

ASK_REPLY = "What time should I wake up, and would you like me to wake you?"
ASK_AGAIN_REPLY = "Sorry, what time should I wake up?"
CANCEL_REPLY = "Oh. Okay, I'll stay up then."
CACHED_PHRASES = [ASK_REPLY, ASK_AGAIN_REPLY, CANCEL_REPLY]

GIVE_IN = ["Okay, fine. I'm up.", "Ugh. Fine. I'm awake.", "Alright, alright. I'm up.",
           "Fine. But I'm not happy about it."]
PROTEST = ["It's only {now}. I'm still tired.", "Five more minutes. It's only {now}.",
           "It's {now}. Droids need their sleep too.", "No. It's {now}. Go away."]
SNARK = ["Rise and shine, the day isn't going to waste itself.",
         "I've been up for two seconds and I'm already more productive than you.",
         "Come on, up you get.", "I can do this all morning. Can you?",
         "This is your droid speaking. Get up.", "Last warning. Well, not really."]

PERSONA = ("You are K4 (also called Cade), a small droid with a dry, snarky but "
           "affectionate personality. What you write is spoken aloud: plain text, no "
           "emoji, no stage directions, no quotation marks.")


def _cfg() -> dict:
    return addressee.CFG.get("sleep", {})


def _cb():
    import cade_brain     # imported late: cade_brain imports this module
    return cade_brain


def _eye(eye, name: str) -> None:
    if eye is None:
        return
    try:
        getattr(eye, name)()
    except Exception as e:
        print(f"[eye] {name} failed: {e}")


# ---------------------------------------------------------------------------
# What was said
# ---------------------------------------------------------------------------

def _has_any(text: str, phrases) -> bool:
    norm = f" {addressee.normalize(text)} "
    return any(f" {addressee.normalize(p)} " in norm for p in phrases if addressee.normalize(p))


def is_goodnight(text: str, need_name: bool = False) -> bool:
    """'Goodnight, K4' / 'go to sleep'. need_name: his name must be in it too."""
    if not _has_any(text, _cfg().get("goodnight", [])):
        return False
    return not need_name or addressee.name_match(text)[0] is not None


def is_awake(text: str) -> bool:
    return _has_any(text, _cfg().get("awake", []))


_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}


def snooze_minutes(text: str):
    """Minutes asked for ('ten more minutes' -> 10), the default for 'snooze', or None."""
    norm = addressee.normalize(text)
    m = re.search(r"\b(\d{1,2}|" + "|".join(_NUMBERS) + r") (more )?min", norm)
    if m:
        n = m.group(1)
        return max(1, min(60, int(n) if n.isdigit() else _NUMBERS[n]))
    if _has_any(text, _cfg().get("snooze", [])):
        return int(_cfg().get("snooze_min", 10))
    return None


_TIME_WORDS = re.compile(
    r"\d|o ?clock|\b(am|pm|noon|midnight|morning|tomorrow|hours?|minutes?|alarm|wake|one|two|"
    r"three|four|five|six|seven|eight|nine|ten|eleven|twelve|half)\b")


def mentions_time(text: str) -> bool:
    names = {addressee.normalize(n) for n in addressee.CFG["names"]["strong"]
             + addressee.CFG["names"]["near"]}
    words = [w for w in addressee.normalize(text).split() if w not in names]
    return bool(_TIME_WORDS.search(" ".join(words)))


# ---------------------------------------------------------------------------
# Times
# ---------------------------------------------------------------------------

def say_time(dt: datetime, now: datetime = None, with_day: bool = False) -> str:
    """'9 AM', '7:30 AM', 'noon'; with_day: '9 AM tomorrow'."""
    if dt.hour == 12 and dt.minute == 0:
        s = "noon"
    elif dt.hour == 0 and dt.minute == 0:
        s = "midnight"
    else:
        h = dt.hour % 12 or 12
        s = (f"{h}" if dt.minute == 0 else f"{h}:{dt.minute:02d}") + \
            (" AM" if dt.hour < 12 else " PM")
    if with_day:
        now = now or datetime.now()
        if dt.date() == now.date() + timedelta(days=1):
            s += " tomorrow"
        elif dt.date() != now.date():
            s += f" on {dt:%A}"
    return s


def _ask_llm(prompt: str, timeout: float = 10.0):
    try:
        import ai_backend
        r = ai_backend.chat_create(
            messages=[{"role": "system", "content": PERSONA},
                      {"role": "user", "content": prompt}],
            timeout=timeout)
        text = r.choices[0].message.content or ""
        if isinstance(text, list):
            text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
        return str(text).strip() or None
    except Exception as e:
        print(f"[sleep] Couldn't reach the model: {e}")
        return None


def parse_plan(text: str, now: datetime = None) -> dict:
    """
    What they asked for, from 'wake me up at 9 tomorrow', 'just get up at 8,
    don't wake me', 'sleep until I wake you', 'never mind'...
    Returns {"wake_at": datetime or None, "alarm": bool, "cancel": bool}.
    """
    now = now or datetime.now()
    reply = _ask_llm(
        f"Now: {now:%A %d %B %Y, %H:%M} (local time).\n"
        "Someone is telling a robot when to wake up. The robot asked: "
        f"\"{ASK_REPLY}\" They said: \"{text}\"\n"
        'Reply with JSON only: {"wake_at": "YYYY-MM-DD HH:MM" or null, '
        '"alarm": true or false, "cancel": true or false}\n'
        "- wake_at: when the robot should wake up. A time without a date is the next "
        "time it comes round; 'in 8 hours' counts from now. null if they gave no time or "
        "want the robot to sleep until they wake it.\n"
        "- alarm: true if they want the robot to wake them (or gave a time and didn't say "
        "not to). false if they said not to wake them, or gave no time.\n"
        "- cancel: true only if they changed their mind about the robot going to sleep "
        "('never mind', 'not yet').")
    plan = {"wake_at": None, "alarm": False, "cancel": False}
    m = re.search(r"\{.*\}", reply or "", re.S)
    if m:
        try:
            d = json.loads(m.group())
            plan["cancel"] = bool(d.get("cancel"))
            plan["alarm"] = bool(d.get("alarm"))
            if d.get("wake_at"):
                plan["wake_at"] = datetime.strptime(str(d["wake_at"])[:16], "%Y-%m-%d %H:%M")
        except Exception as e:
            print(f"[sleep] Couldn't read the plan {m.group()!r}: {e}")
    else:
        plan.update(_parse_plan_simple(text, now))
    w = plan["wake_at"]
    if w is not None:
        if w <= now:
            w += timedelta(days=1)
        plan["wake_at"] = w if w - now <= timedelta(hours=48) else None
    if plan["wake_at"] is None:
        plan["alarm"] = False
    return plan


def _parse_plan_simple(text: str, now: datetime) -> dict:
    """No model: '9', '9 am', '7:30 pm', 'nine', 'never mind'."""
    norm = addressee.normalize(text)
    if re.search(r"\b(never ?mind|not yet|cancel|forget it|actually no|i m not going)\b", norm):
        return {"wake_at": None, "alarm": False, "cancel": True}
    m = re.search(r"\b(\d{1,2})(?: (\d{2}))? ?(am|pm|a m|p m)?\b", norm)
    hour = minute = None
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        ampm = (m.group(3) or "").replace(" ", "")
    else:
        m = re.search(r"\b(" + "|".join(list(_NUMBERS)[:9] + ["ten", "eleven", "twelve"]) +
                      r")\b ?(am|pm|a m|p m)?", norm)
        if m:
            hour = {"eleven": 11, "twelve": 12}.get(m.group(1)) or _NUMBERS[m.group(1)]
            minute, ampm = 0, (m.group(2) or "").replace(" ", "")
    if hour is None or hour > 23 or minute > 59:
        return {"wake_at": None, "alarm": False}
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    w = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    no_wake = re.search(r"\b(don t|do not|no need to) wake\b|\bno alarm\b", norm)
    return {"wake_at": w, "alarm": not no_wake}


# ---------------------------------------------------------------------------
# State on disk
# ---------------------------------------------------------------------------

def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"[sleep] Couldn't read {STATE_FILE.name} ({e}); ignoring it.")
        return None


def save_state(st: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE_FILE)


def clear_state() -> None:
    try:
        STATE_FILE.unlink()
    except FileNotFoundError:
        pass


def is_asleep() -> bool:
    """True if he was asleep when he last stopped (resume sleeping at startup)."""
    return load_state() is not None


def _wake_at(st: dict):
    w = st.get("wake_at")
    return datetime.fromisoformat(w) if w else None


# ---------------------------------------------------------------------------
# Going to sleep
# ---------------------------------------------------------------------------

def bedtime(eye, text: str, speaker: dict = None) -> bool:
    """
    'Goodnight' was said: agree a wake-up time, save it. True = go to sleep,
    False = they changed their mind.
    """
    cb = _cb()
    who = {"sp": speaker}
    look = None
    if speaker is None and people.enabled():
        def _identify():
            try:
                who["sp"] = people.identify_now()
            except Exception as e:
                print(f"[people] Couldn't check who is there: {e}")
        look = threading.Thread(target=_identify, daemon=True)
        look.start()

    plan = parse_plan(text) if mentions_time(text) else None
    if plan is None or (plan["wake_at"] is None and not plan["cancel"]):
        plan = None
        for question in (ASK_REPLY, ASK_AGAIN_REPLY):
            _eye(eye, "speaking")
            cb.speak_cached(question)
            _eye(eye, "listening")
            answer = cb.listen_and_transcribe_auto(max_wait=20)
            if answer and answer.strip():
                print(f"[sleep] Heard: {answer!r}")
                plan = parse_plan(answer)
                break
        if plan is None:
            plan = {"wake_at": None, "alarm": False, "cancel": False}
    if plan["cancel"]:
        print("[sleep] Not going to sleep after all.")
        _eye(eye, "speaking")
        cb.speak_cached(CANCEL_REPLY)
        return False

    if look is not None:
        look.join(1.5)
    sp = who["sp"] or {}
    pid = sp.get("id") if sp.get("confidence") in ("high", "medium") else None
    name = people.db().name(pid) if pid else None

    now = datetime.now()
    w = plan["wake_at"]
    night = f"Goodnight, {name}!" if name else "Goodnight!"
    if w and plan["alarm"]:
        line = f"Okay, I'll wake you up at {say_time(w, now, with_day=True)}. {night}"
    elif w:
        line = (f"Okay, I'll get up at {say_time(w, now, with_day=True)} without waking "
                f"you. {night}")
    else:
        line = f"Okay, I'll sleep until you wake me up. {night}"
    save_state({"since": now.isoformat(timespec="seconds"),
                "wake_at": w.isoformat(timespec="minutes") if w else None,
                "alarm": bool(w and plan["alarm"]), "for_id": pid, "for_name": name})
    print(f"[sleep] Going to sleep. Wake at: {w or 'when woken'}; "
          f"alarm: {bool(w and plan['alarm'])}; for: {name or 'unknown'}.")
    _eye(eye, "speaking")
    cb.speak(line)
    _eye(eye, "sleeping")
    return True


# ---------------------------------------------------------------------------
# Asleep
# ---------------------------------------------------------------------------

def run(eye) -> str:
    """Sleep until woken (twice) or the wake-up time. Returns the next mode."""
    cb = _cb()
    st = load_state() or {"since": datetime.now().isoformat(timespec="seconds"),
                          "wake_at": None, "alarm": False}
    save_state(st)
    c = _cfg()
    window = float(c.get("wake_window_s", 300))
    grace = timedelta(minutes=float(c.get("late_alarm_grace_min", 30)))
    w = _wake_at(st)
    print(f"[STATE] ASLEEP until {say_time(w, with_day=True) if w else 'woken'}"
          f"{' (alarm on)' if st.get('alarm') else ''}. "
          "Say 'wake up, K4' twice to wake him early.")
    _eye(eye, "sleeping")
    first_wake = None
    while True:
        now = datetime.now()
        if w is not None and now >= w:
            if st.get("alarm") and now - w <= grace:
                return ring(eye, st)
            print("[sleep] Wake-up time; getting up quietly.")
            clear_state()
            _eye(eye, "standby")
            return "standby"

        wait = 60.0 if w is None else max(3.0, min(60.0, (w - now).total_seconds()))
        text = cb.listen_standby(max_wait=wait)
        if not text:
            continue
        print(f"[ASLEEP] Heard: {text!r}")
        if not addressee.is_wake_up_command(text):
            print("[ASLEEP] (still asleep)")
            continue
        t = time.time()
        if first_wake is not None and t - first_wake <= window:
            print("[sleep] Woken up twice: getting up.")
            clear_state()
            _eye(eye, "speaking")
            cb.speak(random.choice(GIVE_IN))
            _eye(eye, "standby")
            return "standby"
        first_wake = t
        print("[sleep] Woken once: protesting.")
        _eye(eye, "listening")
        cb.speak(protest_line(st))
        _eye(eye, "sleeping")


def protest_line(st: dict) -> str:
    now = datetime.now()
    w = _wake_at(st)
    name = st.get("for_name")
    line = _ask_llm(
        f"You're asleep and someone just told you to wake up. It's {say_time(now)}."
        + (f" You were told to get up at {say_time(w, now, with_day=True)}." if w else "")
        + (f" The person who put you to bed is {name}." if name else "")
        + " Protest groggily in one short sentence (under 15 words) that mentions the time. "
          "Be inventive; don't start with 'Ugh'.", timeout=6)
    return line or random.choice(PROTEST).format(now=say_time(now))


# ---------------------------------------------------------------------------
# The alarm
# ---------------------------------------------------------------------------

def ring(eye, st: dict) -> str:
    """Wake them up until they answer. Returns the next mode."""
    cb = _cb()
    c = _cfg()
    name = st.get("for_name")
    repeat = float(c.get("alarm_repeat_s", 25))
    give_up = float(c.get("alarm_give_up_min", 15)) * 60
    started = time.time()
    print(f"[sleep] ALARM for {name or 'whoever set it'}.")

    # The snarky lines are written while he says the first bit
    lines = {"list": None}
    gen = threading.Thread(target=lambda: lines.update(list=alarm_lines(name)), daemon=True)
    gen.start()
    hey = f"Wake up, {name}!" if name else "Wake up!"
    _eye(eye, "wake_flash")
    _eye(eye, "speaking")
    cb.speak(f"Hey, wake up! {hey} It's {say_time(datetime.now())}.")
    gen.join(5)
    snark = lines["list"] or random.sample(SNARK, len(SNARK))

    i = 0
    while True:
        line = snark[0] if i == 0 else f"{hey} {snark[i % len(snark)]}"
        _eye(eye, "wake_flash")
        _eye(eye, "speaking")
        cb.speak(line)
        i += 1
        _eye(eye, "listening")
        text = cb.listen_and_transcribe_auto(max_wait=repeat)
        if text:
            print(f"[ALARM] Heard: {text!r}")
            mins = snooze_minutes(text)
            if mins is not None:
                w = datetime.now() + timedelta(minutes=mins)
                st.update(wake_at=w.isoformat(timespec="minutes"), alarm=True)
                save_state(st)
                print(f"[sleep] Snoozing {mins} min.")
                _eye(eye, "speaking")
                cb.speak(f"Fine. {mins} more minute{'s' if mins != 1 else ''}. "
                         "Then you're getting up.")
                _eye(eye, "sleeping")
                return "sleep"
            if is_awake(text):
                clear_state()
                _eye(eye, "speaking")
                cb.speak(good_morning_line(st) + " I'm standing by!")
                _eye(eye, "standby")
                return "standby"
        if time.time() - started > give_up:
            print("[sleep] Nobody answered the alarm; giving up.")
            clear_state()
            cb.speak("Fine. I give up. I'm standing by.")
            _eye(eye, "standby")
            return "standby"


def alarm_lines(name) -> list:
    now = datetime.now()
    text = _ask_llm(
        f"It's {say_time(now)} on {now:%A}. Last night "
        + (f"{name}" if name else "someone")
        + " asked you to wake them up at this time, and now you're doing it. Write 6 "
          "different short, snarky, playful wake-up lines (one sentence each, under 18 "
          "words), getting more insistent. Don't repeat their name or the time. One per "
          "line, no numbering.", timeout=6)
    if not text:
        return None
    out = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", ln).strip() for ln in text.splitlines()]
    out = [ln for ln in out if ln]
    return out or None


def good_morning_line(st: dict) -> str:
    now = datetime.now()
    name = st.get("for_name")
    facts = ""
    if st.get("for_id"):
        try:
            import ai_backend
            facts = ai_backend.person_facts(st["for_id"])
        except Exception:
            facts = ""
    line = _ask_llm(
        f"It's {say_time(now)} on {now:%A %d %B}. "
        + (f"{name}" if name else "The person")
        + " just got up after you woke them with your alarm. Give them a warm, personal, "
          "varied good-morning greeting in one or two short sentences. "
        + (f"Things you know about them (use one only if it fits naturally):\n{facts}\n"
           if facts else "")
        + "Don't say you're standing by; that's added after.", timeout=8)
    return line or (f"Good morning, {name}!" if name else "Good morning!")
