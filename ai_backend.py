# ai_backend.py
#
# Backend for K4D3 ("Cade"):
# - Uses OpenAI API for responses
# - Loads primary system prompt from cade_system_prompt.txt
# - Maintains per-session chat history
# - Provides:
#   - legacy auto-extracted long-term memory via cade_memory.json
#   - explicit long-term factual memory via memory/long_term.json

from __future__ import annotations

import json
import os
import time
import random
from pathlib import Path
from typing import List, Dict, Any, Iterator
from datetime import datetime
from openai import OpenAI

# ---------- PATHS & CONFIG ----------

ROOT_DIR = Path(__file__).resolve().parent
PROMPT_FILE = ROOT_DIR / "cade_system_prompt.txt"
INTERACTIVE_PROMPT_FILE = ROOT_DIR / "cade_interactive_prompt.txt"

# Legacy auto-extracted memory store
MEMORY_FILE = ROOT_DIR / "cade_memory.json"

# New explicit long-term memory store
MEMORY_PATH = ROOT_DIR / "memory" / "long_term.json"

# Models
# gpt-4.1-mini is shut down by OpenAI on 14 Jan 2027. gpt-5.4-mini is a
# reasoning model; with reasoning turned off ("none") it answers as quickly
# as a chat model. Override in .env with CADE_CHAT_MODEL / CADE_REASONING.
CHAT_MODEL = os.environ.get("CADE_CHAT_MODEL", "gpt-5.4-mini")   # main conversation model
SUMMARIZER_MODEL = os.environ.get("CADE_SUMMARIZER_MODEL", CHAT_MODEL)
VISION_MODEL = os.environ.get("CADE_VISION_MODEL", CHAT_MODEL)
REASONING_EFFORT = os.environ.get("CADE_REASONING", "none")

# History / memory limits (tweak as you like)
MAX_HISTORY_MESSAGES = 24   # per session (not counting system)
MAX_MEMORY_ITEMS = 60       # total legacy long-term memory chunks
TARGET_MEMORY_ITEMS = 40    # after pruning/summarizing, aim for about this many

# ---------- OPENAI CLIENT ----------

# Uses OPENAI_API_KEY from environment.
# Without a timeout, a request on a dropped wifi connection can hang for 10
# minutes (the library default). Background calls (memory, vision) get a
# minute; live replies are streamed, and give up if no data arrives for
# CADE_LLM_TIMEOUT seconds (one quick retry), so Cade can say so instead of
# freezing.
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    timeout=60.0,
)
STREAM_TIMEOUT = float(os.environ.get("CADE_LLM_TIMEOUT", "12"))   # seconds
_stream_client = client.with_options(max_retries=1)


# ---------- CHAT CALLS ----------
#
# Newer models don't accept every parameter older ones did (e.g. temperature
# on reasoning models), and older ones don't know reasoning_effort. Rather
# than crash, drop whatever a model rejects, remember that, and retry.

_UNSUPPORTED: dict = {}   # model -> set of parameter names it rejected
_EFFORT_FALLBACK = {"none": "minimal", "minimal": "low"}


def chat_create(**kwargs):
    """client.chat.completions.create with model-appropriate settings."""
    model = kwargs.get("model", CHAT_MODEL)
    kwargs.setdefault("model", model)
    if REASONING_EFFORT and str(model).startswith(("gpt-5", "o")):
        kwargs.setdefault("reasoning_effort", REASONING_EFFORT)
    api = client
    if kwargs.get("stream"):
        kwargs.setdefault("timeout", STREAM_TIMEOUT)
        api = _stream_client
    for _ in range(4):
        for name in _UNSUPPORTED.get(model, ()):
            kwargs.pop(name, None)
        try:
            return api.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e).lower()
            status = getattr(e, "status_code", None)
            if status != 400:
                raise
            if "reasoning_effort" in msg and kwargs.get("reasoning_effort") in _EFFORT_FALLBACK:
                kwargs["reasoning_effort"] = _EFFORT_FALLBACK[kwargs["reasoning_effort"]]
                print(f"[llm] {model}: trying reasoning_effort={kwargs['reasoning_effort']}")
                continue
            bad = [p for p in ("temperature", "reasoning_effort", "max_tokens", "top_p",
                               "response_format")
                   if p in kwargs and p in msg]
            if not bad:
                raise
            print(f"[llm] {model} doesn't accept {', '.join(bad)}; leaving it out.")
            _UNSUPPORTED.setdefault(model, set()).update(bad)
    return api.chat.completions.create(**kwargs)


# ---------- TYPES ----------

Message = Dict[str, str]           # {"role": "system"/"user"/"assistant", "content": str}
History = List[Message]
MemoryItem = Dict[str, Any]        # {"text": str, "created_at": float, "source": str, "importance": int}


# ---------- SYSTEM PROMPT LOADING ----------

def _load_system_prompt() -> str:
    if PROMPT_FILE.exists():
        return PROMPT_FILE.read_text(encoding="utf-8").strip()
    # Fallback default if file missing
    return (
        "You are K4D3 (Cade), a friendly, concise voice assistant. "
        "Keep replies short and natural, suitable for speaking aloud."
    )

# ---------- NEW LONG-TERM MEMORY (memory/long_term.json) ----------

def load_long_term_memory(max_chars: int = 1500, exclude_people: bool = True) -> str:
    """
    Returns a combined memory string (max_chars limit) from memory/long_term.json,
    sorted by importance (desc).

    File format:
    {
      "facts": [
        {
          "id": "owner_name",
          "text": "The user's name is Sean.",
          "created": "2025-11-23T12:00:00",
          "importance": 10
        },
        ...
      ]
    }
    """
    if not MEMORY_PATH.exists():
        return ""

    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return ""

    facts = data.get("facts", [])
    if not isinstance(facts, list):
        return ""

    # Facts about someone Cade knows by face are shown only while that
    # person is talking to him (see person_facts()).
    if exclude_people:
        known = _known_person_ids()
        facts = [f for f in facts if f.get("person_id") not in known]

    # Sort by importance (desc)
    facts = sorted(facts, key=lambda f: -f.get("importance", 5))

    buf: List[str] = []
    total = 0

    for f in facts:
        t = str(f.get("text", "")).strip()
        if not t:
            continue
        cost = len(t) + 2  # +2 for bullet/newline
        if total + cost > max_chars:
            break
        buf.append("- " + t)
        total += cost

    return "\n".join(buf)


def _known_person_ids() -> set:
    try:
        import people
        return people.db().ids()
    except Exception:
        return set()


def _read_facts() -> List[dict]:
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            facts = json.load(f).get("facts", [])
        return facts if isinstance(facts, list) else []
    except Exception:
        return []


def _write_facts(facts: List[dict]) -> None:
    data = {}
    try:
        if MEMORY_PATH.exists():
            with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
    except Exception:
        data = {}
    data["facts"] = facts
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEMORY_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(MEMORY_PATH)


def person_facts(person_id: str, max_chars: int = 800) -> str:
    """Bullet list of what Cade remembers about one person ('' if nothing)."""
    if not person_id:
        return ""
    facts = [f for f in _read_facts() if f.get("person_id") == person_id]
    facts.sort(key=lambda f: (-f.get("importance", 5), str(f.get("created", ""))))
    buf, total = [], 0
    for f in facts:
        t = str(f.get("text", "")).strip()
        if not t or total + len(t) + 2 > max_chars:
            continue
        buf.append("- " + t)
        total += len(t) + 2
    return "\n".join(buf)


def forget_person_facts(person_id: str) -> int:
    """Delete every fact about one person. Returns how many were removed."""
    facts = _read_facts()
    keep = [f for f in facts if f.get("person_id") != person_id]
    if len(keep) != len(facts):
        try:
            _write_facts(keep)
        except Exception as e:
            print(f"[memory] Couldn't update long_term.json: {e}")
            return 0
    return len(facts) - len(keep)


PERSON_FACTS_MAX = 25      # facts kept per known person


def compress_memory(max_chars: int = 3000) -> None:
    """
    Keep the explicit long-term memory (memory/long_term.json) within a rough
    character budget. Higher-importance facts are kept first.
    """
    if not MEMORY_PATH.exists():
        return

    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return

    facts = data.get("facts", [])
    if not isinstance(facts, list):
        return

    # Facts about known people have their own allowance per person
    known = _known_person_ids()
    personal: Dict[str, List[dict]] = {}
    general: List[dict] = []
    for f in facts:
        (personal.setdefault(f["person_id"], []) if f.get("person_id") in known
         else general).append(f)

    # Sort by importance (desc)
    facts_sorted = sorted(general, key=lambda f: -f.get("importance", 5))

    kept: List[dict] = []
    for items in personal.values():
        items.sort(key=lambda f: str(f.get("created", "")), reverse=True)   # newest...
        items.sort(key=lambda f: -f.get("importance", 5))                    # ...within importance
        kept += items[:PERSON_FACTS_MAX]
    total = 0

    for f in facts_sorted:
        text = str(f.get("text", "")).strip()
        if not text:
            continue
        cost = len(text) + 2
        if total + cost > max_chars:
            continue
        kept.append(f)
        total += cost

    data["facts"] = kept
    try:
        MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        # Don't crash Cade over memory compression trouble
        pass

# ---------- LEGACY AUTO-EXTRACTED MEMORY (cade_memory.json) ----------

def _load_memory() -> List[MemoryItem]:
    if not MEMORY_FILE.exists():
        return []
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def _save_memory(memories: List[MemoryItem]) -> None:
    MEMORY_FILE.write_text(json.dumps(memories, indent=2), encoding="utf-8")


def _memory_as_bullets(memories: List[MemoryItem]) -> str:
    if not memories:
        return "No prior memories."
    lines = [f"- {m['text']}" for m in memories]
    return "\n".join(lines)


# ---------- HISTORY CONSTRUCTION ----------

def _date_note() -> str:
    try:
        import online_tools
        now = online_tools.describe_now()
    except Exception:
        now = datetime.now().strftime("%A %d %B %Y")
    return (f"This conversation started on {now} (Pi clock). Your own knowledge "
            "stops at your training date: for anything recent or time-sensitive, "
            "use WEB_SEARCH; for the exact current time, use TIME.")


def _people_note() -> str:
    """Who Cade knows by face (names only; fingerprints never leave the Pi)."""
    try:
        import people
        if not people.enabled():
            return ""
        d = people.db()
        known = sorted((d.name(pid), people.appearance_text(pid)) for pid in d.ids())
    except Exception:
        return ""
    if not known:
        return ("\n\nYou can recognise people by face, but you don't know anyone's face "
                "yet.")
    lines = ["\n\nPeople you know by face (what they look like, from your own notes):"]
    for i, (name, looks) in enumerate(known):
        lines.append(f"- {name}" + (f": {looks}" if looks and i < 12 else ""))
    lines.append("What you remember about one of them is shown when they're talking to you.")
    return "\n".join(lines)


def new_history() -> History:
    """
    Create a fresh history for a new ACTIVE session.

    - Loads the base system prompt
    - Loads unified explicit/auto long-term memory from memory/long_term.json
    - Injects them into a single system message
    """
    base_prompt = _load_system_prompt()

    # Explicit + auto facts (all live in memory/long_term.json)
    long_term_text = load_long_term_memory()

    if long_term_text:
        combined_memory = long_term_text
    else:
        combined_memory = "No prior memories."

    system_content = (
        f"{base_prompt}\n\n{_date_note()}{_people_note()}\n\n"
        "You also have some remembered facts and summaries about the user and past interactions.\n"
        "Use them when relevant, but do not hallucinate additional details.\n\n"
        "Memories:\n"
        f"{combined_memory}"
    )

    history: History = [
        {"role": "system", "content": system_content}
    ]
    return history


# ---------- INTERACTIVE MODE (JSON replies) ----------
#
# In interactive mode Cade hears everything said in the room, so every reply
# is a small JSON object: should he respond, check ("were you talking to
# me?") or ignore it, an optional tool call, and what to say. Keys come in
# this order, so the decision arrives first and the reply can be spoken
# while it is still streaming in.

INTERACTIVE_TOOLS = ["SEE", "REMEMBER", "FORGET", "VOLUME", "CHECK_CODE", "TIME", "WEB_SEARCH",
                     "INTRODUCE", "FORGET_PERSON", "DESCRIBE_PERSON"]

INTERACTIVE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "cade_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["respond", "check", "ignore"]},
                "tool": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "enum": INTERACTIVE_TOOLS},
                                "args_json": {"type": "string"},
                            },
                            "required": ["name", "args_json"],
                            "additionalProperties": False,
                        },
                    ]
                },
                "reply": {"type": "string"},
            },
            "required": ["action", "tool", "reply"],
            "additionalProperties": False,
        },
    },
}


def _persona_text() -> str:
    """The character part of the main prompt (before the MODE:CHAT/ACT format rules)."""
    base = _load_system_prompt()
    cut = base.find("You MUST always respond")
    return (base[:cut] if cut > 0 else base).strip()


def new_interactive_history() -> History:
    """Fresh history for interactive mode: persona + memories + JSON rules."""
    rules = (INTERACTIVE_PROMPT_FILE.read_text(encoding="utf-8").strip()
             if INTERACTIVE_PROMPT_FILE.exists() else
             'Reply only with JSON: {"action": "respond"|"check"|"ignore", '
             '"tool": null, "reply": "..."}')
    memories = load_long_term_memory() or "No prior memories."
    system_content = (
        f"{_persona_text()}\n\n{rules}\n\n{_date_note()}{_people_note()}\n\n"
        "You also have some remembered facts about the user and past interactions.\n"
        "Use them when relevant, but do not hallucinate additional details.\n\n"
        f"Memories:\n{memories}"
    )
    return [{"role": "system", "content": system_content}]


def stream_chat(messages: History, **kwargs) -> Iterator[str]:
    """Stream text tokens for an exact message list (no history bookkeeping)."""
    stream = chat_create(model=kwargs.pop("model", CHAT_MODEL), messages=messages,
                         stream=True, **kwargs)
    for chunk in stream:
        if not chunk.choices:
            continue
        token = getattr(chunk.choices[0].delta, "content", None)
        if token:
            yield token


def trim_history(history: History) -> None:
    _trim_history_inplace(history)


# ---------- HISTORY TRIMMING ----------

def _trim_history_inplace(history: History) -> None:
    """
    Keep the system message + last N user/assistant messages.
    Mutates the history list in place.
    """
    if len(history) <= MAX_HISTORY_MESSAGES + 1:
        return

    system_msg = history[0]
    tail = history[1:]
    tail = tail[-MAX_HISTORY_MESSAGES:]
    history.clear()
    history.append(system_msg)
    history.extend(tail)


# ---------- MAIN CHAT COMPLETION ----------

def generate_response(history: History, user_text: str) -> str:
    """
    Append a user message, call the OpenAI chat model, append assistant reply,
    and return the reply text.
    """
    if not user_text:
        return ""

    history.append({"role": "user", "content": user_text})
    _trim_history_inplace(history)

    response = chat_create(
        model=CHAT_MODEL,
        messages=history,
    )

    reply = response.choices[0].message.content or ""
    history.append({"role": "assistant", "content": reply})
    return reply


def generate_response_streaming(history: History, user_text: str) -> Iterator[str]:
    """
    Streaming version of generate_response.

    - Appends the user message to history
    - Calls the OpenAI chat model with stream=True
    - Yields text chunks as they arrive
    - After the stream finishes, appends the full assistant reply to history
    """
    if not user_text:
        return
        yield  # makes this a generator even if we early-return

    history.append({"role": "user", "content": user_text})
    _trim_history_inplace(history)

    stream = chat_create(
        model=CHAT_MODEL,
        messages=history,
        stream=True,
    )

    full_reply_parts: List[str] = []

    for chunk in stream:
        if not chunk.choices:   # e.g. a trailing usage-only chunk
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        token = getattr(delta, "content", None)
        if not token:
            continue

        full_reply_parts.append(token)
        yield token

    full_reply = "".join(full_reply_parts).strip()
    if full_reply:
        history.append({"role": "assistant", "content": full_reply})

# ---------- MEMORY EXTRACTION / PRUNING (LEGACY AUTO SYSTEM) ----------

def extract_memories_from_history(history: History, max_new: int = 5) -> List[str]:
    """
    Ask the model to extract important, reusable "memories" from the conversation.

    Returns a list of strings, each a short memory like:
      - "User lives in Anytown, California."
      - "User prefers responses in Japanese."
    """
    # Dont include the initial system message, just the dialog
    dialog = history[1:]

    system = (
        "You are a memory extraction module for a voice assistant.\n"
        "Given a conversation, identify up to a few concise, durable facts or preferences "
        "about the user or ongoing long-term projects.\n"
        "Only include items that would be useful in future conversations (e.g., preferences, "
        "personality, stable facts). Skip small talk and fleeting details.\n"
        f"Return ONLY a JSON list of strings, no extra text.\n"
        f"Limit to at most {max_new} items."
    )

    lines = []
    for m in dialog:
        role = m["role"]
        prefix = "User" if role == "user" else "Assistant" if role == "assistant" else "System"
        lines.append(f"{prefix}: {m['content']}")
    transcript = "\n".join(lines)

    messages: History = [
        {"role": "system", "content": system},
        {"role": "user", "content": transcript},
    ]

    resp = chat_create(
        model=SUMMARIZER_MODEL,
        messages=messages,
        temperature=0.2,
    )

    raw = resp.choices[0].message.content or "[]"

    try:
        memories = json.loads(raw)
        if isinstance(memories, list):
            return [str(x).strip() for x in memories if str(x).strip()]
    except Exception:
        pass

    return []


def update_long_term_memory_from_history(history: History, source: str = "conversation") -> None:
    """
    Unified auto-extracted memory updater.

    - Extracts a few new memories from the history.
    - Appends them as fact objects into memory/long_term.json.
    - If there are too many facts, compresses/summarizes.
    - Finally calls compress_memory() to enforce char budget.
    """
    new_memory_texts = extract_memories_from_history(history)
    if not new_memory_texts:
        return

    # Load existing unified memory
    try:
        if MEMORY_PATH.exists():
            with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {}
    except Exception as e:
        print(f"[memory] Failed to load long_term.json in update_long_term_memory_from_history: {e}")
        data = {}

    facts = data.get("facts", [])
    if not isinstance(facts, list):
        facts = []

    now_iso = datetime.utcnow().isoformat()

    for text in new_memory_texts:
        text = str(text).strip()
        if not text:
            continue
        facts.append(
            {
                "id": f"auto_{int(time.time())}_{random.randint(1000, 9999)}",
                "person_id": None,  # auto-extracted facts are general
                "text": text,
                "created": now_iso,
                "importance": 4,    # auto-extracted: medium importance
                "source": source,
            }
        )

    # If too many facts, summarize/compress them (facts about known people
    # are kept as they are: the summary would lose who they're about)
    known = _known_person_ids()
    general = [f for f in facts if f.get("person_id") not in known]
    if len(general) > MAX_MEMORY_ITEMS:
        facts = ([f for f in facts if f.get("person_id") in known]
                 + _prune_and_summarize_memories(general))

    data["facts"] = facts

    try:
        MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[memory] Failed to save long_term.json in update_long_term_memory_from_history: {e}")
        return

    # Finally keep it lean by character budget
    compress_memory()




def _prune_and_summarize_memories(facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    When unified memory is too large, use the model to compress all fact texts
    into at most TARGET_MEMORY_ITEMS summary bullet points, and rebuild facts
    from those summaries.
    """
    # Extract just the text strings
    memory_texts = []
    for f in facts:
        t = str(f.get("text", "")).strip()
        if t:
            memory_texts.append(t)

    if not memory_texts:
        return []

    system = (
        "You are a memory compression module for a voice assistant.\n"
        "You receive a list of many memory bullet points about the user.\n"
        "Some may be redundant or overly specific.\n"
        f"Condense and merge them into at most {TARGET_MEMORY_ITEMS} bullet points that preserve "
        "all important long-term facts and preferences.\n"
        "Return ONLY a JSON list of strings, no extra commentary."
    )

    user_content = json.dumps(memory_texts, ensure_ascii=False, indent=2)

    messages: History = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]

    resp = chat_create(
        model=SUMMARIZER_MODEL,
        messages=messages,
        temperature=0.2,
    )

    raw = resp.choices[0].message.content or "[]"

    try:
        compressed = json.loads(raw)
        if not isinstance(compressed, list):
            raise ValueError("Not a list")

        now_iso = datetime.utcnow().isoformat()
        new_facts: List[Dict[str, Any]] = []
        for idx, text in enumerate(compressed):
            text = str(text).strip()
            if not text:
                continue
            new_facts.append(
                {
                    "id": f"summary_{int(time.time())}_{idx}",
                    "person_id": None,   # summaries are generic
                    "text": text,
                    "created": now_iso,
                    "importance": 5,     # slightly higher than auto-extracted
                    "source": "summary",
                }
            )
        return new_facts
    except Exception as e:
        print(f"[memory] Summary compression failed, falling back to recent facts: {e}")
        # If summarization fails, keep the most recent facts up to TARGET_MEMORY_ITEMS
        # Sort by created time if present
        def created_ts(f):
            created = f.get("created")
            if not created:
                return 0.0
            try:
                return datetime.fromisoformat(created.replace("Z", "+00:00")).timestamp()
            except Exception:
                return 0.0

        facts_sorted = sorted(facts, key=lambda f: -created_ts(f))
        return facts_sorted[:TARGET_MEMORY_ITEMS]

