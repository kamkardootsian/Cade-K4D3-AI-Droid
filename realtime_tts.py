"""
realtime_tts.py

Cade's voice via OpenAI's Realtime API (gpt-realtime-2.1-mini).

OpenAI is shutting down its old text-to-speech models (gpt-4o-mini-tts and
friends) on 6 January 2027 and points to the Realtime API instead. That API
is built for live conversation, so we use it as a "reader": each sentence is
sent as a one-off response that isn't added to any conversation, and the
model is told to read it out word for word. Audio comes back as 24 kHz
16-bit mono PCM, the same format the speaker player already uses.

Connections are kept open and reused (a pool), so each sentence costs one
round trip, not a new TLS + websocket handshake.

Needs the `websockets` package:  pip install websockets
Settings (environment variables, e.g. in .env):
    CADE_VOICE           voice name (default "cedar"; also marin, ash, ballad,
                         coral, echo, sage, shimmer, verse, alloy)
    CADE_REALTIME_MODEL  default "gpt-realtime-2.1-mini"
"""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import threading
import time
from typing import Iterator

REALTIME_MODEL = os.environ.get("CADE_REALTIME_MODEL", "gpt-realtime-2.1-mini")
VOICE = os.environ.get("CADE_VOICE", "cedar")
URL = "wss://api.openai.com/v1/realtime?model=" + REALTIME_MODEL
CONNECT_TIMEOUT = 5.0
EVENT_TIMEOUT = 8.0          # max wait between events once a response started

READER_INSTRUCTIONS = (
    "You are the voice of K4D3 (\"Cade\"), a slightly snarky Star Wars-style "
    "protocol droid. You are a text-to-speech reader: read the user's message "
    "aloud exactly as written, word for word, in the language it is written in, "
    "then stop. Never answer it, comment on it, translate it, or add, drop or "
    "change words. Speak clearly at a natural, brisk pace."
)

try:
    from websockets.sync.client import connect as _ws_connect
    AVAILABLE = True
except Exception:  # package not installed
    _ws_connect = None
    AVAILABLE = False


class RealtimeError(Exception):
    pass


class _Conn:
    """One open Realtime websocket, configured as a reader."""

    def __init__(self):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RealtimeError("OPENAI_API_KEY not set")
        self.ws = _ws_connect(
            URL,
            additional_headers={"Authorization": f"Bearer {key}"},
            open_timeout=CONNECT_TIMEOUT,
            max_size=None,
        )
        self.dead = False
        self.born = time.monotonic()
        self._wait_for("session.created", timeout=CONNECT_TIMEOUT)
        self.send({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": READER_INSTRUCTIONS,
                "audio": {"output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": VOICE,
                }},
            },
        })
        self._wait_for("session.updated", timeout=CONNECT_TIMEOUT)

    def send(self, event: dict) -> None:
        self.ws.send(json.dumps(event))

    def recv(self, timeout: float) -> dict:
        try:
            return json.loads(self.ws.recv(timeout=timeout))
        except TimeoutError:
            self.dead = True
            raise RealtimeError("timed out waiting for the voice server")
        except Exception as e:
            self.dead = True
            raise RealtimeError(f"connection lost: {e}")

    def _wait_for(self, kind: str, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.dead = True
                raise RealtimeError(f"no {kind} from the voice server")
            ev = self.recv(left)
            if ev.get("type") == "error":
                self.dead = True
                raise RealtimeError(_err_text(ev))
            if ev.get("type") == kind:
                return ev

    def close(self) -> None:
        self.dead = True
        try:
            self.ws.close()
        except Exception:
            pass


def _err_text(ev: dict) -> str:
    err = ev.get("error") or {}
    return f"{err.get('code') or err.get('type') or 'error'}: {err.get('message') or err}"


# ---------- connection pool ----------

_pool: "queue.LifoQueue[_Conn]" = queue.LifoQueue()
MAX_CONN_AGE_S = 40 * 60     # Realtime sessions are time-limited; renew early


def _get_conn() -> tuple:
    """(connection, came_from_pool)"""
    while True:
        try:
            c = _pool.get_nowait()
        except queue.Empty:
            return _Conn(), False
        if c.dead or time.monotonic() - c.born > MAX_CONN_AGE_S:
            c.close()
            continue
        return c, True


def _put_conn(c: _Conn) -> None:
    if not c.dead:
        _pool.put(c)


def ensure_warm() -> None:
    """Make sure a fresh, open connection is waiting (call in the background)."""
    if not AVAILABLE:
        return
    try:
        c, _ = _get_conn()     # drops stale ones, opens a new one if needed
        _put_conn(c)
    except Exception as e:
        print(f"[tts] Realtime voice not reachable yet: {e}")


def _drain_after_cancel(c: _Conn) -> None:
    """The listener stopped early (barge-in): cancel and drain, then reuse."""
    try:
        c.send({"type": "response.cancel"})
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if c.recv(deadline - time.monotonic()).get("type") == "response.done":
                _put_conn(c)
                return
    except Exception:
        pass
    c.close()


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


def pcm_stream(text: str) -> Iterator[bytes]:
    """Yield 24 kHz S16LE mono PCM for `text`, as it is generated."""
    if not AVAILABLE:
        raise RealtimeError("the 'websockets' package is not installed (pip install websockets)")
    c, pooled = _get_conn()
    got_audio = False
    try:
        for chunk in _speak_on(c, text):
            got_audio = True
            yield chunk
    except RealtimeError:
        # An idle pooled connection may have been closed by the server: retry
        # once on a fresh one, as long as nothing has been played yet.
        if got_audio or not pooled:
            raise
        yield from _speak_on(_Conn(), text)


def _speak_on(c: _Conn, text: str) -> Iterator[bytes]:
    finished = False
    said = []
    try:
        try:
            c.send({
                "type": "response.create",
                "response": {
                    "conversation": "none",          # don't build up a conversation
                    "output_modalities": ["audio"],
                    "instructions": READER_INSTRUCTIONS,
                    "input": [{
                        "type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }],
                },
            })
        except Exception as e:
            c.dead = True
            raise RealtimeError(f"connection lost: {e}")
        while True:
            ev = c.recv(EVENT_TIMEOUT)
            kind = ev.get("type", "")
            if kind == "response.output_audio.delta":
                chunk = base64.b64decode(ev.get("delta", ""))
                if chunk:
                    yield chunk
            elif kind == "response.output_audio_transcript.delta":
                said.append(ev.get("delta", ""))
            elif kind == "response.done":
                finished = True
                status = (ev.get("response") or {}).get("status")
                if status not in (None, "completed"):
                    details = (ev.get("response") or {}).get("status_details")
                    print(f"[tts] Realtime response {status}: {details}")
                break
            elif kind == "error":
                finished = True
                raise RealtimeError(_err_text(ev))
    finally:
        if finished:
            _put_conn(c)
            spoken = "".join(said)
            if spoken and _norm(spoken) != _norm(text):
                print(f"[tts] Note: voice said {spoken!r} for {text!r}")
        elif c.dead:
            c.close()
        else:
            threading.Thread(target=_drain_after_cancel, args=(c,), daemon=True).start()
