# online_tools.py
#
# Things Cade can check for himself:
#   check_time()   the Pi's clock, compared with an internet time server
#   web_search()   a quick web search (OpenAI's built-in search tool), for
#                  current events, scores, weather, prices...
#
# Settings (optional, in .env):
#   CADE_SEARCH_MODEL   model used for searching (default: the chat model)
#   CADE_CITY, CADE_REGION, CADE_COUNTRY   rough location for local results
#                       ("weather today"); COUNTRY is a 2-letter code, e.g. US
#   CADE_TIME_SERVER    NTP server to compare the clock with (pool.ntp.org)

from __future__ import annotations

import os
import socket
import struct
import subprocess
import time
from datetime import datetime

NTP_SERVER = os.environ.get("CADE_TIME_SERVER", "pool.ntp.org")
SEARCH_TIMEOUT_S = 25.0
_REJECTED_EFFORTS: set = set()   # reasoning levels the search model refused


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def _timedatectl(prop: str) -> str:
    try:
        out = subprocess.run(["timedatectl", "show", "-p", prop, "--value"],
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip()
    except Exception:
        return ""


def timezone_name() -> str:
    tz = _timedatectl("Timezone")
    if not tz:
        try:
            tz = open("/etc/timezone").read().strip()
        except Exception:
            tz = ""
    return tz


def ntp_time(server: str = NTP_SERVER, timeout: float = 2.0) -> float:
    """Current Unix time from an NTP server (simple SNTP request)."""
    packet = b"\x1b" + 47 * b"\0"          # version 3, client mode
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        t0 = time.time()
        s.sendto(packet, (server, 123))
        data, _ = s.recvfrom(48)
        t1 = time.time()
    secs, frac = struct.unpack("!II", data[40:48])     # transmit timestamp
    server_time = secs - 2208988800 + frac / 2**32     # NTP epoch is 1900
    return server_time + (t1 - t0) / 2                 # half the round trip


def describe_now(now: datetime | None = None) -> str:
    now = now or datetime.now().astimezone()
    hour = now.strftime("%I").lstrip("0") or "12"
    return f"{now.strftime('%A')} {now.day} {now.strftime('%B %Y')}, {hour}:{now.strftime('%M %p')} {now.strftime('%Z')}"


def check_time() -> str:
    """Local time, time zone, and how the clock compares to a time server."""
    now = datetime.now().astimezone()
    tz = timezone_name()
    parts = [f"Local time: {describe_now(now)}" + (f" (time zone {tz})" if tz else "") + "."]
    try:
        offset = ntp_time() - time.time()
        if abs(offset) < 2:
            parts.append(f"Checked against the internet time server {NTP_SERVER}: "
                         f"the clock is correct (within {abs(offset):.1f} s).")
        else:
            parts.append(f"The internet time server {NTP_SERVER} says the clock is off by "
                         f"{offset:+.0f} seconds; the real time is "
                         f"{describe_now(datetime.fromtimestamp(time.time() + offset).astimezone())}.")
    except Exception as e:
        synced = _timedatectl("NTPSynchronized")
        parts.append(f"Couldn't reach the time server ({type(e).__name__}). "
                     + ("The system says its clock is synchronised." if synced == "yes" else
                        "The system says its clock is NOT synchronised, so it may be wrong."
                        if synced == "no" else ""))
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

def _location() -> dict | None:
    loc = {"type": "approximate"}
    for key, env in (("city", "CADE_CITY"), ("region", "CADE_REGION"),
                     ("country", "CADE_COUNTRY")):
        if os.environ.get(env):
            loc[key] = os.environ[env]
    tz = timezone_name()
    if tz and "/" in tz:
        loc["timezone"] = tz
    return loc if len(loc) > 1 else None


def _output_text(resp) -> str:
    text = getattr(resp, "output_text", None)
    if text:
        return text
    data = resp if isinstance(resp, dict) else resp.model_dump()
    out = []
    for item in data.get("output", []) or []:
        for c in item.get("content", []) or []:
            if c.get("type") in ("output_text", "text") and c.get("text"):
                out.append(c["text"])
    return "\n".join(out)


def web_search(query: str) -> str:
    """Search the web and return a short, speakable summary of what was found."""
    import ai_backend
    model = os.environ.get("CADE_SEARCH_MODEL", ai_backend.CHAT_MODEL)
    tool = {"type": "web_search", "search_context_size": "low"}
    loc = _location()
    if loc:
        tool["user_location"] = loc
    instructions = (
        f"Today is {describe_now()}. Search the web to answer the question. "
        "Reply in under 120 words of plain text for a voice assistant to read out: "
        "the key facts, with dates where they matter, and say when something is "
        "uncertain or the sources disagree. No markdown, no links or URLs; you may "
        "name a source in words (e.g. 'according to the BBC')."
    )
    body = {"model": model, "tools": [tool], "instructions": instructions,
            "input": query, "tool_choice": "auto"}
    efforts = [ai_backend.REASONING_EFFORT, "low"] if ai_backend.REASONING_EFFORT else [None]
    client = ai_backend.client.with_options(timeout=SEARCH_TIMEOUT_S, max_retries=1)
    last_err = None
    for effort in dict.fromkeys(efforts):          # unique, in order
        if effort in _REJECTED_EFFORTS and effort != efforts[-1]:
            continue
        kw = dict(body)
        if effort and str(model).startswith(("gpt-5", "o")):
            kw["reasoning"] = {"effort": effort}
        try:
            t0 = time.time()
            if hasattr(client, "responses"):
                resp = client.responses.create(**kw)
            else:                                   # older openai package
                import httpx
                resp = client.post("/responses", body=kw, cast_to=httpx.Response).json()
            text = _output_text(resp).strip()
            print(f"[search] {query!r} answered in {time.time() - t0:.1f}s")
            return text or "The search returned nothing useful."
        except Exception as e:
            last_err = e
            if getattr(e, "status_code", None) == 400 and "reasoning" in str(e).lower():
                print(f"[search] {model} rejected reasoning={effort}; retrying.")
                _REJECTED_EFFORTS.add(effort)
                continue
            break
    raise RuntimeError(f"web search failed: {last_err}")


if __name__ == "__main__":
    # Quick check on the Pi:  venv/bin/python online_tools.py "latest news"
    import sys
    print(check_time())
    if len(sys.argv) > 1:
        print(web_search(" ".join(sys.argv[1:])))
