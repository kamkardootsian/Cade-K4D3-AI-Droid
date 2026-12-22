# people.py
#
# Who Cade knows, and who is talking to him.
#
# Each person is a small file in people/ (git-ignored, never uploaded):
#     people/sean.json   {"name": "Sean", "face": [[128 numbers], ...], "voice": [], ...}
# The face entries are "face fingerprints" from face_tracker.py (SFace), from
# a few angles and lighting conditions. No photos are stored. "voice" is the
# slot for voice fingerprints (step 2: voice recognition).
#
# For each utterance, identify_window() looks at the fingerprints the face
# tracker took while the person spoke, and resolve_speaker() combines that
# with voice (when it exists) into one answer: who spoke, and how sure.
#
# Settings: [people] in addressee.toml.
#
# Command line (stop the service first for "watch", "add" and "describe": they need the camera):
#     python people.py list
#     python people.py rename OLD NEW
#     python people.py forget NAME      (also deletes what Cade remembers about them)
#     python people.py add NAME         save the face in front of the camera
#     python people.py describe NAME    update their appearance note (they face the camera)
#     python people.py watch            live: who does the camera see?

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

import addressee

ROOT = Path(__file__).resolve().parent


def _cfg(cfg: dict = None) -> dict:
    return (cfg or addressee.CFG)["people"]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "person"


# ---------------------------------------------------------------------------
# The people files
# ---------------------------------------------------------------------------

class PeopleDB:
    def __init__(self, cfg: dict = None, folder: Path = None):
        self.cfg = _cfg(cfg)
        folder = folder or Path(self.cfg.get("dir", "people"))
        self.dir = folder if folder.is_absolute() else ROOT / folder
        self.lock = threading.RLock()
        self.people: dict = {}          # id -> record (dict)
        self._faces: dict = {}          # id -> np.ndarray (n, 128)
        self._last_save: dict = {}
        self.load()

    # -- files --
    def load(self) -> None:
        with self.lock:
            self.people.clear()
            self._faces.clear()
            if not self.dir.exists():
                return
            for p in sorted(self.dir.glob("*.json")):
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    rec.setdefault("id", p.stem)
                    rec.setdefault("face", [])
                    rec.setdefault("voice", [])
                    self.people[rec["id"]] = rec
                    self._index(rec["id"])
                except Exception as e:
                    print(f"[people] Couldn't read {p.name}: {e}")

    def _index(self, pid: str) -> None:
        faces = self.people[pid].get("face") or []
        self._faces[pid] = (np.array([_unit(f) for f in faces], dtype=np.float32)
                            if faces else np.zeros((0, 128), np.float32))

    def save(self, pid: str) -> None:
        with self.lock:
            rec = self.people[pid]
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / f"{pid}.json.tmp"
            tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
            tmp.replace(self.dir / f"{pid}.json")
            self._last_save[pid] = time.time()

    # -- lookups --
    def by_name(self, name: str) -> Optional[dict]:
        n = (name or "").strip().lower()
        with self.lock:
            for rec in self.people.values():
                if rec.get("name", "").lower() == n or rec["id"] == _slug(n):
                    return rec
        return None

    def name(self, pid: str) -> str:
        rec = self.people.get(pid)
        return rec.get("name", pid) if rec else pid

    def ids(self) -> set:
        with self.lock:
            return set(self.people)

    def score(self, emb, pid: str) -> float:
        """How much `emb` looks like this person: mean of the 3 best matches."""
        faces = self._faces.get(pid)
        if faces is None or not len(faces):
            return -1.0
        sims = np.sort(faces @ _unit(emb))[::-1]
        return float(np.mean(sims[:3]))

    def match(self, emb):
        """(best person id or None, best score, runner-up score)."""
        best, s1, s2 = None, -1.0, -1.0
        with self.lock:
            for pid in self.people:
                s = self.score(emb, pid)
                if s > s1:
                    best, s1, s2 = pid, s, s1
                elif s > s2:
                    s2 = s
        return best, s1, s2

    # -- changes --
    def create(self, name: str, embs) -> dict:
        with self.lock:
            base = pid = _slug(name)
            n = 2
            while pid in self.people:
                pid, n = f"{base}_{n}", n + 1
            now = datetime.now().isoformat(timespec="seconds")
            rec = {"id": pid, "name": name.strip(), "created": now, "last_seen": now,
                   "face": [], "voice": []}
            self.people[pid] = rec
            self._index(pid)
            embs = list(embs)
            self.add_faces(pid, embs[:1], force=True)
            self.add_faces(pid, embs[1:])      # only the ones that look different
            self.save(pid)
            return rec

    def add_faces(self, pid: str, embs, force: bool = False) -> int:
        """
        Add face fingerprints that are new-looking (another angle or light).
        When full, drop the most redundant one. Returns how many were added.
        """
        max_n = int(self.cfg.get("max_samples", 20))
        added = 0
        with self.lock:
            rec = self.people[pid]
            for e in embs:
                e = _unit(e)
                faces = self._faces[pid]
                if len(faces) and not force and float(np.max(faces @ e)) > 0.85:
                    continue            # nearly identical to one we have
                rec["face"].append([round(float(x), 5) for x in e])
                if len(rec["face"]) > max_n:
                    arr = np.array([_unit(f) for f in rec["face"]])
                    sim = arr @ arr.T
                    np.fill_diagonal(sim, -1)
                    rec["face"].pop(int(np.argmax(sim.max(axis=1))))
                self._index(pid)
                added += 1
        return added

    def seen(self, pid: str) -> None:
        with self.lock:
            if pid in self.people:
                self.people[pid]["last_seen"] = datetime.now().isoformat(timespec="seconds")

    def learn(self, pid: str, embs) -> None:
        """Quietly add new angles of someone recognised with high confidence."""
        if not embs or pid not in self.people:
            return
        if self.add_faces(pid, embs):
            if time.time() - self._last_save.get(pid, 0) > 30:
                self.seen(pid)
                self.save(pid)
                print(f"[people] Learned a new look for {self.name(pid)} "
                      f"({len(self.people[pid]['face'])} samples).")

    def rename(self, pid: str, new_name: str) -> None:
        with self.lock:
            self.people[pid]["name"] = new_name.strip()
            self.save(pid)

    def forget(self, pid: str) -> bool:
        with self.lock:
            if pid not in self.people:
                return False
            self.people.pop(pid)
            self._faces.pop(pid, None)
            (self.dir / f"{pid}.json").unlink(missing_ok=True)
            return True


# ---------------------------------------------------------------------------
# Who was in front of the camera during an utterance?
# ---------------------------------------------------------------------------

def identify_window(observations: list, db: PeopleDB, cfg: dict = None) -> dict:
    """
    observations: [(time, [Face, ...]), ...] from FaceTracker.observations().
    Returns:
        facing_faces  most faces turned toward the camera in any one frame
        people        known people seen: [{"id","name","score","frames","cx"}]
        unknown       biggest group of unrecognised faces: {"frames","embs","w","cx"}
                      (or None)
    """
    c = _cfg(cfg)
    match_t = float(c.get("match_threshold", 0.40))
    facing_faces = 0
    groups: dict = {}          # pid -> list of (emb, Face)
    unknown: list = []         # list of clusters: {"mean", "items"}
    for _, faces in observations:
        toward = [f for f in faces if f.facing]
        facing_faces = max(facing_faces, len(toward))
        for f in toward:
            if f.emb is None:
                continue
            pid, s, _ = db.match(f.emb)
            if pid is not None and s >= match_t:
                groups.setdefault(pid, []).append(f)
                continue
            for cl in unknown:                   # same stranger as before?
                if float(cl["mean"] @ f.emb) >= match_t:
                    cl["items"].append(f)
                    cl["mean"] = _unit(np.mean([x.emb for x in cl["items"]], axis=0))
                    break
            else:
                unknown.append({"mean": f.emb, "items": [f]})
    people = []
    for pid, items in groups.items():
        mean = _unit(np.mean([f.emb for f in items], axis=0))
        people.append({"id": pid, "name": db.name(pid), "score": round(db.score(mean, pid), 3),
                       "frames": len(items), "embs": [f.emb for f in items],
                       "cx": round(float(np.mean([f.cx for f in items])), 3)})
    people.sort(key=lambda p: -p["frames"] * p["score"])
    unk = None
    if unknown:
        cl = max(unknown, key=lambda c_: len(c_["items"]))
        unk = {"frames": len(cl["items"]), "embs": [f.emb for f in cl["items"]],
               "w": max(f.w for f in cl["items"]),
               "cx": round(float(np.mean([f.cx for f in cl["items"]])), 3)}
    return {"facing_faces": facing_faces, "people": people, "unknown": unk}


# ---------------------------------------------------------------------------
# Face + voice -> who spoke
# ---------------------------------------------------------------------------

class SpeakerState:
    """Remembers what was recently asked, so Cade doesn't nag."""

    def __init__(self):
        self.asked_unknown: list = []      # [(mean fingerprint, time)]
        self.disagreements: dict = {}      # (face id, voice id) -> time

    def recently_asked(self, embs, cfg: dict = None) -> bool:
        c = _cfg(cfg)
        cool = float(c.get("ask_cooldown_s", 600))
        now = time.time()
        self.asked_unknown = [(e, t) for e, t in self.asked_unknown if now - t < cool]
        if not embs:
            return False
        m = _unit(np.mean(embs, axis=0))
        return any(float(e @ m) >= float(c.get("match_threshold", 0.40))
                   for e, _ in self.asked_unknown)

    def mark_asked(self, embs) -> None:
        if embs:
            self.asked_unknown.append((_unit(np.mean(embs, axis=0)), time.time()))


def resolve_speaker(face: Optional[dict], voice: Optional[dict] = None,
                    cfg: dict = None, state: SpeakerState = None) -> dict:
    """
    face:  identify_window() result, or None (camera off / no recognition)
    voice: {"id", "name", "score"} from voice recognition (step 2), or None

    Returns {"name", "id", "confidence": high|medium|low|none,
             "source": face|voice|face+voice|None, "unknown_face": bool,
             "ambiguous": [names], "note": str or None, "ask_who": bool,
             "score": face score or None}
    """
    c = _cfg(cfg)
    conf_t = float(c.get("confident_threshold", 0.50))
    very_t = float(c.get("very_confident", 0.65))
    v_match = float(c.get("voice_match_threshold", 0.5))
    v_conf = float(c.get("voice_confident_threshold", 0.6))
    v_very = float(c.get("voice_very_confident", 0.75))
    out = {"name": None, "id": None, "confidence": "none", "source": None,
           "unknown_face": False, "ambiguous": [], "note": None, "ask_who": False,
           "score": None}
    v = voice if (voice and voice.get("id") and voice.get("score", 0) >= v_match) else None

    def from_voice(conf=None):
        out.update(name=v["name"], id=v["id"], source="voice",
                   confidence=conf or ("high" if v["score"] >= v_conf else "medium"))

    n = (face or {}).get("facing_faces", 0)
    out["faces"] = n
    known = (face or {}).get("people", [])
    unk = (face or {}).get("unknown")
    unk_frames = unk["frames"] if unk else 0

    if n == 0 or (not known and not unk):
        if v:
            from_voice()
        return out

    if n == 1:
        top = known[0] if known else None
        if top and top["frames"] >= unk_frames:
            out.update(name=top["name"], id=top["id"], source="face", score=top["score"],
                       confidence="high" if top["score"] >= conf_t else "medium")
            if v and v["id"] == top["id"]:
                out.update(source="face+voice", confidence="high")
            elif v and v["score"] >= v_very and top["score"] >= very_t:
                key = (top["id"], v["id"])
                cool = float(c.get("disagree_cooldown_s", 300))
                last = state.disagreements.get(key, 0) if state else 0
                if time.time() - last > cool:
                    if state:
                        state.disagreements[key] = time.time()
                    out["ask_who"] = True
                    out["note"] = (f"That sounded like {v['name']}'s voice, but the only "
                                   f"face in view is {top['name']}'s. Ask who was speaking.")
        else:
            out["unknown_face"] = True
            if v and v["score"] >= v_conf:
                from_voice("medium")
                out["note"] = (f"The voice sounded like {v['name']}, but the face in view "
                               "isn't one you know.")
        return out

    # Several people facing the camera
    names = [p["name"] for p in known]
    if v and any(p["id"] == v["id"] for p in known):
        p = next(p for p in known if p["id"] == v["id"])
        out.update(name=p["name"], id=p["id"], source="face+voice", confidence="high",
                   score=p["score"])
        return out
    out["ambiguous"] = names + (["someone you don't know"] if unk else [])
    if v:
        from_voice("medium")
    return out


def describe(speaker: dict) -> str:
    """One line for the model's host note."""
    if speaker is None:
        return "- Speaker: unknown (face recognition is off)."
    name, conf, src = speaker.get("name"), speaker.get("confidence"), speaker.get("source")
    how = {"face": "by face", "voice": "by voice", "face+voice": "by face and voice"}.get(src, "")
    if speaker.get("ambiguous") and not (name and src == "face+voice"):
        line = ("- Speaker: unclear. Facing you: " + ", ".join(speaker["ambiguous"]) + "."
                + (f" The voice sounded like {name}." if name else ""))
    elif name:
        sure = {"high": "confident", "medium": "fairly sure", "low": "not sure"}.get(conf, "")
        line = f"- Speaker: {name} (recognised {how}, {sure})."
    elif speaker.get("unknown_face"):
        line = "- Speaker: a face you don't recognise (not one of the people you know)."
    elif speaker.get("faces"):
        line = ("- Speaker: someone is facing you, but their face wasn't clear enough to "
                "recognise.")
    else:
        line = "- Speaker: not visible."
    if speaker.get("note"):
        line += "\n- " + speaker["note"]
    return line


def tag(speaker: Optional[dict]) -> str:
    """Short label put in front of what they said: [Sean], [unfamiliar person]..."""
    if not speaker:
        return ""
    if speaker.get("ambiguous") and speaker.get("source") != "face+voice":
        return "[" + " or ".join(speaker["ambiguous"][:3]) + "?]"
    if speaker.get("name"):
        return f"[{speaker['name']}{'' if speaker.get('confidence') == 'high' else '?'}]"
    if speaker.get("unknown_face"):
        return "[unfamiliar person]"
    if speaker.get("faces"):
        return ""                    # a face, but too blurry to say: no tag
    return "[unseen speaker]"


# ---------------------------------------------------------------------------
# Shared state: the database, the tracker, and who is talking right now
# ---------------------------------------------------------------------------

_DB: Optional[PeopleDB] = None
TRACKER = None              # set by cade_brain at startup
CURRENT = {"speaker": None, "embs": [], "t": 0.0}   # set before each model turn


def db() -> PeopleDB:
    global _DB
    if _DB is None:
        _DB = PeopleDB()
    return _DB


def enabled() -> bool:
    return bool(_cfg().get("enabled", True)) and TRACKER is not None \
        and getattr(TRACKER, "recognizer", None) is not None


def set_current(speaker: Optional[dict], embs=None) -> None:
    CURRENT.update(speaker=speaker, embs=list(embs or []), t=time.time())


def current_speaker_id(min_conf: str = "medium") -> Optional[str]:
    sp = CURRENT.get("speaker")
    if not sp or time.time() - CURRENT.get("t", 0) > 120:
        return None
    order = {"none": 0, "low": 1, "medium": 2, "high": 3}
    if sp.get("id") and order.get(sp.get("confidence"), 0) >= order[min_conf]:
        return sp["id"]
    return None


def identify_now() -> Optional[dict]:
    """One-off look (classic mode): who is facing the camera right now?"""
    if not enabled():
        return None
    caps = TRACKER.capture(0.7, max_frames=3)
    if not caps:
        return resolve_speaker({"facing_faces": 0, "people": [], "unknown": None})
    face = identify_window([(t, [f]) for t, f in caps], db())
    sp = resolve_speaker(face)
    embs = (face["people"][0]["embs"] if sp.get("id") and face["people"]
            else (face["unknown"] or {}).get("embs", []))
    set_current(sp, embs)
    if sp.get("id") and sp.get("confidence") == "high":
        describe_in_background(sp["id"])
    return sp


# ---------------------------------------------------------------------------
# What people look like (a short written note, so Cade can describe them)
# ---------------------------------------------------------------------------
#
# Face fingerprints can't be turned back into a description, so when someone
# is clearly in front of the camera, a head-and-shoulders crop (never the
# whole room, never saved) goes to the vision model for a one-line note:
#     "appearance": {"looks": "...", "wearing": "...", "updated": "2026-12-22"}
# Taken after an introduction, when asked (DESCRIBE_PERSON), and refreshed
# every describe_refresh_days when someone is recognised. describe_people =
# false in addressee.toml turns this off.

_describing: set = set()
_describe_tried: dict = {}      # pid -> time of last attempt


def appearance_text(pid: str, with_wearing: bool = True) -> str:
    rec = db().people.get(pid)
    ap = (rec or {}).get("appearance") or {}
    if not ap.get("looks"):
        return ""
    text = ap["looks"].rstrip(". ")
    if with_wearing and ap.get("wearing"):
        when = ""
        try:
            d = datetime.fromisoformat(ap["updated"]).date()
            when = " today" if d == datetime.now().date() else f" on {d.strftime('%d %b')}"
        except Exception:
            pass
        text += f"; last seen{when} wearing {ap['wearing'].rstrip('. ')}"
    return text + "."


def describe_now(pid: str) -> Optional[str]:
    """
    Look at the person in front of the camera and, if it is `pid`, save a
    fresh appearance note. Returns the note, or None.
    """
    c = _cfg()
    if not c.get("describe_people", True) or not enabled():
        return None
    d = db()
    if pid not in d.people:
        return None
    jpeg, face = TRACKER.capture_crop(1.0, 3)
    if not jpeg or face is None:
        print(f"[people] Couldn't see {d.name(pid)} clearly enough to describe them.")
        return None
    if d.score(face.emb, pid) < float(c.get("match_threshold", 0.40)):
        print(f"[people] The face in front of me isn't {d.name(pid)}'s; not describing.")
        return None
    import vision_backend
    note = vision_backend.describe_person(jpeg)
    if not note.get("looks"):
        print(f"[people] The picture of {d.name(pid)} was too unclear to describe.")
        return None
    with d.lock:
        rec = d.people.get(pid)
        if not rec:
            return None
        rec["appearance"] = {"looks": note["looks"], "wearing": note.get("wearing", ""),
                             "updated": datetime.now().isoformat(timespec="seconds")}
        d.save(pid)
    print(f"[people] Described {d.name(pid)}: {note['looks']} (wearing {note.get('wearing')})")
    return appearance_text(pid)


def describe_in_background(pid: str, force: bool = False) -> None:
    """describe_now() on a thread, if their note is missing or old (or force)."""
    c = _cfg()
    if not pid or not c.get("describe_people", True) or not enabled():
        return
    rec = db().people.get(pid)
    if not rec or pid in _describing:
        return
    if not force:
        ap = rec.get("appearance") or {}
        try:
            age_days = (datetime.now() - datetime.fromisoformat(ap["updated"])).days
        except Exception:
            age_days = None
        if ap.get("looks") and age_days is not None and \
                age_days < float(c.get("describe_refresh_days", 30)):
            return
        if time.time() - _describe_tried.get(pid, 0) < 3600:
            return                   # tried within the hour (e.g. too dark)
    _describe_tried[pid] = time.time()
    _describing.add(pid)

    def go():
        try:
            describe_now(pid)
        except Exception as e:
            print(f"[people] Couldn't describe {db().name(pid)}: {e}")
        finally:
            _describing.discard(pid)
    threading.Thread(target=go, daemon=True).start()


def introduce(name: str, describe: bool = True) -> str:
    """
    Save the face of whoever is talking under `name` (INTRODUCE action).
    Returns a sentence describing what happened, for the model.
    """
    name = re.sub(r"\s+", " ", (name or "")).strip(" .!?,")
    if not name or len(name) > 40:
        return "No usable name was given, so nothing was saved."
    if not enabled():
        return "Face recognition isn't available, so I couldn't save their face."
    embs = CURRENT.get("embs") if time.time() - CURRENT.get("t", 0) < 60 else []
    fresh = [f.emb for _, f in TRACKER.capture(1.0, max_frames=4)]
    embs = list(embs or []) + fresh
    if not embs:
        return ("I couldn't see a face clearly (they need to face the camera), so "
                "nothing was saved. They can try again while looking at me.")
    d = db()
    mean = _unit(np.mean(embs, axis=0))
    match_t = float(_cfg().get("match_threshold", 0.40))
    pid, s, _ = d.match(mean)
    existing = d.by_name(name)
    if existing:
        if d.score(mean, existing["id"]) >= 0.30:
            n = d.add_faces(existing["id"], embs)
            d.seen(existing["id"])
            d.save(existing["id"])
            set_current({"name": existing["name"], "id": existing["id"], "confidence": "high",
                         "source": "face"}, embs)
            if describe:
                describe_in_background(existing["id"])
            return (f"Updated {existing['name']}'s face ({n} new samples); I'll recognise "
                    "them better now.")
        return (f"This face doesn't look like the {existing['name']} I already know, so I "
                "didn't save it. (Two people with the same name can be told apart by "
                "adding a surname or nickname.)")
    if pid is not None and s >= match_t:
        return (f"This face already looks like {d.name(pid)} to me (match {s:.2f}), so I "
                "didn't save it under a new name. If that's wrong, the person list can be "
                "fixed with people.py on the Pi.")
    rec = d.create(name, embs)
    set_current({"name": rec["name"], "id": rec["id"], "confidence": "high",
                 "source": "face"}, embs)
    print(f"[people] New person: {rec['name']} ({len(rec['face'])} face samples).")
    if describe:
        describe_in_background(rec["id"], force=True)   # note what they look like
    return f"Saved {rec['name']}'s face. I'll recognise them from now on."


def forget_person(name: str) -> tuple:
    """Delete someone's file. name '' or 'me' = whoever is talking. -> (id, message)"""
    d = db()
    n = (name or "").strip().lower()
    if n in ("", "me", "myself", "my face", "the speaker"):
        pid = current_speaker_id("high")
        if not pid:
            return None, "I'm not sure who is speaking, so I didn't delete anyone."
    else:
        rec = d.by_name(n)
        if not rec:
            return None, f"I don't have anyone called {name} saved."
        pid = rec["id"]
    who = d.name(pid)
    d.forget(pid)
    if CURRENT.get("speaker") and CURRENT["speaker"].get("id") == pid:
        set_current(None)
    print(f"[people] Forgot {who}.")
    return pid, f"Deleted {who}'s face file."


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _main(argv) -> None:
    d = db()
    cmd = argv[0] if argv else "list"
    if cmd == "list":
        if not d.people:
            print(f"Nobody saved yet ({d.dir}).")
        for rec in sorted(d.people.values(), key=lambda r: r.get("name", "")):
            print(f"  {rec['name']:<20} id={rec['id']:<15} face samples={len(rec['face']):<3} "
                  f"voice samples={len(rec.get('voice', [])):<3} last seen {rec.get('last_seen', '?')}")
            looks = appearance_text(rec["id"])
            print(f"  {'':<20} {looks or '(no description yet)'}")
    elif cmd == "rename" and len(argv) >= 3:
        rec = d.by_name(argv[1])
        if not rec:
            raise SystemExit(f"No one called {argv[1]}.")
        d.rename(rec["id"], " ".join(argv[2:]))
        print(f"Renamed to {' '.join(argv[2:])}.")
    elif cmd == "forget" and len(argv) >= 2:
        rec = d.by_name(" ".join(argv[1:]))
        if not rec:
            raise SystemExit(f"No one called {' '.join(argv[1:])}.")
        d.forget(rec["id"])
        msg = f"Deleted {rec['name']}'s face file."
        try:
            import ai_backend
            n = ai_backend.forget_person_facts(rec["id"])
            if n:
                msg += f" Also deleted {n} memory item(s) about them."
        except Exception as e:
            msg += f" (Couldn't check memory/long_term.json: {e})"
        print(msg)
    elif cmd in ("watch", "add", "describe"):
        global TRACKER
        import vision_backend
        from face_tracker import FaceTracker
        vision_backend.start_camera()
        TRACKER = FaceTracker()
        if not enabled():
            raise SystemExit("Face recognition isn't available.")
        if cmd in ("add", "describe"):
            if len(argv) < 2:
                raise SystemExit(f"usage: python people.py {cmd} NAME")
            name = " ".join(argv[1:])
            print("Look at the camera...")
            time.sleep(1.0)
            if cmd == "add":
                print(introduce(name, describe=False))
            rec = d.by_name(name)
            if rec and _cfg().get("describe_people", True):
                print(describe_now(rec["id"]) or "No description saved.")
            elif not rec:
                print(f"No one called {name}.")
            return
        TRACKER.resume()
        print("Watching (Ctrl+C to stop)...")
        try:
            while True:
                time.sleep(1.5)
                now = time.time()
                face = identify_window(TRACKER.observations(now - 1.5, now, pad=0), d)
                people = ", ".join(f"{p['name']} {p['score']:.2f}" for p in face["people"])
                unk = face["unknown"]
                print(f"facing: {face['facing_faces']}  known: {people or '-'}  "
                      f"unknown: {unk['frames'] if unk else 0}  -> {describe(resolve_speaker(face))}")
        except KeyboardInterrupt:
            pass
    else:
        print("usage: python people.py list | add NAME | describe NAME | rename OLD NEW | "
              "forget NAME | watch")


if __name__ == "__main__":
    import sys
    _main(sys.argv[1:])
