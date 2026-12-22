# vision_backend.py
#
# The webcam stays open the whole time Cade runs:
#  - Opening/closing the camera disturbed the webcam's built-in mic (same USB
#    device), which threw off echo cancellation and caused false interruptions.
#  - The first frame after opening is usually dark/blurry (auto-exposure and
#    focus haven't settled). Keeping the camera running means every snapshot
#    is a fresh, settled frame.
#
# Every snapshot is saved to camera_snapshots/ (latest.jpg + the last few)
# so you can check what Cade actually saw.

import base64
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from openai import OpenAI

client = OpenAI()  # uses OPENAI_API_KEY from env

# Adjust if your webcam is not /dev/video0
CAMERA_INDEX = 0

# If snapshots come out upside down or sideways, set this to 90, 180 or 270.
CAMERA_ROTATION = 0

SNAPSHOT_DIR = Path(__file__).resolve().parent / "camera_snapshots"
KEEP_SNAPSHOTS = 20

_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class _Camera:
    """Keeps the webcam open and its frames fresh in a background thread."""

    def __init__(self, index: int):
        self.index = index
        self.cap = None
        self.lock = threading.Lock()
        self.thread = None
        self.ready = threading.Event()

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _open(self) -> bool:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Let auto-exposure / white balance / focus settle (~1 s)
        for _ in range(30):
            cap.grab()
        with self.lock:
            self.cap = cap
        self.ready.set()
        print("[vision] Camera open and settled.")
        return True

    def _run(self) -> None:
        while True:
            if self.cap is None and not self._open():
                print(f"[vision] Cannot open camera {self.index}; retrying in 5 s.")
                time.sleep(5)
                continue
            with self.lock:
                ok = self.cap.grab()   # cheap: dequeues a frame without decoding
            if not ok:
                print("[vision] Camera read failed; reopening.")
                with self.lock:
                    self.cap.release()
                    self.cap = None
                self.ready.clear()
                time.sleep(1)
                continue
            time.sleep(0.03)

    def frame(self, timeout: float = 5.0):
        self.start()
        if not self.ready.wait(timeout):
            raise RuntimeError(f"Camera {self.index} is not available")
        with self.lock:
            self.cap.grab()                  # make sure it's the newest frame
            ok, frame = self.cap.retrieve()
        if not ok or frame is None:
            raise RuntimeError("Failed to grab frame from camera")
        return frame


    def peek(self, timeout: float = 0.2):
        """
        The newest frame the background loop grabbed, or None if the camera
        isn't ready or is busy. Never blocks for long (used by face tracking).
        """
        if self.cap is None or not self.ready.is_set():
            return None
        if not self.lock.acquire(timeout=timeout):
            return None
        try:
            if self.cap is None:
                return None
            ok, frame = self.cap.retrieve()
        finally:
            self.lock.release()
        return frame if ok else None


_camera = _Camera(CAMERA_INDEX)


def start_camera() -> None:
    """Open the camera now (call at startup, before conversations begin)."""
    _camera.start()


def peek_frame():
    """Latest camera frame (rotated like snapshots), or None. Non-blocking."""
    frame = _camera.peek()
    if frame is not None and CAMERA_ROTATION in _ROTATIONS:
        frame = cv2.rotate(frame, _ROTATIONS[CAMERA_ROTATION])
    return frame


def _save_snapshot(frame) -> Path:
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = SNAPSHOT_DIR / f"{stamp}.jpg"
    cv2.imwrite(str(path), frame)
    cv2.imwrite(str(SNAPSHOT_DIR / "latest.jpg"), frame)
    # Keep only the most recent snapshots
    old = sorted(p for p in SNAPSHOT_DIR.glob("2*.jpg"))[:-KEEP_SNAPSHOTS]
    for p in old:
        p.unlink(missing_ok=True)
    return path


def capture_frame(device_index: int = CAMERA_INDEX) -> Path:
    """
    Grab a fresh frame from the (already running) webcam, save it to
    camera_snapshots/, and return its path.
    """
    frame = _camera.frame()
    if CAMERA_ROTATION in _ROTATIONS:
        frame = cv2.rotate(frame, _ROTATIONS[CAMERA_ROTATION])
    path = _save_snapshot(frame)
    print(f"[vision] Snapshot saved: {path} (also camera_snapshots/latest.jpg)")
    return path


def describe_scene(device_index: int = CAMERA_INDEX, on_capture=None) -> str:
    """
    Capture a frame from the camera and ask a vision-capable model
    to describe it in 1-2 sentences. `on_capture` (optional) is called the
    moment the photo is taken, e.g. to flash the eye like a shutter.
    """
    img_path = capture_frame(device_index)
    if on_capture:
        try:
            on_capture()
        except Exception as e:
            print(f"[vision] on_capture failed: {e}")

    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    import ai_backend
    resp = ai_backend.chat_create(
        model=ai_backend.VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are the vision module for a small droid named Cade. "
                            "In 1-2 short sentences, describe what you see in this image. "
                            "Focus on people, their rough position, what they are holding, "
                            "and big obvious objects. If something is too blurry or dark to "
                            "identify, say so instead of guessing. "
                            "Do not mention that you are an AI or that you are describing an image."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
    )

    # In the new OpenAI client, message content is a list of parts.
    content = resp.choices[0].message.content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict)]
        description = " ".join(parts).strip()
    else:
        description = str(content).strip()

    return description


PERSON_PROMPT = (
    "You are the vision module for a small droid named Cade, who is saving a note "
    "about a friend's appearance so he can describe or recognise them later. "
    "Look at this photo of one person and answer in exactly two lines:\n"
    "Looks: <one short sentence, under 25 words, about lasting features a friend "
    "would mention: hair colour, length and style, facial hair, glasses, and any "
    "very distinctive visible feature>\n"
    "Wearing: <a few words about what they're wearing right now>\n"
    "Describe only what is plainly visible, kindly and neutrally. Do not guess "
    "ethnicity, religion, health, age beyond 'child/teen/adult/older adult', or "
    "anything else that isn't visible, and don't comment on attractiveness or "
    "body size. If the photo is too dark or blurry, write 'Looks: unclear'."
)


def describe_person(jpeg: bytes) -> dict:
    """
    Short appearance note for one person from a head-and-shoulders photo.
    Returns {"looks": str, "wearing": str} ("" for anything not given).
    """
    import ai_backend
    b64 = base64.b64encode(jpeg).decode("utf-8")
    resp = ai_backend.chat_create(
        model=ai_backend.VISION_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": PERSON_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}",
                                                "detail": "low"}},
        ]}],
    )
    text = resp.choices[0].message.content or ""
    if isinstance(text, list):
        text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
    out = {"looks": "", "wearing": ""}
    for line in str(text).splitlines():
        key, _, val = line.partition(":")
        key = key.strip().lower()
        if key in out and val.strip():
            out[key] = val.strip()
    if out["looks"].lower().startswith("unclear"):
        out["looks"] = ""
    return out
