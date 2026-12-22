# face_tracker.py
#
# Lightweight "is somebody looking at me?" for interactive mode.
#
# A few times a second it takes the newest webcam frame (the camera is already
# open for SEE), shrinks it to ~320 px wide and looks for faces:
#  - YuNet (OpenCV 4.8+; model in models/, MIT licence, ~230 KB). It also finds
#    the eyes and nose, so it can tell a face turned toward the camera from
#    one in profile: the nose sits roughly midway between the eyes only when
#    someone faces you.
#  - Fallback for older OpenCV: the frontal-face Haar cascade (only finds faces
#    that are turned toward the camera anyway).
# Either is a few milliseconds per check on a Pi 5.
#
# Face recognition (people.py decides who it is): for faces turned toward the
# camera, a couple of times a second, SFace (OpenCV, models/, Apache 2.0,
# ~10 MB) turns the face into 128 numbers, a "face fingerprint". Same person
# -> similar numbers. Only those numbers are kept, in memory; no pictures.
#
# The main loop asks summary(t_start, t_end) for the time someone was speaking:
# how many checks ran, what share of them saw a face, and where it was.
#
# Settings live in addressee.toml under [face].

import threading
import time
from collections import deque, namedtuple
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:          # OpenCV missing: tracking just stays off
    cv2 = None

import addressee


YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = Path(__file__).resolve().parent / "models" / "face_recognition_sface_2021dec_int8.onnx"

# One face in one frame. cx, cy, w: centre and width as 0..1 fractions of
# the picture. facing: turned toward the camera. emb: face fingerprint
# (unit-length numpy vector) or None if not computed for this frame.
Face = namedtuple("Face", "cx cy w facing emb")


def _find_cascade():
    name = "haarcascade_frontalface_default.xml"
    dirs = []
    if cv2 is not None:
        data = getattr(cv2, "data", None)
        if data is not None and getattr(data, "haarcascades", None):
            dirs.append(Path(data.haarcascades))
    dirs += [Path("/usr/share/opencv4/haarcascades"),
             Path("/usr/share/opencv/haarcascades"),
             Path("/usr/local/share/opencv4/haarcascades")]
    for d in dirs:
        p = d / name
        if p.exists():
            return p
    return None


class FaceTracker:
    def __init__(self, cfg: dict = None, get_frame=None):
        self.cfg = (cfg or addressee.CFG)["face"]
        self.get_frame = get_frame
        self.fps = max(0.5, float(self.cfg.get("fps", 4)))
        self.width = int(self.cfg.get("detect_width", 320))
        self.min_w = float(self.cfg.get("min_face_width_frac", 0.07))
        self.ignore = [tuple(r) for r in self.cfg.get("ignore_regions", []) or []]
        # (time, faces) where faces = [(cx, cy, w)] with cx, cy, w as 0..1
        # fractions of the picture, biggest face first
        self.history = deque(maxlen=int(self.fps * 90) + 1)
        self.lock = threading.Lock()
        self.active = threading.Event()
        self.thread = None
        self.cascade = None
        self.yunet = None
        self.backend = None
        self.yaw_max = float(self.cfg.get("facing_yaw_max", 0.3))
        self.enabled = False
        self._errors = 0
        self.detect_lock = threading.Lock()   # the models aren't thread-safe
        pcfg = (cfg or addressee.CFG).get("people", {})
        self.recognizer = None
        self.recognize_every = 1.0 / max(0.2, float(pcfg.get("recognize_fps", 2)))
        self.min_recog_frac = float(pcfg.get("min_face_width_frac", 0.08))
        self._last_recog = 0.0
        self._want_people = bool(pcfg.get("enabled", True))

        if not self.cfg.get("enabled", True):
            print("[face] Face tracking turned off in addressee.toml.")
            return
        if cv2 is None:
            print("[face] OpenCV not available; face tracking off.")
            return
        if YUNET_MODEL.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 240),
                                                       0.7, 0.3, 20)
                self.backend = "yunet"
            except Exception as e:
                print(f"[face] YuNet face model didn't load ({e}); trying Haar.")
        if self.backend is None and hasattr(cv2, "CascadeClassifier"):
            path = _find_cascade()
            cascade = cv2.CascadeClassifier(str(path)) if path else None
            if cascade is not None and not cascade.empty():
                self.cascade = cascade
                self.backend = "haar"
        if self.backend is None:
            print("[face] No face detector available (needs OpenCV 4.8+, or the Haar "
                  "cascade from: sudo apt install opencv-data); face tracking off.")
            return
        if self.backend == "yunet" and self._want_people:
            if SFACE_MODEL.exists() and hasattr(cv2, "FaceRecognizerSF"):
                try:
                    self.recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL), "")
                except Exception as e:
                    print(f"[face] Face recognition model didn't load ({e}); "
                          "recognition off.")
            else:
                print("[face] Face recognition model missing; recognition off.")
        print(f"[face] Face tracking ready ({self.backend}"
              f"{', with recognition' if self.recognizer else ''}).")
        self.enabled = True
        if self.get_frame is None:
            import vision_backend
            self.get_frame = vision_backend.peek_frame

    # --- control -----------------------------------------------------------
    def resume(self) -> None:
        """Start checking (interactive mode). Cheap to call repeatedly."""
        if not self.enabled:
            return
        self.active.set()
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def pause(self) -> None:
        """Stop checking (standby / classic / frozen) to save CPU."""
        self.active.clear()
        with self.lock:
            self.history.clear()

    # --- detection ---------------------------------------------------------
    def detect(self, frame, recognize: bool = False) -> list:
        """
        Faces in one frame, biggest first, as Face tuples. With recognize=True
        (and the recognition model loaded) faces turned toward the camera and
        big enough also get a fingerprint.
        """
        with self.detect_lock:
            return self._detect(frame, recognize)

    def _detect(self, frame, recognize: bool) -> list:
        h, w = frame.shape[:2]
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        scale = self.width / float(w) if w > self.width else 1.0
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        sh, sw = small.shape[:2]
        min_px = max(10, int(sw * self.min_w))
        found = []
        if self.backend == "yunet":
            self.yunet.setInputSize((sw, sh))
            _, rows = self.yunet.detect(small)
            for r in (rows if rows is not None else []):
                x, y, bw, bh = r[0:4]
                if bw < min_px:
                    continue
                ex1, ex2, nose = r[4], r[6], r[8]
                lo, hi = min(ex1, ex2), max(ex1, ex2)
                # 0.5 = nose midway between the eyes = facing the camera
                pos = (nose - lo) / (hi - lo) if hi - lo > 1 else 0.0
                facing = abs(pos - 0.5) <= self.yaw_max
                found.append((x, y, bw, bh, facing, r))
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5,
                                                  minSize=(min_px, min_px))
            found = [(x, y, bw, bh, True, None) for (x, y, bw, bh) in (boxes if len(boxes) else [])]
        faces = []
        for (x, y, bw, bh, facing, row) in found:
            cx, cy, fw = (x + bw / 2) / sw, (y + bh / 2) / sh, bw / sw
            if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in self.ignore):
                continue
            emb = None
            if (recognize and facing and row is not None and self.recognizer is not None
                    and fw >= self.min_recog_frac):
                emb = self._embed(frame, row, scale)
            faces.append(Face(round(float(cx), 3), round(float(cy), 3), round(float(fw), 3),
                              bool(facing), emb))
        faces.sort(key=lambda f: -f.w)
        return faces

    def _embed(self, frame, row, scale: float):
        """Face fingerprint from the full-size frame (sharper than the small one)."""
        try:
            full = np.array(row, dtype=np.float32).copy()
            full[:14] /= scale
            crop = self.recognizer.alignCrop(frame, full)
            e = self.recognizer.feature(crop).flatten().astype(np.float32)
            n = float(np.linalg.norm(e))
            return e / n if n > 0 else None
        except Exception as ex:
            print(f"[face] Recognition failed: {ex}")
            return None

    def _run(self) -> None:
        period = 1.0 / self.fps
        while True:
            self.active.wait()
            t0 = time.time()
            try:
                frame = self.get_frame()
                if frame is not None:
                    recog = (self.recognizer is not None and
                             t0 - self._last_recog >= self.recognize_every)
                    if recog:
                        self._last_recog = t0
                    faces = self.detect(frame, recognize=recog)
                    with self.lock:
                        self.history.append((t0, faces))
                    self._errors = 0
            except Exception as e:
                self._errors += 1
                if self._errors in (1, 10, 100):
                    print(f"[face] Detection failed ({self._errors}x): {e}")
            time.sleep(max(0.02, period - (time.time() - t0)))

    # --- queries -----------------------------------------------------------
    def summary(self, t_start: float, t_end: float, pad: float = 0.4):
        """
        What the camera saw while someone spoke. None when tracking is off
        (no evidence either way), otherwise a dict for addressee.sig_face.
        """
        if not self.enabled or not self.active.is_set():
            return None
        with self.lock:
            obs = [(t, f) for t, f in self.history if t_start - pad <= t <= t_end + pad]
        if not obs:
            return {"frames": 0}
        # per frame: the biggest face turned toward us, else the biggest face
        picks = []
        facing_frames = 0
        for _, faces in obs:
            toward = [f for f in faces if f[3]]
            if toward:
                facing_frames += 1
            if toward or faces:
                picks.append((toward or faces)[0])
        center = None
        if picks:
            cx = sum(f[0] for f in picks) / len(picks)
            cy = sum(f[1] for f in picks) / len(picks)
            center = (round(cx * 2 - 1, 2), round(cy * 2 - 1, 2))   # -1..1
        return {"frames": len(obs), "facing_frac": facing_frames / len(obs),
                "any_face": bool(picks), "center": center,
                "faces": max(len(f) for _, f in obs)}

    def observations(self, t_start: float, t_end: float, pad: float = 0.4) -> list:
        """Raw (time, [Face, ...]) entries for a time window (for people.py)."""
        if not self.enabled or not self.active.is_set():
            return []
        with self.lock:
            return [(t, f) for t, f in self.history if t_start - pad <= t <= t_end + pad]

    def capture(self, seconds: float = 1.2, max_frames: int = 6) -> list:
        """
        Look right now (works even while tracking is paused, e.g. in classic
        mode): fingerprints of the biggest face turned toward the camera, one
        per frame, over about `seconds`. Returns [(time, Face), ...].
        """
        if not self.enabled or self.recognizer is None:
            return []
        out = []
        end = time.time() + seconds
        while time.time() < end and len(out) < max_frames:
            frame = self.get_frame()
            if frame is not None:
                faces = [f for f in self.detect(frame, recognize=True) if f.emb is not None]
                if faces:
                    out.append((time.time(), faces[0]))
            time.sleep(max(0.05, seconds / max_frames / 2))
        return out

    def capture_crop(self, seconds: float = 1.0, max_frames: int = 3):
        """
        Head-and-shoulders picture (JPEG bytes) of the biggest face turned
        toward the camera, and that face (with its fingerprint), from the
        best of a few frames. Only this crop is ever sent anywhere, never the
        whole room. -> (jpeg, Face) or (None, None)
        """
        if not self.enabled or self.recognizer is None:
            return None, None
        best = None
        end = time.time() + seconds
        n = 0
        while time.time() < end and n < max_frames:
            frame = self.get_frame()
            if frame is not None:
                faces = [f for f in self.detect(frame, recognize=True) if f.emb is not None]
                if faces:
                    n += 1
                    if best is None or faces[0].w > best[1].w:
                        best = (frame, faces[0])
            time.sleep(0.1)
        if best is None:
            return None, None
        frame, f = best
        h, w = frame.shape[:2]
        fw, cx, cy = f.w * w, f.cx * w, f.cy * h
        x0, x1 = int(max(0, cx - 1.6 * fw)), int(min(w, cx + 1.6 * fw))
        y0, y1 = int(max(0, cy - 1.4 * fw)), int(min(h, cy + 2.4 * fw))
        ok, buf = cv2.imencode(".jpg", frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (buf.tobytes() if ok else None), f

    def latest_center(self, max_age: float = 2.0):
        """(-1..1, -1..1) position of the biggest recent face, or None."""
        now = time.time()
        with self.lock:
            for t, faces in reversed(self.history):
                if now - t > max_age:
                    break
                if faces:
                    f = ([x for x in faces if x[3]] or faces)[0]
                    return (f[0] * 2 - 1, f[1] * 2 - 1)
        return None


if __name__ == "__main__":
    # Quick check on the Pi: python face_tracker.py  (Ctrl+C to stop)
    import vision_backend
    vision_backend.start_camera()
    ft = FaceTracker()
    if not ft.enabled:
        raise SystemExit(1)
    ft.resume()
    print("[face] Watching. Look at the camera, then away.")
    try:
        while True:
            time.sleep(1)
            s = ft.summary(time.time() - 1, time.time(), pad=0)
            print(f"[face] {s}")
            print("       (for who it is, try: python people.py watch)")
    except KeyboardInterrupt:
        pass
