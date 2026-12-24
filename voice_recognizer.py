# voice_recognizer.py

import time
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import contextlib
import os
import threading
from collections import deque

# ---------- CONFIG ----------
CURRENT_STT_LANGUAGE = "en"
SAMPLE_RATE = 16000
CHANNELS = 1

# Speech-to-text backend:
#   "cloud" (default): OpenAI's transcription model. Much more accurate than
#            the small Whisper that fits on the Pi, and usually faster too
#            (~0.4-0.8 s for a short sentence). Needs internet + API key.
#   "local": faster-whisper on the Pi only (offline, less accurate).
# In cloud mode the local model is still loaded as a backup: if the request
# fails or is slow (Wi-Fi drop), that turn is transcribed locally instead.
STT_BACKEND = os.environ.get("CADE_STT", "cloud").strip().lower()
CLOUD_STT_MODEL = os.environ.get("CADE_STT_MODEL", "gpt-transcribe")
CLOUD_STT_TIMEOUT = float(os.environ.get("CADE_STT_TIMEOUT", "4"))
CLOUD_RETRY_AFTER_S = 30.0  # after a failure, stay local this long

# Words the cloud model should expect (helps with the robot's name).
STT_KEYWORDS = ["Cade", "K4", "K4D3", "focus mode", "interactive mode", "standby mode"]

MODEL_NAME = os.environ.get("CADE_WHISPER_MODEL", "tiny")  # local model; "base" is more accurate but ~2x slower

# Audio device: echo-cancelled PipeWire mic if set up, else raw WM8960 (index 0).
# See audio_config.py / setup_echo_cancel.sh.
from audio_config import INPUT_DEVICE, AEC_ACTIVE, to_mono
from audio_config import SILENCE_THRESHOLD as AUDIO_SILENCE_THRESHOLD
INPUT_DEVICE_INDEX = INPUT_DEVICE

# VAD-ish settings
BLOCK_DURATION = 0.1       # seconds per audio chunk (smaller = faster end-of-speech detection)
SILENCE_THRESHOLD = AUDIO_SILENCE_THRESHOLD   # per mic, set in audio_config.py
MIN_SPEECH_DURATION = 0.5  # must have at least this much voiced audio
TRAILING_SILENCE = 0.4     # stop after this much silence *after* speech (lower = snappier, but may cut you off mid-pause)

# Called (in the recording thread) the moment speech starts; cade_brain uses
# it to warm up the OpenAI connection while you're still talking.
on_speech_start = None

# Timestamps of the latest utterance, for the per-turn latency report
LAST_TURN = {"speech_start": None, "speech_end": None, "record_stop": None, "stt_done": None}
# 16 kHz audio of the last utterance listen_and_transcribe_auto() returned
# (kept for addressee scoring / future speaker recognition)
LAST_AUDIO = None
PRE_ROLL = 0.3             # seconds of audio kept from *before* speech starts, so the first syllable isn't clipped
MAX_RECORD_TIME = 15.0     # longest single utterance, counted from when speech starts
MAX_WAIT_TIME = 60.0       # reopen the mic after this long with nobody talking
# ----------------------------

print("[voice_recognizer] Loading Whisper model...")
model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
print("[voice_recognizer] Model loaded.")

_WORKING_CONFIG = {}  # dev_index -> (sr, ch) that opened successfully last time


def _open_input_stream_for_device(dev_index: int):
    """
    Try to open an InputStream on the given device with a handful
    of candidate sample rates and channel counts. Returns
    (stream, device_sr, channels) on success, or (None, None, None) on failure.
    """
    # Common sane rates to try. Adjust or reorder if needed.
    candidate_rates = [48000, 16000, 44100]
    candidate_channels = [1, 2]

    # Try the combo that worked last time first (skips failed open attempts)
    cached = _WORKING_CONFIG.get(dev_index)
    if cached:
        sr, ch = cached
        try:
            with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
                stream = sd.InputStream(
                    device=dev_index, samplerate=sr, channels=ch,
                    dtype="float32", blocksize=int(sr * BLOCK_DURATION),
                )
            return stream, sr, ch
        except sd.PortAudioError:
            _WORKING_CONFIG.pop(dev_index, None)

    last_error = None

    for sr in candidate_rates:
        for ch in candidate_channels:
            block_size = int(sr * BLOCK_DURATION)
            try:
                with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
                    stream = sd.InputStream(
                        device=dev_index,
                        samplerate=sr,
                        channels=ch,
                        dtype="float32",
                        blocksize=block_size,
                    )
                print(f"[record] Opened input device {dev_index} @ {sr} Hz, {ch}ch")
                _WORKING_CONFIG[dev_index] = (sr, ch)
                return stream, sr, ch
            except sd.PortAudioError as e:
                last_error = e
                # Try the next combo
                continue

    print(f"[record] Failed to open device {dev_index} with all candidate sample rates.")
    if last_error is not None:
        print(f"[record] Last PortAudioError: {last_error}")
    return None, None, None


def _get_input_device_and_rate():
    """Return (device_index, samplerate) for the chosen input device."""
    if INPUT_DEVICE_INDEX is not None:
        dev_index = INPUT_DEVICE_INDEX
    else:
        dev_index = sd.default.device[0]  # current default input

    info = sd.query_devices(dev_index, 'input')
    sr = int(info['default_samplerate'])
    print(f"[record] Using input device {dev_index} @ {sr} Hz")
    return dev_index, sr


def _resample_to_16k(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Very simple linear resample using numpy (no SciPy needed)."""
    if audio.size == 0 or orig_sr == target_sr:
        return audio

    import numpy as np
    duration = len(audio) / orig_sr
    new_len = int(round(duration * target_sr))
    if new_len <= 0:
        return np.zeros(0, dtype="float32")

    t_old = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    t_new = np.linspace(0.0, duration, num=new_len, endpoint=False)
    resampled = np.interp(t_new, t_old, audio).astype("float32")
    return resampled
    

def _finish_audio(chunks, device_sr) -> np.ndarray:
    """Concatenate recorded blocks -> 16 kHz mono for transcription (or empty)."""
    if not chunks:
        print("[record] No speech captured.")
        return np.zeros(0, dtype="float32")
    audio = np.concatenate(chunks)
    duration = len(audio) / device_sr
    print(f"[record] Captured {duration:.2f}s of audio at {device_sr} Hz.")
    if duration < MIN_SPEECH_DURATION:
        print("[record] Too short to be real speech, discarding.")
        return np.zeros(0, dtype="float32")
    overall_rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))
    print(f"[record] RMS: {overall_rms:.4f}, Peak: {peak:.4f}")
    if peak < 0.01:
        print("[record] Warning: input level looks very low.")
    return _resample_to_16k(audio, device_sr, SAMPLE_RATE)


# Voice detection with hysteresis: you have to be above SILENCE_THRESHOLD to
# *start* a recording, but once you're talking, anything above this fraction
# of it still counts as talking. Word endings and softer words ("...say?")
# are quieter than the start of a sentence and were being taken as silence.
CONTINUE_RATIO = float(os.environ.get("CADE_CONTINUE_RATIO", "0.5"))

# After a pause we start transcribing right away, but keep listening until
# there has been this much silence in total. If you carry on talking ("Take a
# look at me... and tell me what I'm holding") recording simply continues and
# the whole thing is transcribed together. Transcription takes about this
# long anyway, so a finished sentence costs almost no extra time.
CONTINUE_WINDOW = float(os.environ.get("CADE_CONTINUE_WINDOW", "1.0"))


def _record_until_silence(transcribe_fn=None, max_wait=None):
    """
    Listen on the mic and automatically:
    - start when sound passes SILENCE_THRESHOLD
    - pause after TRAILING_SILENCE seconds of low input (transcription starts)
    - stop for good after CONTINUE_WINDOW of silence, or MAX_RECORD_TIME
      of speech (counted from when you started talking)
    Returns (audio_16k, transcript). transcript is None unless transcribe_fn
    was given (it runs in the background during the pause).
    """
    dev_index = INPUT_DEVICE_INDEX if INPUT_DEVICE_INDEX is not None else sd.default.device[0]

    stream, device_sr, actual_channels = _open_input_stream_for_device(dev_index)
    if stream is None:
        # Could not open the device at any sane rate; bail for this cycle
        return np.zeros(0, dtype="float32"), None

    block_size = int(device_sr * BLOCK_DURATION)
    chunks = []
    pre_roll = deque(maxlen=max(1, int(round(PRE_ROLL / BLOCK_DURATION))))

    speech_started = False
    start_time = time.time()
    last_voice_time = None
    job = None            # background transcription started at the pause
    window = CONTINUE_WINDOW if transcribe_fn else TRAILING_SILENCE

    print("\n[record] Waiting for speech...")

    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x ** 2))) if x.size > 0 else 0.0

    def start_job():
        audio = _finish_audio(list(chunks), device_sr)
        j = {"audio": audio, "n": len(chunks), "text": None, "done": threading.Event()}
        def run():
            try:
                j["text"] = transcribe_fn(audio) if audio.size else ""
                LAST_TURN["stt_done"] = time.time()
            finally:
                j["done"].set()
        threading.Thread(target=run, daemon=True).start()
        return j

    try:
        with stream:
            while True:
                # The limit counts from when you started talking, so
                # speaking late in a quiet spell doesn't get you cut off.
                if speech_started:
                    if time.time() - speech_t0 > MAX_RECORD_TIME:
                        print("[record] Hit MAX_RECORD_TIME, stopping.")
                        break
                elif time.time() - start_time > (max_wait or MAX_WAIT_TIME):
                    break

                block, overflowed = stream.read(block_size)
                if overflowed:
                    print("[record] Warning: buffer overflowed.")

                # Downmix to mono if needed
                mono = to_mono(block)
                level = rms(mono)

                if not speech_started:
                    if level > SILENCE_THRESHOLD:
                        speech_started = True
                        last_voice_time = speech_t0 = time.time()
                        LAST_TURN["speech_start"] = last_voice_time
                        print("[record] Speech detected, recording...")
                        if on_speech_start:
                            try:
                                on_speech_start()
                            except Exception:
                                pass
                        chunks.extend(pre_roll)
                        chunks.append(mono)
                    else:
                        pre_roll.append(mono)
                    continue

                chunks.append(mono)
                now = time.time()
                if level > SILENCE_THRESHOLD * CONTINUE_RATIO:
                    if job is not None:
                        print("[record] You kept talking; still recording...")
                        job = None          # discard the partial transcript
                    last_voice_time = now
                    continue

                silence_time = now - last_voice_time
                if job is None and silence_time >= TRAILING_SILENCE:
                    LAST_TURN["speech_end"] = last_voice_time
                    LAST_TURN["record_stop"] = now
                    if not transcribe_fn:
                        print(f"[record] Trailing silence ({silence_time:.2f}s) reached, stopping.")
                        break
                    print(f"[record] Pause ({silence_time:.2f}s): transcribing, still listening...")
                    job = start_job()
                elif job is not None and silence_time >= window and job["done"].is_set():
                    break

    except sd.PortAudioError as e:
        print(f"[record] PortAudioError during recording: {e}")
        return np.zeros(0, dtype="float32"), None

    if job is not None:
        job["done"].wait()
        return job["audio"], job["text"]
    audio = _finish_audio(chunks, device_sr)
    if transcribe_fn and audio.size:
        if LAST_TURN.get("speech_end") is None or LAST_TURN["speech_end"] < start_time:
            LAST_TURN["speech_end"] = last_voice_time
        LAST_TURN["record_stop"] = time.time()
        text = transcribe_fn(audio)
        LAST_TURN["stt_done"] = time.time()
        return audio, text
    return audio, ("" if transcribe_fn else None)

def set_stt_language(lang: str) -> None:
    """
    Set the current STT language code used by Whisper.
    Example: "en", "ja".
    """
    global CURRENT_STT_LANGUAGE
    # Basic sanity: fall back to English if empty/None
    CURRENT_STT_LANGUAGE = lang or "en"
    print(f"[voice_recognizer] STT language set to: {CURRENT_STT_LANGUAGE}")

def _transcribe_audio(audio: np.ndarray) -> str:
    return transcribe_scored(audio)[0]


def transcribe_text(audio: np.ndarray) -> str:
    """Transcribe 16 kHz audio with the normal backend (cloud, local fallback)."""
    return _transcribe_audio(audio)


def transcribe_scored(audio: np.ndarray):
    """
    Transcribe and also return a confidence score:
        (text, avg_logprob, max_no_speech_prob)
    avg_logprob near 0 = confident; below about -0.8 = probably noise/echo.
    Uses the cloud model when available, otherwise local Whisper.
    """
    if audio is None or audio.size == 0:
        return "", -10.0, 1.0
    if STT_BACKEND == "cloud" and time.time() >= _cloud_down_until:
        result = _transcribe_cloud(audio)
        if result is not None:
            return result
    return _transcribe_local(audio)


# ---------- cloud STT ----------

_cloud_down_until = 0.0
_stt_client = None


def _get_stt_client():
    """Share ai_backend's client so we reuse its (pre-warmed) connections."""
    global _stt_client
    if _stt_client is None:
        try:
            import ai_backend
            base = ai_backend.client
        except Exception:
            from openai import OpenAI
            base = OpenAI()
        _stt_client = base.with_options(timeout=CLOUD_STT_TIMEOUT, max_retries=0)
    return _stt_client


def _to_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    import io
    import wave
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def _stt_languages() -> list:
    # In Japanese mode also allow English, so "speak English" is understood.
    if CURRENT_STT_LANGUAGE == "en":
        return ["en"]
    return [CURRENT_STT_LANGUAGE, "en"]


# The cloud usually answers in ~0.5 s but occasionally stalls for 5+ s. If
# no answer by HEDGE_AFTER_S, send the same audio again and take whichever
# reply comes first (a "hedged" request). Past CLOUD_STT_TIMEOUT in total,
# give up and transcribe locally.
HEDGE_AFTER_S = float(os.environ.get("CADE_STT_HEDGE", "1.5"))
_stt_pool = None


def _cloud_request(wav: bytes):
    import inspect
    client = _get_stt_client()
    create = client.audio.transcriptions.create
    kwargs = dict(
        model=CLOUD_STT_MODEL,
        file=("speech.wav", wav, "audio/wav"),
        response_format="json",
    )
    newer = {"include": ["logprobs"], "keywords": STT_KEYWORDS,
             "languages": _stt_languages()}
    params = inspect.signature(create).parameters
    # An older openai package doesn't know these fields: send them raw.
    extra = {k: v for k, v in newer.items() if k not in params}
    kwargs.update({k: v for k, v in newer.items() if k in params})
    if extra:
        kwargs["extra_body"] = extra
    return create(**kwargs)


def _transcribe_cloud(audio: np.ndarray):
    """Returns (text, avg_logprob, no_speech) or None if the cloud failed."""
    global _cloud_down_until, _stt_pool
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    if _stt_pool is None:
        _stt_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stt")
    t0 = time.time()
    wav = _to_wav_bytes(audio)
    futures = [_stt_pool.submit(_cloud_request, wav)]
    deadline = t0 + CLOUD_STT_TIMEOUT
    hedged = False
    resp, err = None, None
    while time.time() < deadline:
        limit = deadline if hedged else min(deadline, t0 + HEDGE_AFTER_S)
        done, _ = wait(futures, timeout=max(0.0, limit - time.time()),
                       return_when=FIRST_COMPLETED)
        for f in done:
            futures.remove(f)
            try:
                resp = f.result()
                break
            except Exception as e:
                err = e
        if resp is not None:
            break
        if not hedged and (not futures or time.time() >= t0 + HEDGE_AFTER_S):
            hedged = True    # first attempt is slow (or failed): send another
            why = "failed" if not futures else f"slow (>{HEDGE_AFTER_S:.1f}s)"
            print(f"[stt] Cloud {why}; sending a second request.")
            futures.append(_stt_pool.submit(_cloud_request, wav))
        elif hedged and not futures:
            break            # both attempts failed
    if resp is None and err is None:
        err = TimeoutError(f"no reply in {CLOUD_STT_TIMEOUT:.0f}s")

    if resp is None:
        _cloud_down_until = time.time() + CLOUD_RETRY_AFTER_S
        print(f"[stt] Cloud transcription failed after {time.time() - t0:.2f}s "
              f"({type(err).__name__}: {err}); using local Whisper for "
              f"{CLOUD_RETRY_AFTER_S:.0f}s.")
        return None

    text = (getattr(resp, "text", "") or "").strip()
    lps = [lp.logprob for lp in (getattr(resp, "logprobs", None) or [])
           if getattr(lp, "logprob", None) is not None]
    if lps:
        logprob = sum(lps) / len(lps)
    else:
        logprob = -0.3 if text else -10.0  # no scores returned: neutral
    no_speech = 0.0 if text else 1.0
    print(f"[stt] cloud ({CLOUD_STT_MODEL}) {time.time() - t0:.2f}s "
          f"conf={logprob:.2f}: {text!r}")
    return text, logprob, no_speech


def transcribe_for_verification(audio: np.ndarray):
    """
    For checking a barge-in: (text, confidence, no_speech, local_text).

    The cloud model is so good it turns faint echo of Cade's own voice into
    clean, confident words, so its confidence can't tell echo from you.
    Local Whisper's confidence can (echo scores low), so we run both at once:
    local for the yes/no decision, cloud for the words.
    """
    if audio is None or audio.size == 0:
        return "", -10.0, 1.0, ""
    if STT_BACKEND != "cloud" or time.time() < _cloud_down_until:
        text, lp, ns = _transcribe_local(audio)
        return text, lp, ns, text
    res = {}
    th = threading.Thread(target=lambda: res.__setitem__("local", _transcribe_local(audio)),
                          daemon=True)
    th.start()
    cloud = _transcribe_cloud(audio)
    th.join()
    local_text, lp, ns = res.get("local", ("", -10.0, 1.0))
    text = cloud[0] if cloud is not None else local_text
    return text, lp, ns, local_text


# ---------- local STT (faster-whisper) ----------

# Standby only cares about short English commands: cap how much text local
# Whisper may write, so noise or foreign speech can't keep it busy for long.
STANDBY_MAX_TOKENS = 48
# A segment that repeats itself this much is Whisper looping, not speech.
MAX_COMPRESSION_RATIO = 2.4

_local_lock = threading.Lock()
_local_latest = 0


def _transcribe_local(audio: np.ndarray, standby: bool = False):
    """
    No initial prompt: when Whisper can't make out the audio (another
    language, music, noise) it tends to write the prompt back, over and over.
    standby=True: detect the language first and skip anything that isn't the
    language commands are spoken in, and write at most STANDBY_MAX_TOKENS.
    """
    print("[whisper] Transcribing locally...")
    t0 = time.time()
    kwargs = dict(beam_size=1, vad_filter=True,
                  # No temperature-fallback retries: on noisy audio they made
                  # Whisper take 5-15 s and usually invented text anyway.
                  temperature=0.0, condition_on_previous_text=False)
    if standby:
        kwargs["language"] = None
        kwargs["max_new_tokens"] = STANDBY_MAX_TOKENS
    else:
        kwargs["language"] = CURRENT_STT_LANGUAGE
    try:
        segments, info = model.transcribe(audio, **kwargs)
    except TypeError:               # older faster-whisper: no max_new_tokens
        kwargs.pop("max_new_tokens", None)
        segments, info = model.transcribe(audio, **kwargs)

    if (standby and info.language not in ("en", CURRENT_STT_LANGUAGE)
            and info.language_probability >= 0.5):
        # Segments are decoded lazily, so skipping them here saves the work
        print(f"[whisper] Sounds like {info.language!r} "
              f"(p={info.language_probability:.2f}), not a command; skipped.")
        return "", -10.0, 1.0

    segments = list(segments)  # generator: materialize so we can reuse it
    looping = [seg for seg in segments
               if getattr(seg, "compression_ratio", 0) > MAX_COMPRESSION_RATIO]
    if looping:
        print(f"[whisper] Dropped {len(looping)} repetitive segment(s) "
              f"(Whisper looping, e.g. {looping[0].text[:60].strip()!r}).")
        segments = [seg for seg in segments if seg not in looping]
    dt = time.time() - t0
    print(
        f"[whisper] Done in {dt:.2f}s. "
        f"Detected language: {info.language} (p={info.language_probability:.2f})"
    )

    text = "".join(seg.text for seg in segments).strip()

    if not text:
        print("[whisper] No speech detected by model.")
    else:
        print("[whisper] Segments:")
        for seg in segments:
            print(
                f"  [{seg.start:5.2f}–{seg.end:5.2f}] "
                f"(p={seg.avg_logprob:.2f}, no_speech={seg.no_speech_prob:.2f}) {seg.text}"
            )

    if segments:
        total = sum(max(s.end - s.start, 0.01) for s in segments)
        logprob = sum(s.avg_logprob * max(s.end - s.start, 0.01) for s in segments) / total
        no_speech = max(s.no_speech_prob for s in segments)
    else:
        logprob, no_speech = -10.0, 1.0
    return text, logprob, no_speech


def transcribe(audio: np.ndarray) -> str:
    """Public wrapper: transcribe 16 kHz mono float32 audio."""
    return _transcribe_audio(audio)


# ---------- BARGE-IN (interrupting Cade while it talks) ----------
#
# There is no hardware echo cancellation, so the mic hears Cade's own voice.
# We know exactly what audio we're sending to the speaker, so we learn the
# "echo gain" (mic level / speaker level) and only treat the mic as a human
# interrupting when it's clearly louder than the expected echo, for a
# sustained moment.

# Only with echo cancellation: on the raw mic the speaker reaches it at
# ~0.4-0.65 RMS while a voice is ~0.04-0.09, so Cade's own speech looked like
# an interruption and it cut itself off. Run audio_check.py to measure.
BARGE_IN_ENABLED = AEC_ACTIVE
BARGE_BLOCK_S = 0.05        # mic analysis block
BARGE_HOLD_S = 0.25         # need this much "loud" audio ...
BARGE_WINDOW_S = 0.4        # ... within this window (speech dips between syllables)
BARGE_DEBUG = True          # print live mic levels while Cade talks (for tuning)
BARGE_GRACE_S = 0.4         # ignore the first moments of playback (learn echo)
BARGE_MARGIN = 2.0          # mic must exceed expected echo by this factor
BARGE_MIN_RMS = 0.02        # and be at least this loud in absolute terms
BARGE_INITIAL_ECHO_GAIN = 1.0   # conservative start; learned downward over time

_echo_gain = BARGE_INITIAL_ECHO_GAIN   # persists across turns

# After a false alarm, the trigger floor jumps just above that level, then
# eases back down over the next replies that go by without one.
BARGE_FLOOR_MAX = 0.45      # never require more than this (stay interruptible)
BARGE_FLOOR_RELAX = 0.8     # multiply the extra floor by this per clean reply
_false_alarm_floor = 0.0


def note_false_alarm(level: float) -> None:
    global _false_alarm_floor
    _false_alarm_floor = min(BARGE_FLOOR_MAX, max(_false_alarm_floor, level * 1.2))
    print(f"[barge-in] Raising interrupt threshold to {_false_alarm_floor:.3f} for now.")


def relax_false_alarm_floor() -> None:
    global _false_alarm_floor
    if _false_alarm_floor > 0:
        _false_alarm_floor *= BARGE_FLOOR_RELAX
        if _false_alarm_floor < SILENCE_THRESHOLD:
            _false_alarm_floor = 0.0


class BargeInMonitor:
    """
    Watches the mic while Cade speaks.

        mon = BargeInMonitor(speech.playback_level, on_trigger=speech.stop)
        mon.start()
        ... speech plays ...
        mon.stop()                 # if speech finished normally
        mon.wait_for_utterance()   # -> 16 kHz audio of what the user said, or None

    When triggered it calls on_trigger() (stop TTS) and keeps recording on
    the same open stream until the user pauses, so the first words of the
    interruption are not lost.
    """

    def __init__(self, playback_level, on_trigger=None):
        self._playback_level = playback_level
        self._on_trigger = on_trigger
        self._stop = threading.Event()
        self.triggered = threading.Event()
        self.audio: np.ndarray | None = None
        self.trigger_level = 0.0
        self.speech_end = None
        self.record_stop = None
        self.triggered_at = None
        self.max_record_s = MAX_RECORD_TIME   # cap on recording after a trigger
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        if BARGE_IN_ENABLED:
            self._t.start()
        return self

    def stop(self):
        """Stop monitoring (only takes effect if not already triggered)."""
        self._stop.set()

    def wait_for_utterance(self) -> np.ndarray | None:
        if self._t.is_alive() or self._t.ident is not None:
            self._t.join()
        return self.audio if self.triggered.is_set() else None

    def _run(self):
        global _echo_gain
        dev_index = INPUT_DEVICE_INDEX if INPUT_DEVICE_INDEX is not None else sd.default.device[0]
        stream, sr, _ch = _open_input_stream_for_device(dev_index)
        if stream is None:
            return
        n = int(sr * BARGE_BLOCK_S)
        t0 = time.time()
        pre_roll = deque(maxlen=int(round(0.4 / BARGE_BLOCK_S)))
        need = max(1, int(round(BARGE_HOLD_S / BARGE_BLOCK_S)))
        recent = deque(maxlen=max(need, int(round(BARGE_WINDOW_S / BARGE_BLOCK_S))))
        recent_levels = deque(maxlen=recent.maxlen)
        dbg_t, dbg_max, dbg_thr = time.time(), 0.0, 0.0

        try:
            with stream:
                # ---- watch for interruption ----
                while not self._stop.is_set():
                    block, _ = stream.read(n)
                    mono = to_mono(block)
                    mic = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
                    ref = self._playback_level()
                    pre_roll.append(mono)

                    if time.time() - t0 < BARGE_GRACE_S:
                        # learning only (user is assumed quiet as Cade starts):
                        # adapt both ways, so a louder echo is learned quickly
                        if ref > 0.01:
                            _echo_gain = 0.7 * _echo_gain + 0.3 * (mic / ref)
                        continue

                    expected = _echo_gain * ref
                    threshold = max(BARGE_MIN_RMS, BARGE_MARGIN * expected, SILENCE_THRESHOLD,
                                    _false_alarm_floor)
                    loud = mic > threshold
                    recent.append(loud)
                    recent_levels.append(mic)

                    if BARGE_DEBUG:
                        dbg_max, dbg_thr = max(dbg_max, mic), max(dbg_thr, threshold)
                        if time.time() - dbg_t >= 1.0:
                            print(f"[barge-in] listening: mic max {dbg_max:.3f} / "
                                  f"threshold {dbg_thr:.3f} (echo gain {_echo_gain:.2f})")
                            dbg_t, dbg_max, dbg_thr = time.time(), 0.0, 0.0

                    if loud:
                        if sum(recent) >= need:
                            print(f"[barge-in] Interrupted! mic={mic:.3f} echo~{expected:.3f} "
                                  f"(gain {_echo_gain:.2f})")
                            self.trigger_level = max(
                                (lvl for lvl in recent_levels), default=mic)
                            self.triggered_at = time.time()
                            self.triggered.set()
                            if self._on_trigger:
                                self._on_trigger()
                            break
                    else:
                        # Learn echo gain: fall fast, rise slowly
                        if ref > 0.01:
                            r = mic / ref
                            if r < _echo_gain:
                                _echo_gain = 0.9 * _echo_gain + 0.1 * r
                            else:
                                _echo_gain = 0.995 * _echo_gain + 0.005 * r

                if not self.triggered.is_set():
                    return

                # ---- record the rest of the interruption ----
                chunks = list(pre_roll)
                last_voice = time.time()
                start = time.time()
                while time.time() - start < self.max_record_s:
                    block, _ = stream.read(n)
                    mono = to_mono(block)
                    chunks.append(mono)
                    level = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
                    voice_at = SILENCE_THRESHOLD
                    if self._on_trigger is None:
                        # Listen-through (Cade keeps talking): his own echo
                        # must not count as the user still speaking.
                        voice_at = max(voice_at, BARGE_MARGIN * _echo_gain * self._playback_level())
                    if level > voice_at:
                        last_voice = time.time()
                    elif time.time() - last_voice >= TRAILING_SILENCE:
                        break
                self.speech_end = last_voice
                self.record_stop = time.time()
        except sd.PortAudioError as e:
            print(f"[barge-in] PortAudioError: {e}")
            return

        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype="float32")
        print(f"[barge-in] Captured {len(audio) / sr:.2f}s of interruption audio.")
        self.audio = _resample_to_16k(audio, sr, SAMPLE_RATE)


def listen_for_command(maybe_command=None, max_wait=None) -> str:
    """
    Like listen_and_transcribe_auto(), for standby and frozen, where nearly
    everything heard is ignored: transcribe with local Whisper (free), and
    only when maybe_command(text) says it sounds like a mode command, ask
    the cloud model (more accurate) to double-check the same audio.
    """
    global LAST_AUDIO

    def transcribe_one(a):
        # The recorder starts a transcription at every pause; one that's
        # replaced by a later one (you kept talking) can't be stopped, so run
        # them one at a time and skip any that are already out of date,
        # instead of piling several onto the Pi's CPU at once.
        global _local_latest
        _local_latest += 1
        me = _local_latest
        with _local_lock:
            if me != _local_latest:
                return ""
            return _transcribe_local(a, standby=True)[0]

    audio, text = _record_until_silence(transcribe_fn=transcribe_one, max_wait=max_wait)
    LAST_AUDIO = audio if audio.size else None
    if audio.size == 0:
        print("[result] Nothing to transcribe.")
        return ""
    text = text or ""
    if (text.strip() and maybe_command is not None and maybe_command(text)
            and STT_BACKEND == "cloud" and time.time() >= _cloud_down_until):
        result = _transcribe_cloud(audio)
        if result is not None:
            print(f"[stt] Sounds like a command; cloud check: {result[0]!r} "
                  f"(local Whisper heard {text!r})")
            text = result[0]
    print(f"[result] You said: {text!r}")
    return text


def listen_and_transcribe_auto(max_wait=None) -> str:
    """
    - waits for you to start talking (up to max_wait s, default MAX_WAIT_TIME)
    - stops after you pause (and don't carry on)
    - returns transcription string
    """
    global LAST_AUDIO
    audio, text = _record_until_silence(transcribe_fn=_transcribe_audio, max_wait=max_wait)
    LAST_AUDIO = audio if audio.size else None
    if audio.size == 0:
        print("[result] Nothing to transcribe.")
        return ""
    text = text or ""
    print(f"[result] You said: {text!r}")
    return text


if __name__ == "__main__":
    # Basic test mode
    try:
        while True:
            input("\nPress Enter, then speak...")
            listen_and_transcribe_auto()
    except KeyboardInterrupt:
        print("\n[voice_recognizer] Goodbye.")
