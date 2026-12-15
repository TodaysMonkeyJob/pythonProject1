"""
Microphone controller (F4): STANDBY / ACTIVE state machine in front of Whisper.

* STANDBY — the microphone is open, but only loudness (RMS, dBFS) and VAD are computed on 30 ms frames; nothing
  is recorded or sent anywhere (only a 0.5 s in-memory pre-roll ring is kept, overwritten continuously).
* → ACTIVE when ``scene_active`` is true (forwarded from the camera by the orchestrator), or a frame is louder than
  ``sound_threshold_db``, or VAD hears speech.
* ACTIVE — speech is cut into segments (pre-roll 0.5 s, end after ``silence_end_sec`` of silence, at most
  ``max_segment_sec``), each segment is transcribed in a background thread and published as a ``speech`` event.
* → STANDBY after ``idle_timeout_sec`` without scene, loud sound or speech.

Every switch is a ``mic_state`` event (source ``system``); a loud sound in standby is a ``sound`` event.

Speaker-attributed transcripts (F9 / F10, ``speaker_id``): each chunk is diarized (``speaker.SpeakerAnalyzer``:
windows → ECAPA → clusters → registry), Whisper segments are aligned to the speaker turns (``attribution.align``)
and published as one ``speech`` event per segment — who (``person_id``, ``speaker_name``, ``speaker_score``,
``speaker_status`` known / unknown / uncertain), what (``text``), when (``start`` / ``end``), where (``location_id``,
``device_id``) — and written to ``logs/<date>/transcripts.jsonl`` + ``transcripts.txt``. Forwarded
``object_detected`` / ``person_identified`` events tell who is in view, so a new voice is linked to the face of the
person who is alone in view while speaking (``core.cooccurrence``).

A4 (TOD-44): every frame updates this microphone's background level (``intensity.BackgroundLevel``) → ``audio_level``
events (dB above the background, not logged) and the noise stage (``noise_stage.NoiseProfile``, non-speech frames).
The background around every speech segment and every non-speech sound burst is classified
(``sound_type.SoundTypeClassifier``, own thread) → one ``sound_type`` event per segment (type, confidence, danger;
``danger: null`` without a trained model). Speech events carry ``danger_words`` (``keywords.DangerWords``: graded
words of the L1 danger-word lexicon, ``data/lexicon``). ``denoise: true`` applies the noise stage's soft Wiener mask
before Whisper.
"""
import collections
import math
import queue
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from core.cooccurrence import PresenceTracker, VoiceFaceLinker
from core.events import Event, make_event
from core.mode import AUTONOMOUS, location_mode
from core.module import BaseModule
from modules.audio.intensity import BackgroundLevel
from modules.audio.noise_stage import NoiseProfile, SoundBurst
from system_setup.logger_setup import init_logger

logger = init_logger()

STANDBY, ACTIVE = "standby", "active"


def speech_level_dbfs(audio: np.ndarray, frame: int = 480) -> float:
    """:return: the level of the speech in a segment: the 90th percentile of its frame levels, dBFS"""
    levels = sorted(rms_dbfs(audio[i:i + frame]) for i in range(0, max(1, audio.size - frame + 1), frame))
    return levels[min(len(levels) - 1, int(0.9 * len(levels)))] if levels else -90.0


def normalise_gain(audio: np.ndarray, target_dbfs: float = -20.0,
                   max_gain_db: float = 40.0) -> Tuple[np.ndarray, float]:
    """
    TOD-66: raise a quiet speech segment to ``target_dbfs`` before Whisper (never lowers it, at most ``max_gain_db``).
    A laptop microphone records speech at −50 … −65 dBFS; local Whisper then returns nothing or invents an English
    sentence, the same audio raised to −20 dBFS is recognised.

    :return: (int16 audio, gain in dB)
    """
    gain = min(float(max_gain_db), max(0.0, float(target_dbfs) - speech_level_dbfs(audio)))
    if gain < 0.5:
        return audio, 0.0
    scaled = np.clip(audio.astype(np.float64) * 10 ** (gain / 20), -32768, 32767).astype(np.int16)
    return scaled, round(gain, 1)


def rms_dbfs(frame: np.ndarray) -> float:
    """
    :param frame: int16 samples
    :return: Loudness in dBFS (0 = full scale, silence ≈ -90)
    """
    if frame.size == 0:
        return -90.0
    rms = math.sqrt(float(np.mean(frame.astype(np.float64) ** 2))) / 32768.0
    return 20 * math.log10(rms) if rms > 0 else -90.0


class MicStateMachine:
    def __init__(self, idle_timeout_sec: float = 15.0):
        self.idle_timeout_sec = idle_timeout_sec
        self.state = STANDBY
        self.last_trigger: Optional[float] = None

    def update(self, now: float, scene_active: bool, loud: bool, speech: bool) -> Optional[Tuple[str, str]]:
        """
        :return: (new state, reason) when the state changes, otherwise None
        """
        reason = "scene_active" if scene_active else "sound" if loud else "speech" if speech else None
        if reason:
            self.last_trigger = now
            if self.state == STANDBY:
                self.state = ACTIVE
                return ACTIVE, reason
        elif self.state == ACTIVE and now - self.last_trigger >= self.idle_timeout_sec:
            self.state = STANDBY
            return STANDBY, "idle"
        return None


class SpeechSegmenter:
    """Cuts a stream of 30 ms frames into speech segments (only while recording is allowed)."""

    def __init__(self, frame_ms: int = 30, preroll_sec: float = 0.5, silence_end_sec: float = 0.8,
                 max_segment_sec: float = 30.0, min_speech_sec: float = 0.3):
        self.preroll: Deque[np.ndarray] = collections.deque(maxlen=max(1, round(preroll_sec * 1000 / frame_ms)))
        self.end_frames = max(1, round(silence_end_sec * 1000 / frame_ms))
        self.max_frames = max(1, round(max_segment_sec * 1000 / frame_ms))
        self.min_speech_frames = max(1, round(min_speech_sec * 1000 / frame_ms))
        self.frames: Optional[List[np.ndarray]] = None
        self.silence = 0
        self.speech_frames = 0

    @property
    def recording(self) -> bool:
        return self.frames is not None

    def push(self, frame: np.ndarray, is_speech: bool, allowed: bool) -> Optional[np.ndarray]:
        """
        :param frame: int16 frame
        :param is_speech: VAD result for the frame
        :param allowed: ACTIVE state; in STANDBY only the pre-roll ring is updated
        :return: A finished segment (int16), or None
        """
        if self.frames is None:
            if allowed and is_speech:
                self.frames = list(self.preroll) + [frame]
                self.silence, self.speech_frames = 0, 1
                self.preroll.clear()
            else:
                self.preroll.append(frame)
            return None
        self.frames.append(frame)
        if is_speech:
            self.silence = 0
            self.speech_frames += 1
        else:
            self.silence += 1
        if self.silence >= self.end_frames or len(self.frames) >= self.max_frames:
            return self.finish()
        return None

    def finish(self) -> Optional[np.ndarray]:
        frames, speech = self.frames, self.speech_frames
        self.frames, self.silence, self.speech_frames = None, 0, 0
        if not frames or speech < self.min_speech_frames:
            return None
        return np.concatenate(frames)

    def reset(self) -> None:
        self.frames, self.silence, self.speech_frames = None, 0, 0
        self.preroll.clear()


class SoundDeviceSource:
    """Microphone frames via sounddevice (callback → queue); read() returns what arrived since the last call."""

    def __init__(self, sample_rate: int = 16000, frame_samples: int = 480, device=None):
        self.sample_rate, self.frame_samples, self.device = sample_rate, frame_samples, device
        self.frames: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1000)
        self.stream = None

    def open(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            try:
                self.frames.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass  # the controller fell behind; dropping is better than growing memory

        self.stream = sd.InputStream(samplerate=self.sample_rate, blocksize=self.frame_samples, channels=1,
                                     dtype="int16", device=self.device, callback=callback)
        self.stream.start()

    def read(self) -> List[np.ndarray]:
        frames = []
        while True:
            try:
                frames.append(self.frames.get_nowait())
            except queue.Empty:
                return frames

    def close(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


class SocketSource:
    """
    Microphone of a remote node (a phone's browser, F11): the dashboard forwards its 16 kHz int16 PCM as datagrams to
    a unix socket this source binds; read() re-cuts them into ``frame_samples`` frames.
    """

    def __init__(self, path: str, frame_samples: int = 480):
        self.path, self.frame_samples = path, frame_samples
        self.sock = None
        self.pending = np.zeros(0, np.int16)

    def open(self) -> None:
        import os
        import socket as sockets

        if os.path.exists(self.path):
            os.remove(self.path)  # stale socket of a previous run
        self.sock = sockets.socket(sockets.AF_UNIX, sockets.SOCK_DGRAM)
        self.sock.bind(self.path)
        self.sock.setblocking(False)

    def read(self) -> List[np.ndarray]:
        chunks = []
        while True:
            try:
                chunks.append(np.frombuffer(self.sock.recv(65536), np.int16))
            except BlockingIOError:
                break
        if chunks:
            self.pending = np.concatenate([self.pending, *chunks])
        frames = []
        while len(self.pending) >= self.frame_samples:
            frames.append(self.pending[:self.frame_samples].copy())
            self.pending = self.pending[self.frame_samples:]
        return frames

    def close(self) -> None:
        import os

        if self.sock is not None:
            self.sock.close()
            self.sock = None
            if os.path.exists(self.path):
                os.remove(self.path)


def audio_socket_path(device_id: str) -> str:
    """Where the dashboard sends a remote node's microphone audio (short: unix socket paths are limited)."""
    import tempfile

    return f"{tempfile.gettempdir().rstrip('/')}/iotguard_{device_id.split('-')[-1][:12]}.sock"


def webrtc_vad(aggressiveness: int, sample_rate: int) -> Callable[[np.ndarray], bool]:
    import webrtcvad

    vad = webrtcvad.Vad(aggressiveness)
    return lambda frame: vad.is_speech(frame.tobytes(), sample_rate)


class MicController(BaseModule):
    name = "audio"
    source = "audio"

    def __init__(self, event_queue, control_queue, config: Dict[str, Any], frame_source=None,
                 vad: Optional[Callable[[np.ndarray], bool]] = None, transcriber=None,
                 clock: Callable[[], float] = time.monotonic, speaker=None,
                 wall_clock: Callable[[], float] = time.time):
        """
        :param frame_source: Object with open() / read() -> [int16 frame] / close(); SoundDeviceSource by default
        :param vad: frame -> is speech; webrtcvad by default
        :param transcriber: (audio, sample_rate) -> {"text", "language"}; from modules.audio.whisper_client by default
        :param clock: Monotonic time source (tests)
        :param speaker: ``speaker.SpeakerIdentifier``; created from the config on the first segment by default,
                        False = no speaker identification
        :param wall_clock: Wall-clock time source, shared with the presence events (tests)
        """
        super().__init__(event_queue, control_queue, config)
        cfg = config.get("audio", {}).get("mic", {})
        self.cfg = cfg
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self.frame_ms = int(cfg.get("frame_ms", 30))
        self.sound_threshold_db = float(cfg.get("sound_threshold_db", -35))
        self.sound_cooldown_sec = float(cfg.get("sound_cooldown_sec", 5))
        self.state = MicStateMachine(float(cfg.get("idle_timeout_sec", 15)))
        self.segmenter = SpeechSegmenter(self.frame_ms, float(cfg.get("preroll_sec", 0.5)),
                                         float(cfg.get("silence_end_sec", 0.8)), float(cfg.get("max_segment_sec", 30)),
                                         float(cfg.get("min_speech_sec", 0.3)))
        self.frame_source = frame_source
        self.vad = vad
        self.transcriber = transcriber              # injected (tests): used as is
        self._transcribers: Dict[str, Any] = {}     # "configured" | "local", created on first use
        self.clock = clock
        self.wall_clock = wall_clock
        identity = config.get("identity", {})
        if not config.get("_device"):  # single microphone without discovery: the configured location
            self.location_id = identity.get("location_id") or "home"
        self.device_id = cfg.get("device_id") or (config.get("_device") or {}).get("device_id") \
            or f"mic-{socket.gethostname().split('.')[0]}"
        self.presence = PresenceTracker(self.location_id, clock=wall_clock)
        self.transcript_log = None
        self.speaker = speaker if speaker is not None or cfg.get("speaker_id", False) else False
        self.linker: Optional[VoiceFaceLinker] = None
        if self.speaker:
            self._attach_linker(self.speaker.registry)
        self.scene_by_camera: Dict[str, bool] = {}   # cameras in this microphone's location → scene active
        self.transcriptions = 0
        self.executor: Optional[ThreadPoolExecutor] = None
        self._source_ok = False
        self._next_open = 0.0
        self._was_loud = False
        self._last_sound_event = float("-inf")
        self._lock = threading.Lock()
        # A4 (TOD-44): intensity above this microphone's background, the noise stage and sound types
        self.background = BackgroundLevel(float(cfg.get("background_window_sec", 300)),
                                          float(cfg.get("background_percentile", 20)),
                                          float(cfg.get("intensity_smooth_sec", 2)), cfg.get("background_db"))
        self.noise = NoiseProfile(self.sample_rate, float(cfg.get("noise_keep_sec", 3)))
        self.burst = SoundBurst(self.sample_rate, float(cfg.get("burst_min_db", 10)),
                                float(cfg.get("burst_min_sec", 0.3)), float(cfg.get("burst_max_sec", 3)))
        self.level_event_sec = float(cfg.get("level_event_sec", 2))
        self.calibration = None                     # C1 (TOD-54): stored background + noise profile, short check
        self._last_level_at, self._last_level = float("-inf"), 0.0
        self.sound_types = None                     # SoundTypeClassifier, created in the sound thread
        self.danger_words = None                    # keywords.DangerWords
        self.sound_executor: Optional[ThreadPoolExecutor] = None
        from modules.trust.health import HealthPublisher, registry_config

        health_cfg = registry_config(config)    # F23 (TOD-34): microphone self-diagnostics → device_health
        self.health_cfg = (health_cfg or {}).get("mic") if health_cfg is not None else None
        self.health = None                      # MicHealth, created when the source is open (actual sample rate)
        self.health_publisher = HealthPublisher(self.emit, "mic", (health_cfg or {}).get("health", {}).get(
            "refresh_sec", 300)) if health_cfg is not None else None
        # TOD-66: no silent failure — a microphone that cannot be opened or sends no audio is a device_health event,
        # an error in the log and a state on the dashboard (heartbeat); the HFS excludes it (hfs.health.exclude)
        self.signal_health = HealthPublisher(self.emit, "mic", 300)
        self.no_signal_sec = float(cfg.get("no_signal_sec", 10))
        self.signal = "starting"                    # ok | no_signal | open_failed | starting
        self.signal_error: Optional[str] = None
        self._last_frame_at: Optional[float] = None
        self.asr_target_dbfs = float(cfg.get("asr_target_dbfs", -20))
        self.asr_max_gain_db = float(cfg.get("asr_max_gain_db", 40))
        self.last_text: Optional[str] = None
        self.last_text_at: Optional[str] = None
        self.intensity_db: Optional[float] = None

    @property
    def scene_active(self) -> bool:
        """A camera in the same location sees something (F11: scene_active is per location)."""
        return any(self.scene_by_camera.values())

    @scene_active.setter
    def scene_active(self, value: bool) -> None:  # tests / single-camera callers
        self.scene_by_camera = {"*": bool(value)}

    def _same_location(self, location_id: str) -> bool:
        """Only cameras in this microphone's location — unless one of them has no location yet (then: everywhere)."""
        return location_id in ("unassigned", "unknown") or self.location_id in ("unassigned", location_id)

    def on_device_updated(self, event: Event) -> None:
        super().on_device_updated(event)
        if event.payload.get("device_id") == self.device_id:
            self.presence.location_id = self.location_id
            self.scene_by_camera.clear()  # re-learnt from the next scene_active of the new location

    def heartbeat_payload(self) -> Dict[str, Any]:
        """the dashboard's microphone row: state, live loudness, the last recognised phrase, signal (TOD-66)"""
        return {"mic_state": self.state.state, "microphone_ok": self._source_ok, "signal": self.signal,
                "signal_error": self.signal_error,
                "loudness_db": None if self.intensity_db is None else round(self.intensity_db, 1),
                "last_text": self.last_text, "last_text_at": self.last_text_at}

    def _set_signal(self, signal: str, error: Optional[str] = None) -> None:
        """Signal state of the microphone → log + device_health (no_signal / open_failed) when it changes."""
        if signal == self.signal and error == self.signal_error:
            return
        previous, self.signal, self.signal_error = self.signal, signal, error
        if signal == "ok":
            if previous in ("no_signal", "open_failed"):
                logger.warning(f"{self.device_id}: microphone sound is back")
                self.signal_health.publish({}, self.clock(), force=True)
            return
        text = {"no_signal": f"звук: немає сигналу понад {self.no_signal_sec:.0f} с",
                "open_failed": f"мікрофон не відкривається: {error}"}[signal]
        logger.error(f"{self.device_id}: {text}")
        self.signal_health.publish({signal: {"value": error or self.no_signal_sec, "detail": text}}, self.clock(),
                                   force=True)

    def setup(self) -> None:
        device = self.cfg.get("device")
        if self.frame_source is None and isinstance(device, str) and device.startswith("socket:"):
            self.frame_source = SocketSource(device[len("socket:"):], self.sample_rate * self.frame_ms // 1000)
        if self.frame_source is None:
            self.frame_source = SoundDeviceSource(self.sample_rate, self.sample_rate * self.frame_ms // 1000,
                                                  self.cfg.get("device"))
        if self.vad is None:
            self.vad = webrtc_vad(int(self.cfg.get("vad_aggressiveness", 2)), self.sample_rate)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
        # sound types never wait behind a slow Whisper call
        self.sound_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sound-type")
        self.executor.submit(self._warm_up)  # in the Whisper thread: start-up and scene handling stay fast
        from modules.calibration import MicCalibrator, enabled

        if enabled(self.config) and self.calibration is None:
            from core.sensor_calibration import device_uid

            self.calibration = MicCalibrator(self.config, device_uid("mic", self.device_id), self.device_id,
                                             lambda p: self.emit("calibration_status", p), self.clock,
                                             background=self.background, noise=self.noise)
            self.calibration.start()
        self._open_source()

    def teardown(self) -> None:
        if self.frame_source is not None:
            try:
                self.frame_source.close()
            except Exception as e:
                logger.debug(f"Error closing microphone: {e}")
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        if self.sound_executor is not None:
            self.sound_executor.shutdown(wait=True, cancel_futures=True)
        if self.transcript_log is not None:
            self.transcript_log.close()

    def handle_control(self, message: Any) -> None:
        """
        Forwarded ``scene_active`` events switch the microphone on immediately; ``object_detected`` /
        ``person_identified`` update who is in view (for linking voices to faces).
        """
        if not (isinstance(message, str) and message.startswith("{")):
            super().handle_control(message)
            return
        event = Event.from_json(message)
        if event.type == "scene_active":
            if self._same_location(event.location_id):
                self.scene_by_camera[event.device_id] = bool(event.payload.get("active"))
            else:
                self.scene_by_camera.pop(event.device_id, None)   # that camera is elsewhere (or was moved)
            self._update_state(False, False)
        elif event.type in ("object_detected", "person_identified"):
            with self._lock:
                self.presence.on_event(event)
        elif event.type == "calibration_control" and self.calibration is not None:
            self.calibration.control(event.payload)
        elif event.type == "mode_changed":              # TOD-81: the next segment follows the new mode
            self.config["mode"] = event.payload.get("mode", self.config.get("mode"))
            self.config["mode_locations"] = dict(event.payload.get("locations") or {})
            logger.info(f"{self.name}: mode of {self.location_id} → {location_mode(self.config, self.location_id)}, "
                        f"speech recognition {self._backend()}")
        # identity_* events: the registry is polled before each speaker identification

    def step(self) -> None:
        if not self._source_ok:
            if self.clock() >= self._next_open:
                self._open_source()
            self._update_state(False, False)
            time.sleep(0.05)
            return
        try:
            frames = self.frame_source.read()
        except Exception as e:
            logger.error(f"{self.device_id}: microphone read failed: {e}")
            self._source_ok = False
            self._next_open = self.clock() + 10
            self._set_signal("open_failed", f"{type(e).__name__}: {e}")
            return
        now = self.clock()
        if not frames:
            if self._last_frame_at is None:
                self._last_frame_at = now
            elif now - self._last_frame_at >= self.no_signal_sec:
                self._set_signal("no_signal")
            self._update_state(False, False)
            time.sleep(0.01)
            return
        self._last_frame_at = now
        self._set_signal("ok")
        for frame in frames:
            self.process_frame(np.asarray(frame, dtype=np.int16))

    def process_frame(self, frame: np.ndarray) -> None:
        """Loudness + VAD always; recording only in ACTIVE."""
        if self.health_cfg is not None:
            if self.health is None:
                from modules.trust.health import MicHealth

                actual = getattr(self.frame_source, "actual_rate", None)
                self.health = MicHealth(self.health_cfg, self.sample_rate, actual)
            if (failing := self.health.observe(frame, self.clock())) is not None:
                self.health_publisher.publish(failing, self.clock())
        db = rms_dbfs(frame)
        loud = db >= self.sound_threshold_db
        speech = bool(self.vad(frame))
        now = self.clock()
        intensity = self.background.update(db, now)
        self.intensity_db = intensity if self.background.background is not None else None
        relative = self.background.relative(db)
        if self.calibration is not None:
            self.calibration.observe(db, speech, now)
        self.noise.update(frame, speech)
        self._update_state(loud, speech, db)
        self._publish_level(intensity, db, now)
        burst = self.burst.push(frame, relative, speech)
        if burst is not None:
            self._submit_sound(burst, "sound", self.burst.take_peak())
        segment = self.segmenter.push(frame, speech, allowed=self.state.state == ACTIVE)
        if segment is not None:
            if self.noise.seconds >= 0.5:           # the background heard around this speech
                self._submit_sound(self.noise.audio(), "background", self.background.intensity)
            self._submit(segment)

    # --- A4 (TOD-44): intensity, noise stage, sound types ---------------------------------------------------------

    def _publish_level(self, intensity: float, db: float, now: float) -> None:
        """``audio_level`` (not logged): dB above the background, at most every ``level_event_sec`` while it changes."""
        if now - self._last_level_at < self.level_event_sec or self.background.background is None:
            return
        level = round(intensity, 1)
        if abs(level - self._last_level) < 0.5:
            return
        self._last_level_at, self._last_level = now, level
        self.emit("audio_level", {"intensity_db": level, "background_db": round(self.background.background, 1),
                                  "background_spread_db": self.background.spread(), "rms_db": round(db, 1)})

    def _submit_sound(self, audio: np.ndarray, source: str, relative_db: float) -> None:
        if not self.cfg.get("sound_type_classifier", True):      # TOD-60: off in V2 autonomous mode
            return
        if self.sound_executor is not None:
            self.sound_executor.submit(self._classify_sound, np.array(audio, copy=True), source, relative_db)
        else:
            self._classify_sound(audio, source, relative_db)

    def _classify_sound(self, audio: np.ndarray, source: str, relative_db: float) -> None:
        """One ``sound_type`` event per processed segment: the background of a speech segment or a sound burst."""
        if self.sound_types is None:
            from modules.audio.sound_type import SoundTypeClassifier

            try:
                self.sound_types = SoundTypeClassifier.from_config(self.cfg)
            except Exception as e:
                logger.error(f"Sound types unavailable ({e})")
                self.sound_types = False
        if not self.sound_types:
            return
        started = time.perf_counter()
        result = self.sound_types.classify(audio)
        self.emit("sound_type", {**result.payload(), "source": source,
                                 "duration_sec": round(len(audio) / self.sample_rate, 2),
                                 "relative_db": round(float(relative_db), 1),
                                 "ms": round((time.perf_counter() - started) * 1000, 1)})

    def _loudness(self, segment: np.ndarray, start: float, end: float) -> Optional[float]:
        """:return: how loud a piece of speech was: the 90th percentile of its 30 ms frame levels, dB above this
        microphone's background (None before the background is known) — a shout makes shout-only words count"""
        if self.background.background is None:
            return None
        piece = segment[int(max(0.0, start) * self.sample_rate):int(max(start, end) * self.sample_rate)]
        if piece.size == 0:
            piece = segment
        step = max(1, int(0.03 * self.sample_rate))
        levels = sorted(rms_dbfs(piece[i:i + step]) for i in range(0, max(1, piece.size - step + 1), step))
        if not levels:
            return None
        return self.background.relative(levels[min(len(levels) - 1, int(0.9 * len(levels)))])

    def _danger_words(self, text: str, loudness_db: Optional[float] = None) -> Dict[str, Any]:
        if self.danger_words is None:
            from modules.audio.keywords import DangerWords

            self.danger_words = DangerWords.load(self.config)
        grade, matches = self.danger_words.grade(text, loudness_db)
        return {"grade": grade, "matches": [m.payload() for m in matches[:3]]}

    def _update_state(self, loud: bool, speech: bool, db: Optional[float] = None) -> None:
        now = self.clock()
        if loud and not self._was_loud and now - self._last_sound_event >= self.sound_cooldown_sec:
            self._last_sound_event = now
            self.emit("sound", {"rms_db": round(db, 1), "relative_db": self.background.relative(db),
                                "state": self.state.state})
        self._was_loud = loud
        change = self.state.update(now, self.scene_active, loud, speech)
        if change:
            state, reason = change
            if state == STANDBY:
                self.segmenter.reset()
            self.publish(make_event("system", "mic_state", {"state": state, "reason": reason, "module": self.name},
                                    device_id=self.device_id, location_id=self.location_id))
            logger.info(f"Microphone {state} ({reason})")

    def _submit(self, segment: np.ndarray) -> None:
        duration = round(len(segment) / self.sample_rate, 2)
        with self._lock:
            self.transcriptions += 1
        self.executor.submit(self._transcribe, segment, duration, self.wall_clock(), self.transcriptions)

    def cloud_allowed(self) -> bool:
        """TOD-81: speech of a location in autonomous mode is transcribed locally only. The mode is the location's
        own (its override, else the global one), read per segment: a ``mode_changed`` switch or moving the
        microphone to another location takes effect from the next segment."""
        return location_mode(self.config, self.location_id) != AUTONOMOUS

    def _backend(self) -> str:
        backend = str(self.cfg.get("whisper_backend", "azure"))
        if backend in ("azure", "azure_only") and not self.cloud_allowed():
            return "local"
        return backend

    def _get_transcriber(self):
        """Created on first use (in the Whisper thread), so start-up stays fast; one per backend actually needed."""
        if self.transcriber is not None:
            return self.transcriber
        backend = self._backend()
        key = "local" if backend == "local" else "configured"
        if key not in self._transcribers:
            from modules.audio.whisper_client import create_transcriber

            config = self.config
            if backend == "local" and self.cfg.get("whisper_backend", "azure") != "local":
                config = {**self.config, "audio": {**self.config.get("audio", {}),
                                                   "mic": {**self.cfg, "whisper_backend": "local"}}}
            try:
                self._transcribers[key] = create_transcriber(config)
            except Exception as e:  # e.g. no Azure keys: keep standby/active + VAD running, just no transcripts
                logger.error(f"Whisper unavailable ({e}); speech segments will not be transcribed")
                self._transcribers[key] = lambda audio, sample_rate: {"text": "", "language": None}
        return self._transcribers[key]

    def _get_speaker(self):
        """SpeakerAnalyzer on the shared identity registry, created in the Whisper thread; None when off."""
        if self.speaker is None:
            from core.identity import registry_from_config
            from modules.audio.speaker import analyzer_from_config

            try:
                registry = registry_from_config(self.config.get("identity", {}), publish=self.publish)
                self.speaker = analyzer_from_config(registry, self.cfg)
                self._attach_linker(registry)
            except Exception as e:  # e.g. speechbrain missing: transcripts keep working, just without a speaker
                logger.error(f"Speaker identification unavailable ({e}); transcripts will have no speaker")
                self.speaker = False
        return self.speaker or None

    def _attach_linker(self, registry) -> None:
        identity = self.config.get("identity", {})
        self.linker = VoiceFaceLinker(registry, self.presence, int(identity.get("link_min_cooccurrences", 3)),
                                      float(identity.get("link_presence_ratio", 0.8)))

    def _warm_up(self) -> None:
        try:
            warm_up = getattr(self._get_transcriber(), "warm_up", None)
            if warm_up:
                warm_up()
        except Exception as e:
            logger.error(f"Whisper warm-up failed: {e}")
        if self.speaker is not False:
            self._get_speaker()

    def _transcribe(self, segment: np.ndarray, duration: float, ended_at: Optional[float] = None,
                    number: Optional[int] = None) -> None:
        """
        :param number: Submission number; a segment with ``whisper_max_backlog`` newer ones already waiting is skipped,
                       so a slow device (local Whisper on the Pi) stays near real time instead of falling behind
        """
        from modules.audio.attribution import Segment, align, iso, whisper_segments

        started = self.wall_clock()
        queued = max(0.0, started - ended_at) if ended_at is not None else 0.0
        backlog = int(self.cfg.get("whisper_max_backlog", 2))
        if number is not None and backlog > 0 and self.transcriptions - number >= backlog:
            logger.warning(f"{self.device_id}: Whisper is {self.transcriptions - number} segments behind: "
                           f"skipping a {duration} s segment (waited {queued:.1f} s)")
            return
        raw = segment                               # TOD-63: loudness of what was said, before any denoising
        if self.cfg.get("denoise"):                 # A4: soft Wiener mask from the noise stage (off by default)
            from modules.audio.noise_stage import wiener_denoise

            clean = wiener_denoise(segment, self.noise.psd, float(self.cfg.get("denoise_min_gain", 0.1)))
            segment = np.clip(clean * 32768.0, -32768, 32767).astype(np.int16)
        segment, gain = normalise_gain(segment, self.asr_target_dbfs, self.asr_max_gain_db)    # TOD-66
        if gain:
            logger.debug(f"{self.device_id}: speech raised by {gain} dB before Whisper")
        asr_started = time.monotonic()
        try:
            result = self._get_transcriber()(segment, self.sample_rate)
        except Exception as e:
            logger.error(f"{self.device_id}: Whisper failed for a {duration} s segment: {e}")
            return
        asr_sec = time.monotonic() - asr_started
        segments = whisper_segments(result, duration)
        if not segments:
            logger.info(f"{self.device_id}: Whisper ({result.get('backend') or 'local'}, {asr_sec:.1f} s) heard no "
                        f"speech in a {duration:.1f} s segment (speech {speech_level_dbfs(raw):.0f} dBFS before the "
                        f"gain of {gain} dB, waited {queued:.1f} s in the queue)")
            self._save_rejected(raw, segment, duration)
            if self.health_publisher is not None:      # F23: the VAD sent a segment Whisper found no speech in
                self.emit("trust_evidence", {"channel": "vad", "kind": "mic", "verdict": "refute",
                                             "reason": f"Whisper не почув мови у {duration:.1f} с сегменті"})
            return
        chunk_start = (ended_at or self.wall_clock()) - duration
        speaker_started = time.monotonic()
        diarization = self._diarize(segment, duration)
        speaker_sec = time.monotonic() - speaker_started
        # TOD-66: where the time between the end of speech and its text goes (dashboard «Розмова» delay)
        timing = {"queue": round(queued, 2), "asr": round(asr_sec, 2), "speaker": round(speaker_sec, 2),
                  "total": round(self.wall_clock() - (ended_at or started), 2)}
        logger.info(f"{self.device_id}: {duration:.1f} s of speech → text in {timing['total']:.1f} s (queue "
                    f"{timing['queue']:.1f} s, Whisper {result.get('backend') or 'local'} {timing['asr']:.1f} s, "
                    f"speaker {timing['speaker']:.1f} s)")
        if diarization is None:
            attributed = [Segment(s.start, s.end, s.text) for s in segments]
        else:
            attributed = align(segments, diarization.turns)
            self._link_voices(diarization, chunk_start)
        base = {"language": result.get("language"), "backend": result.get("backend"),
                "device_id": self.device_id, "location_id": self.location_id}
        for piece in attributed:
            payload = {"text": piece.text, **base, "duration_sec": round(piece.end - piece.start, 2),
                       "start": iso(chunk_start + piece.start), "end": iso(chunk_start + piece.end),
                       "timing_sec": timing}
            if piece.confidence is not None:
                payload["asr_confidence"] = piece.confidence
            loudness = self._loudness(raw, piece.start, piece.end)
            if loudness is not None:
                payload["loudness_db"] = loudness                           # TOD-63: dB above the background
            payload["danger_words"] = self._danger_words(piece.text, loudness)    # A4: graded danger words
            if piece.overlap:
                payload["speaker_overlap"] = True
            if diarization is not None:
                who = diarization.speaker(piece.cluster)
                payload.update(person_id=who.person_id, speaker_name=who.name, speaker_score=who.score,
                               speaker_status=who.status)
            event = self.emit("speech", payload)
            self.last_text, self.last_text_at = piece.text[:120], payload["end"]
            self._log_transcript(event)

    def _save_rejected(self, raw: np.ndarray, sent: np.ndarray, duration: float) -> None:
        """TOD-66 diagnostics (``audio.mic.debug_dir``, off by default): a segment Whisper heard no speech in is kept
        as two WAV files — as recorded and as sent to Whisper (after the gain) — to listen to what the microphone
        delivers. At most ``debug_keep`` pairs per microphone (the oldest are deleted)."""
        directory = self.cfg.get("debug_dir")
        if not directory:
            return
        try:
            import glob
            import os

            import soundfile as sf

            folder = os.path.join(directory, self.device_id)
            os.makedirs(folder, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            sf.write(os.path.join(folder, f"{stamp}_{duration:.1f}s_raw.wav"), raw, self.sample_rate)
            sf.write(os.path.join(folder, f"{stamp}_{duration:.1f}s_sent.wav"), sent, self.sample_rate)
            files = sorted(glob.glob(os.path.join(folder, "*.wav")))
            for old in files[:max(0, len(files) - 2 * int(self.cfg.get("debug_keep", 20)))]:
                os.remove(old)
        except Exception as e:                      # diagnostics never stop the microphone
            logger.warning(f"{self.device_id}: rejected segment not saved: {e}")

    def _diarize(self, segment: np.ndarray, duration: float):
        """:return: ``speaker.Diarization`` or None (speaker identification off / failed)"""
        analyzer = self._get_speaker() if self.speaker is not False else None
        if analyzer is None:
            return None
        try:
            started = time.monotonic()
            diarization = analyzer.analyze(segment, self.sample_rate)
            logger.debug(f"Diarized {duration:.1f} s in {time.monotonic() - started:.2f} s: "
                         f"{len(diarization.speakers)} speaker(s), {len(diarization.turns)} turn(s)")
            return diarization
        except Exception as e:
            logger.error(f"Speaker identification failed: {e}")
            return None

    def _link_voices(self, diarization, chunk_start: float) -> None:
        """Feeds the voice ↔ face linker once per speaker of the chunk (its longest turn)."""
        if self.linker is None:
            return
        for cluster, who in diarization.speakers.items():
            turns = [t for t in diarization.turns if t.cluster == cluster]
            if who.person_id is None or not turns:
                continue
            longest = max(turns, key=lambda t: t.end - t.start)
            with self._lock:
                linked = self.linker.on_segment(who.person_id, self.location_id, chunk_start + longest.start,
                                                chunk_start + longest.end)
            if linked is not None:
                who.person_id, who.name = linked.payload["person_id"], linked.payload["display_name"]
                who.status = "known" if self.speaker.registry.is_known(who.person_id) else "unknown"
                logger.info(f"Voice linked to {who.name} (alone in view while speaking)")

    def _log_transcript(self, event) -> None:
        if not self.cfg.get("transcript_log", True):
            return
        if self.transcript_log is None:
            from modules.audio.attribution import TranscriptLog

            log_cfg = self.config.get("logging", {})
            registry = getattr(self.speaker, "registry", None) if self.speaker else None
            self.transcript_log = TranscriptLog(log_cfg.get("dir", "logs"), log_cfg.get("max_total_mb", 2048),
                                                resolve_name=(lambda pid, name: registry.name(pid, name))
                                                if registry is not None else None)
        try:
            self.transcript_log.write(event)
        except OSError as e:
            logger.error(f"Transcript log not written: {e}")

    def _open_source(self) -> None:
        try:
            self.frame_source.open()
            self._source_ok = True
            self._last_frame_at = self.clock()
            logger.info(f"{self.device_id}: microphone opened ({self.cfg.get('device') or 'default input'})")
        except Exception as e:
            self._source_ok = False
            self._next_open = self.clock() + 10
            logger.error(f"{self.device_id}: cannot open microphone {self.cfg.get('device') or 'default input'!r}: "
                         f"{e}; retrying in 10 s")
            self._set_signal("open_failed", f"{type(e).__name__}: {e}")


def run(event_queue, control_queue, config):
    """
    Module entry point for the orchestrator (own process).

    :param control_queue: "stop" and forwarded scene_active events
    """
    MicController(event_queue, control_queue, config).run()
