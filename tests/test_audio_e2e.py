"""TOD-66: the sound module end to end — audio frames → microphone controller → Whisper → loudness, words → R3, plus
the failures that must never be silent (no signal, microphone that does not open, a crashing module)."""
import os
import queue
import shutil
import subprocess
import sys

import numpy as np
import pytest

from core.events import Event, make_event
from modules.audio.mic_controller import MicController, normalise_gain, rms_dbfs, speech_level_dbfs
from tests.test_mic_controller import Clock, ScriptedMic

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
RATE, FRAME = 16000, 480


def tone(seconds: float, dbfs: float, seed: int = 0) -> np.ndarray:
    """a speech-like test signal (harmonics of 150 Hz with an envelope) at ``dbfs``"""
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 6)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    x = x / np.sqrt(np.mean(x ** 2)) * 32768 * 10 ** (dbfs / 20)
    return np.clip(x, -32768, 32767).astype(np.int16)


def room(seconds: float, dbfs: float = -65, seed: int = 1) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=int(seconds * RATE))
    return (x / np.sqrt(np.mean(x ** 2)) * 32768 * 10 ** (dbfs / 20)).astype(np.int16)


def controller(transcriber, vad=lambda frame: rms_dbfs(frame) > -58, **mic):
    cfg = {"audio": {"mic": {"transcript_log": False, "sound_type_classifier": False, "idle_timeout_sec": 15,
                             "sound_threshold_db": -45, "device_id": "mic-test", **mic}},
           "lexicon": {"db": None, "seed": os.path.join(REPO, "data", "lexicon")}}
    clock, mic_source = Clock(), ScriptedMic()
    c = MicController(queue.Queue(), queue.Queue(), cfg, frame_source=mic_source, vad=vad, transcriber=transcriber,
                      clock=clock)
    c.setup()
    return c, mic_source, clock


def play(c, mic_source, clock, audio: np.ndarray) -> None:
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        mic_source.pending = [audio[i:i + FRAME]]
        c.step()
        clock.now += FRAME / RATE


def events(c):
    c.executor.shutdown(wait=True)
    out = []
    while True:
        try:
            out.append(Event.from_json(c.event_queue.get_nowait()))
        except queue.Empty:
            return out


class WhisperLike:
    """Answers like local Whisper did on the laptop: nothing for speech quieter than −45 dBFS (TOD-66 root cause)."""

    def __init__(self, text: str):
        self.text, self.levels = text, []

    def __call__(self, audio, sample_rate):
        level = speech_level_dbfs(audio)
        self.levels.append(level)
        return {"text": self.text if level > -45 else "", "language": "uk"}


# --- the fix: quiet speech is raised before Whisper -----------------------------------------------------------------

def test_normalise_gain_raises_quiet_speech_only():
    quiet = tone(1.0, -55)
    raised, gain = normalise_gain(quiet, -20, 40)
    assert gain == pytest.approx(-20 - speech_level_dbfs(quiet), abs=0.2) and gain > 30     # the loud part → −20
    assert speech_level_dbfs(raised) == pytest.approx(-20, abs=0.5)
    loud = tone(1.0, -15)
    same, gain = normalise_gain(loud, -20, 40)
    assert gain == 0 and same is loud                                  # never lowered
    _, capped = normalise_gain(tone(1.0, -80), -20, 40)
    assert capped == 40                                                # at most max_gain_db


def test_quiet_speech_reaches_whisper_loud_enough_and_gives_text():
    whisper = WhisperLike("Пожежа!")
    c, mic_source, clock = controller(whisper)
    play(c, mic_source, clock, np.concatenate([room(6), tone(1.5, -55) + room(1.5, seed=2), room(2)]))
    speech = [e for e in events(c) if e.type == "speech"]
    assert whisper.levels and whisper.levels[0] > -25                  # raised from −55 dBFS
    assert speech and speech[0].payload["text"] == "Пожежа!"
    assert speech[0].payload["danger_words"]["grade"] == 1.0
    assert c.heartbeat_payload()["last_text"] == "Пожежа!" and c.heartbeat_payload()["signal"] == "ok"


def test_without_the_gain_the_same_audio_gave_nothing():
    whisper = WhisperLike("Пожежа!")
    c, mic_source, clock = controller(whisper, asr_max_gain_db=0)      # the behaviour before TOD-66
    play(c, mic_source, clock, np.concatenate([room(6), tone(1.5, -55) + room(1.5, seed=2), room(2)]))
    speech = [e for e in events(c) if e.type == "speech"]          # waits for the Whisper thread
    assert whisper.levels and whisper.levels[0] < -45 and not speech


@pytest.mark.parametrize("dbfs, level", [(-15, "HH"), (-45, "H")])
def test_audio_file_through_the_full_pipeline_gives_r3(dbfs, level):
    """«Пожежа!» shouted (−15 dBFS in a −65 dBFS room, ≈ +50 dB) → R3 HH; said at a normal voice → H"""
    import yaml

    from modules.hfs.v2.acoustic import AcousticSubsystem

    c, mic_source, clock = controller(WhisperLike("Пожежа!"))
    play(c, mic_source, clock, np.concatenate([room(6), tone(1.2, dbfs), room(2)]))
    produced = events(c)
    (speech,) = [e for e in produced if e.type == "speech"]
    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["lexicon"] = {**cfg["lexicon"], "db": None, "seed": os.path.join(REPO, "data", "lexicon")}
    acoustic = AcousticSubsystem.from_files(V2, cfg)
    for event in produced:
        acoustic.observe(event, 1.0)
    result = acoustic.evaluate(speech.location_id, 1.0)
    assert result["inputs"]["t_threat"] == pytest.approx(0.818, abs=1e-3)   # d(пожежа)
    assert result["inputs"]["l_loudness"] > 0
    assert speech.payload["loudness_db"] > (30 if level == "HH" else 10)
    assert result["r3"]["term"] == level, result


@pytest.mark.skipif(not (os.environ.get("AUDIO_E2E_WHISPER") and shutil.which("say") and shutil.which("afconvert")),
                    reason="real Whisper: AUDIO_E2E_WHISPER=1 on macOS (say, afconvert, local faster-whisper model)")
def test_real_whisper_hears_quiet_synthetic_speech(tmp_path):
    import soundfile as sf

    from modules.audio.whisper_client import local_transcriber

    subprocess.run(["say", "-v", "Lesya", "-o", str(tmp_path / "s.aiff"), "Пожежа! Допоможіть, тут горить кухня"],
                   check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_path / "s.aiff"),
                    str(tmp_path / "s.wav")], check=True)
    pcm, _ = sf.read(tmp_path / "s.wav", dtype="int16")
    quiet = (pcm.astype(np.float64) / np.sqrt(np.mean(pcm.astype(np.float64) ** 2)) * 32768 * 10 ** (-50 / 20))
    whisper = local_transcriber({"audio": {"mic": {"local_model": "base", "languages": ["uk", "en"]}}})
    c, mic_source, clock = controller(whisper, vad=None)                 # the real WebRTC VAD
    play(c, mic_source, clock, np.concatenate([room(6), quiet.astype(np.int16) + room(len(pcm) / RATE, seed=3),
                                               room(2)]))
    speech = [e for e in events(c) if e.type == "speech"]
    assert speech and speech[0].payload["danger_words"]["grade"] == 1.0, [e.payload["text"] for e in speech]


def test_rejected_segments_are_kept_for_diagnostics_when_asked(tmp_path):
    c, mic_source, clock = controller(WhisperLike(""), debug_dir=str(tmp_path), debug_keep=1)
    for _ in range(2):
        play(c, mic_source, clock, np.concatenate([room(6), tone(1.0, -40), room(2)]))
    events(c)
    files = sorted(p.name for p in (tmp_path / "mic-test").iterdir())
    assert len(files) == 2 and files[0].endswith("_raw.wav") and files[1].endswith("_sent.wav")


def test_speech_event_says_where_the_time_went():
    c, mic_source, clock = controller(WhisperLike("Пожежа!"))
    play(c, mic_source, clock, np.concatenate([room(6), tone(1.2, -30), room(2)]))
    (speech,) = [e for e in events(c) if e.type == "speech"]
    timing = speech.payload["timing_sec"]
    assert set(timing) == {"queue", "asr", "speaker", "total"} and timing["asr"] >= 0


# --- no silent failure ---------------------------------------------------------------------------------------------

def test_no_audio_frames_marks_the_microphone_no_signal_and_recovers():
    c, mic_source, clock = controller(WhisperLike(""), no_signal_sec=10)
    play(c, mic_source, clock, room(1))
    for _ in range(400):                                             # 12 s without a single frame
        mic_source.pending = []
        c.step()
        clock.now += 0.03
    health = [e for e in events(c) if e.type == "device_health"]
    assert health and "no_signal" in health[-1].payload["failing"]
    assert c.heartbeat_payload()["signal"] == "no_signal"
    c.executor = None
    c.setup()
    play(c, mic_source, clock, room(0.5))
    back = [e for e in events(c) if e.type == "device_health"]
    assert back and back[-1].payload["failing"] == {} and c.heartbeat_payload()["signal"] == "ok"


def test_a_microphone_that_does_not_open_is_reported():
    class Broken(ScriptedMic):
        def open(self):
            raise OSError("Invalid number of channels")

    cfg = {"audio": {"mic": {"transcript_log": False, "device": "Minnor Microphone", "device_id": "mic-x"}}}
    c = MicController(queue.Queue(), queue.Queue(), cfg, frame_source=Broken(), vad=lambda f: False,
                      transcriber=lambda a, r: {"text": ""}, clock=Clock())
    c.setup()
    c.step()
    (health,) = [e for e in events(c) if e.type == "device_health"]
    failing = health.payload["failing"]
    assert "open_failed" in failing and "channels" in failing["open_failed"]["detail"]
    assert c.heartbeat_payload()["signal"] == "open_failed"


def test_hfs_excludes_a_microphone_without_signal():
    from modules.hfs.worker import EXCLUDING_CHECKS

    assert {"no_signal", "open_failed"} <= set(EXCLUDING_CHECKS)


def test_a_crashing_module_reports_why():
    from core.module import BaseModule

    class Crashing(BaseModule):
        name = "hfs"

        def setup(self):
            import ahocorasick_that_is_not_installed  # noqa: F401

    q = queue.Queue()
    with pytest.raises(ModuleNotFoundError):
        Crashing(q, queue.Queue(), {}).run()
    alert = Event.from_json(q.get_nowait())
    assert alert.type == "alert" and alert.payload["reason"] == "module_error" and alert.payload["module"] == "hfs"
    assert "ahocorasick_that_is_not_installed" in alert.payload["error"] and sys.executable in alert.payload["hint"]


def test_start_up_check_names_missing_packages(tmp_path):
    from core.requirements_check import missing_packages, requirement_names

    path = tmp_path / "requirements.txt"
    path.write_text("numpy<2.0.0  # pinned\nPyYAML~=6.0\n-r other.txt\nsurely-not-installed-pkg==1.0\n")
    assert requirement_names(str(path)) == ["numpy", "PyYAML", "surely-not-installed-pkg"]
    assert missing_packages(str(path)) == ["surely-not-installed-pkg"]
    assert missing_packages(os.path.join(REPO, "requirements.txt")) == []          # this test environment


def test_phrases_are_found_without_pyahocorasick(monkeypatch):
    from modules.audio.lexicon import Lexicon

    seed = os.path.join(REPO, "data", "lexicon")
    text = "Викличте швидку, у нього ніж, хтось вліз"
    expected = Lexicon.load(db=None, seed=seed).score(text)
    monkeypatch.setitem(sys.modules, "ahocorasick", None)              # import fails like in the other venv
    fallback = Lexicon.load(db=None, seed=seed)
    assert fallback.compiled.automaton is None and fallback.score(text) == expected


def test_speech_and_audio_events_reach_the_hfs_in_both_modes():
    """the HFS module subscribes to the microphone events whatever the mode (TOD-66 check 3)"""
    from core.orchestrator import DEFAULT_MODULES

    forwarded = DEFAULT_MODULES["hfs"][2]
    assert {"speech", "audio_level"} <= set(forwarded)
    assert make_event("audio", "speech", {"text": "x"}, location_id="a", device_id="m").type == "speech"
