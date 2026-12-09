"""
V2-4 (TOD-60) acoustic subsystem of the V2 hierarchy, simplified: microphone events → the two inputs of R3
(``config/fuzzy/v2/acoustic.yaml``).

* ``l_loudness`` — dB above **this microphone's** background: ``audio_level`` events of the microphone controller
  (``modules/audio/intensity.py``; the background is seeded from the microphone's stored calibration, TOD-54, and
  keeps adapting), the loudest fresh microphone of the location; without them the loudest ``sound`` event's
  ``relative_db`` of the window;
* ``t_threat`` — the threat level of a speech fragment (one VAD segment = one ``speech`` event):
  t = Σ danger degree / N_total (``threat_mode: weighted``, default: an ordinary word adds 0) or N_dangerous /
  N_total (``count``, kept for comparison), words of
  the L1 (TOD-63) danger-word lexicon (``modules/audio/lexicon.py``: d = α·S + (1 − α)·I, words and phrases on
  lemmas); the riskiest fragment of the last ``window_sec``.

Not used (V1 inputs dropped by the spec): the background-noise type classifier (``sound_type``) and speaker identity
(``speaker_status``) — ``core.mode.apply_mode`` switches both off in the microphone controller for V2 autonomous
mode. No microphone data (none online, no audio event within ``stale_sec``) → R3 gives no value.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

from core.events import Event
from core.fuzzy.table import V2_DIR
from modules.audio.keywords import THREAT_MODES, DangerWords
from modules.hfs.v2.hierarchy import Hierarchy

EVENT_TYPES = ("audio_level", "sound", "speech")


class AcousticInputs:
    """Per-location loudness and threat level from the microphone events."""

    def __init__(self, words: DangerWords, threat_mode: str = "weighted", window_sec: float = 30.0,
                 level_stale_sec: float = 10.0, stale_sec: float = 30.0):
        if threat_mode not in THREAT_MODES:
            raise ValueError(f"threat_mode must be one of {THREAT_MODES}, got {threat_mode!r}")
        self.words, self.threat_mode = words, threat_mode
        self.window_sec, self.level_stale, self.stale_sec = float(window_sec), float(level_stale_sec), float(stale_sec)
        self.levels: Dict[str, Dict[str, Tuple[float, float]]] = {}      # location → device → (ts, dB above bg)
        self.sounds: Dict[str, List[Tuple[float, str, float]]] = {}       # location → [(ts, device, relative dB)]
        self.fragments: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = {}   # location → [(ts, device, threat)]
        self.last_seen: Dict[str, float] = {}

    def wants(self, event: Event) -> bool:
        return event.type in EVENT_TYPES

    def observe(self, event: Event, now: float) -> None:
        p, loc, device = event.payload, event.location_id, event.device_id
        self.last_seen[loc] = now
        if event.type == "audio_level":
            self.levels.setdefault(loc, {})[device] = (now, float(p.get("intensity_db") or 0.0))
        elif event.type == "sound":
            self.sounds.setdefault(loc, []).append((now, device, float(p.get("relative_db") or 0.0)))
        elif event.type == "speech":
            threat = self.words.threat(p.get("text", ""), self.threat_mode, self.speech_loudness(loc, device, p, now))
            self.fragments.setdefault(loc, []).append((now, device, {**threat, "text": p.get("text", "")}))
        self._prune(loc, now)

    def speech_loudness(self, location_id: str, device: str, payload: Dict[str, Any], now: float) -> Optional[float]:
        """:return: dB above the background of a speech fragment: its own ``loudness_db`` (microphone controller), else
        the device's fresh ``audio_level`` — a shout makes the shout-only words of the lexicon count (TOD-63)"""
        if payload.get("loudness_db") is not None:
            return float(payload["loudness_db"])
        level = (self.levels.get(location_id) or {}).get(device)
        return level[1] if level and now - level[0] <= self.level_stale else None

    def _prune(self, location_id: str, now: float) -> None:
        for store in (self.sounds, self.fragments):
            items = store.get(location_id)
            if items:
                store[location_id] = [item for item in items if now - item[0] <= self.window_sec]

    def forget_device(self, device_id: str) -> None:
        for levels in self.levels.values():
            levels.pop(device_id, None)
        for store in (self.sounds, self.fragments):
            for location_id, items in store.items():
                store[location_id] = [item for item in items if item[1] != device_id]

    def loudness(self, location_id: str, now: float) -> float:
        levels = [v for ts, v in (self.levels.get(location_id) or {}).values() if now - ts <= self.level_stale]
        if levels:
            return round(max(levels), 2)
        sounds = [s[2] for s in self.sounds.get(location_id, []) if now - s[0] <= self.window_sec]
        return round(max(sounds, default=0.0), 2)

    def threat(self, location_id: str, now: float) -> Optional[Dict[str, Any]]:
        """:return: the riskiest speech fragment of the window (None: nobody spoke)"""
        recent = [f[2] for f in self.fragments.get(location_id, []) if now - f[0] <= self.window_sec]
        return max(recent, key=lambda f: f["threat"], default=None)

    def inputs(self, location_id: str, now: float, available: bool = False) -> Dict[str, Any]:
        """
        :param available: an online microphone in the location (else only fresh audio events count)
        :return: {t_threat, l_loudness (None without microphone data), fragment}
        """
        known = available or now - self.last_seen.get(location_id, float("-inf")) <= self.stale_sec
        fragment = self.threat(location_id, now) if known else None
        return {"t_threat": (fragment["threat"] if fragment else 0.0) if known else None,
                "l_loudness": self.loudness(location_id, now) if known else None,
                "fragment": fragment}


class AcousticSubsystem:
    """R3 of one location: the acoustic node of the V2 hierarchy."""

    def __init__(self, hierarchy: Hierarchy, inputs: AcousticInputs):
        self.hierarchy, self.inputs = hierarchy, inputs

    @classmethod
    def from_files(cls, directory: str = V2_DIR, lexicon: Optional[Dict[str, Any]] = None,
                   threat_mode: Optional[str] = None, words: Optional[DangerWords] = None,
                   **kwargs) -> "AcousticSubsystem":
        """``threat_mode`` / ``window_sec`` from ``acoustic.yaml`` unless given; ``lexicon`` = the config (or its
        ``lexicon`` section) of the danger-word lexicon; kwargs go to ``AcousticInputs``"""
        with open(os.path.join(directory, "acoustic.yaml"), encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
        kwargs.setdefault("window_sec", spec.get("window_sec", 30.0))
        words = words or DangerWords.load(lexicon)
        inputs = AcousticInputs(words, threat_mode or spec.get("threat_mode", "weighted"), **kwargs)
        return cls(Hierarchy(directory), inputs)

    def observe(self, event: Event, now: float) -> None:
        if self.inputs.wants(event):
            self.inputs.observe(event, now)

    def evaluate(self, location_id: str, now: float, available: bool = False) -> Dict[str, Any]:
        """:return: {inputs, r3: result or None (no microphone data)}"""
        inputs = self.inputs.inputs(location_id, now, available)
        nodes = self.hierarchy.evaluate({"t_threat": inputs["t_threat"], "l_loudness": inputs["l_loudness"]})
        return {"inputs": inputs, "r3": nodes.get("r3")}
