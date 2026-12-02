"""
V2-3 (TOD-59) video subsystem of the V2 hierarchy: camera events → the inputs of R2 (``config/fuzzy/v2/video.yaml``).

The evidence is kept by the V1 camera subsystem (``modules/hfs/camera.py``), reused unchanged — person detection,
face recognition against the known-persons registry and the adaptive background model:

* ``p_unknown`` = N_unknown / N_total of the persons in view of the location's cameras (0 when nobody is there; a
  face undecided for ``hfs.camera.unidentified_after_sec`` counts as unknown);
* ``m_motion`` = the moving share of the frame after background removal: ``motion_level`` of the adaptive MOG2
  detector (illumination jumps re-learnt, per-cell noise of foliage masked), the busiest camera of the location;
  without it the area of the motion in progress;
* ``activ`` — crisp, not fuzzified. With ``activ_meaning: people_expected`` (the spec's tables) ACTIV = true inside
  the location's activity schedule (``activity_hours`` / ``activity_days`` / ``object_type`` preset), unless the
  location rule ``activ`` (true | false) fixes it; ``armed`` flips it (true = nobody should be there).

No camera in the location (none online, no camera event within ``stale_sec``) → the inputs are unknown and R2 gives
no value (the upper level is ``partial``).
"""
import os
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import yaml

from core.events import Event
from core.fuzzy.table import V2_DIR
from modules.hfs.camera import CameraSubsystem
from modules.hfs.v2.hierarchy import Hierarchy

MEANINGS = ("people_expected", "armed")


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return None                                            # "auto", missing: the schedule decides


class VideoInputs:
    """Per-location inputs of R2 from the camera events."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, activ_meaning: str = "people_expected",
                 rules: Callable[[str], Dict[str, Any]] = lambda location_id: {},
                 local_now: Callable[[], datetime] = datetime.now, camera: Optional[CameraSubsystem] = None,
                 **kwargs):
        """
        :param config: full config (``hfs.camera``: unidentified_after_sec, schedules, stale_sec …)
        :param activ_meaning: people_expected (ACTIV = true when people are expected) | armed (the opposite)
        :param rules: location_id → location rules (activity_hours / activity_days / object_type / activ)
        """
        if activ_meaning not in MEANINGS:
            raise ValueError(f"activ_meaning must be one of {MEANINGS}, got {activ_meaning!r}")
        self.activ_meaning, self.rules = activ_meaning, rules
        self.camera = camera or CameraSubsystem(config or {}, rules=rules, local_now=local_now, **kwargs)

    def wants(self, event: Event) -> bool:
        return self.camera.wants(event)

    def observe(self, event: Event, now: float) -> None:
        self.camera.observe(event, now)

    def forget_device(self, device_id: str) -> None:
        self.camera.forget_device(device_id)

    def people_expected(self, location_id: str) -> Dict[str, Any]:
        """:return: {expected, source}: the location rule ``activ`` if set, else its activity schedule"""
        fixed = parse_bool((self.rules(location_id) or {}).get("activ"))
        if fixed is not None:
            return {"expected": fixed, "source": "location rule activ"}
        return {"expected": self.camera.activity_time(location_id) < 0, "source": "activity schedule"}

    def activ(self, location_id: str) -> Dict[str, Any]:
        """:return: {activ, people_expected, source}"""
        expected = self.people_expected(location_id)
        value = expected["expected"] if self.activ_meaning == "people_expected" else not expected["expected"]
        return {"activ": value, "people_expected": expected["expected"], "source": expected["source"]}

    def inputs(self, location_id: str, now: float, available: bool = False) -> Dict[str, Any]:
        """
        :param available: an online camera in the location (else only fresh camera events count)
        :return: {p_unknown, m_motion (None when there is no camera data), activ, persons, activ_source}
        """
        switch = self.activ(location_id)
        known = available or self.camera.recent(location_id, now)
        unknown, total = self.camera.counts(location_id, now)
        return {"p_unknown": (round(unknown / total, 4) if total else 0.0) if known else None,
                "m_motion": self.camera.motion_intensity(location_id, now) if known else None,
                "activ": switch["activ"], "people_expected": switch["people_expected"],
                "activ_source": switch["source"], "persons": {"unknown": unknown, "total": total}}


class VideoSubsystem:
    """R2 of one location: the video node of the V2 hierarchy with the ACTIV switch."""

    def __init__(self, hierarchy: Hierarchy, inputs: VideoInputs):
        self.hierarchy, self.inputs = hierarchy, inputs

    @classmethod
    def from_files(cls, directory: Optional[str] = None, config: Optional[Dict[str, Any]] = None,
                   **kwargs) -> "VideoSubsystem":
        """``activ_meaning`` comes from ``video.yaml``; kwargs go to ``VideoInputs`` (rules, local_now, clock)"""
        directory = directory or V2_DIR
        with open(os.path.join(directory, "video.yaml"), encoding="utf-8") as f:
            meaning = (yaml.safe_load(f) or {}).get("activ_meaning", "people_expected")
        return cls(Hierarchy(directory), VideoInputs(config, meaning, **kwargs))

    def observe(self, event: Event, now: float) -> None:
        if self.inputs.wants(event):
            self.inputs.observe(event, now)

    def evaluate(self, location_id: str, now: float, available: bool = False) -> Dict[str, Any]:
        """:return: {inputs, r2: result or None (no camera data)}; r2 carries ``switch`` {activ: …}"""
        inputs = self.inputs.inputs(location_id, now, available)
        measured = {"p_unknown": inputs["p_unknown"], "m_motion": inputs["m_motion"]}
        nodes = self.hierarchy.evaluate(measured, {"activ": inputs["activ"]})
        return {"inputs": inputs, "r2": nodes.get("r2")}
