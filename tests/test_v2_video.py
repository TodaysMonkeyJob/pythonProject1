"""V2-3 (TOD-59): video subsystem R2 — share of unidentified persons × motion intensity, switched by ACTIV."""
import os
from datetime import datetime

import pytest

from core.events import make_event
from core.fuzzy.table import TableFIS
from modules.hfs.v2.video import VideoInputs, VideoSubsystem, parse_bool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
NOON, NIGHT = datetime(2026, 12, 2, 12, 0), datetime(2026, 12, 2, 2, 0)     # default activity hours 08:00–19:00


def ev(type_, payload, location="lab", device="cam-1"):
    return make_event("camera", type_, payload, location_id=location, device_id=device)


def video(at=NOON, rules=None, **kwargs):
    return VideoSubsystem.from_files(V2, {}, local_now=lambda: at, rules=lambda loc: (rules or {}), **kwargs)


def fis():
    return TableFIS.load(os.path.join(V2, "video.yaml"))


def test_24_rules_with_8_common():
    rules = fis().rules()
    assert len(rules) == 24
    assert sum(r["common"] for r in rules) == 8
    assert sum(r["switch"] == "true" for r in rules) == 8 and sum(r["switch"] == "false" for r in rules) == 8
    assert all("activ IS" not in r["text"] for r in rules if r["common"])
    assert len(fis().rules(True)) == 16 and len(fis().rules(False)) == 16    # each table: every cell
    from tools.print_rules import render
    text = render(fis())
    assert "24 rules: 8 common" in text and "**L**" in text


@pytest.mark.parametrize("activ, share, motion, term", [
    (False, 0.0, 0.6, "M"),        # empty room with motion while nobody should be there → at least M
    (False, 1.0, 0.6, "HH"),       # all unknown + HH motion, nobody expected → HH
    (True, 0.0, 0.6, "L"),         # known staff moving in working hours → L
    (True, 1.0, 0.6, "H"),
    (False, 0.0, 0.0, "L"),
])
def test_spec_cases(activ, share, motion, term):
    assert fis().infer({"share": share, "intensity": motion, "activ": activ})["term"] == term


def test_inputs_from_camera_events_and_the_schedule():
    day, night = video(NOON), video(NIGHT)
    for v in (day, night):
        v.observe(ev("person_identified", {"track_id": 1, "identity": "Oleh", "person_id": "p1"}), 0)
        v.observe(ev("motion_level", {"intensity": 0.6}), 0)
    d, n = day.evaluate("lab", 1), night.evaluate("lab", 1)
    assert d["inputs"]["p_unknown"] == 0 and d["inputs"]["m_motion"] == 0.6
    assert d["inputs"]["activ"] is True and d["inputs"]["activ_source"] == "activity schedule"
    assert d["r2"]["term"] == "L" and d["r2"]["switch"] == {"activ": True}     # staff at work
    # nobody expected: a known person moving has share 0 like an empty room → the table's "motion, none" cell M
    assert n["inputs"]["activ"] is False and n["r2"]["term"] == "M"
    night.observe(ev("person_identified", {"track_id": 2, "identity": "unknown_3", "person_id": "p3"}), 2)
    night.observe(ev("person_identified", {"track_id": 1, "identity": "unknown_4", "person_id": "p4"}), 2)
    assert night.evaluate("lab", 3)["inputs"]["p_unknown"] == 1.0
    assert night.evaluate("lab", 3)["r2"]["term"] == "HH"                     # strangers moving at night


def test_no_camera_gives_no_value():
    v = video()
    assert v.evaluate("lab", 0)["r2"] is None
    assert v.evaluate("lab", 0, available=True)["r2"]["term"] == "L"          # camera online, quiet empty room
    v.observe(ev("motion_level", {"intensity": 0.6}), 0)
    assert v.evaluate("lab", 100)["r2"] is None                               # its events went stale


def test_activ_from_location_rule_and_flipped_meaning():
    fixed = video(NIGHT, rules={"activ": True})
    assert fixed.inputs.activ("lab") == {"activ": True, "people_expected": True, "source": "location rule activ"}
    assert video(NIGHT, rules={"activ": "auto"}).inputs.activ("lab")["activ"] is False
    armed = VideoInputs({}, "armed", local_now=lambda: NOON)
    assert armed.activ("lab")["activ"] is False and armed.activ("lab")["people_expected"] is True
    with pytest.raises(ValueError):
        VideoInputs({}, "sometimes")
    assert parse_bool("on") is True and parse_bool("no") is False and parse_bool(None) is None


def test_two_surfaces_one_per_activ(tmp_path):
    from tools.plot_surfaces_v2 import main

    assert main(["--out", str(tmp_path), "--points", "11"]) == 0
    assert (tmp_path / "video_activ_true.png").is_file() and (tmp_path / "video_activ_false.png").is_file()
