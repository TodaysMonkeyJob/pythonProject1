"""Top level R from R1, R2, R3 (one system, three inputs, 64 rules) and the V2 hierarchy in the HFS module."""
import itertools
import os
import random
from datetime import datetime

import pytest

from core.events import make_event
from modules.hfs.v2.hierarchy import Hierarchy
from modules.hfs.v2.top import CELL_RULES, TopLevelV2, non_overestimating_cell

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
LEVELS = ["L", "M", "H", "HH"]
POINT = {"L": 0.0, "M": 1 / 3, "H": 2 / 3, "HH": 1.0}        # pass_up: a subsystem fully at a level


def top(**kwargs):
    return TopLevelV2(Hierarchy(V2), V2, **kwargs)


def nodes(*terms):
    return {k: None if t is None else {"value": POINT[t], "term": t, "value_up": POINT[t]}
            for k, t in zip(("r1", "r2", "r3"), terms, strict=True)}


# the marked slices (TOD-69, read by colour): rows R2 = HH, H, M, L top to bottom; columns R1 = L, M, H, HH
SLICES = {
    "L": ["HH HH HH HH", "H H HH HH", "M M H HH", "L M H HH"],
    "M": ["HH HH HH HH", "H H HH HH", "M H H HH", "M M H HH"],
    "H": ["HH HH HH HH", "HH HH HH HH", "H H HH HH", "H H HH HH"],
    "HH": ["HH HH HH HH"] * 4,
}


def test_one_system_with_three_inputs_and_64_rules():
    t = top()
    assert t.table_name == "non_overestimating"                                          # the default of top.yaml
    assert set(t.fis.inputs) == {"r1", "r2", "r3"} and t.rules_count() == 64
    rule = t.fis.rules("non_overestimating")[0]["text"]
    assert rule.startswith("IF r1 IS L AND r2 IS L AND r3 IS L THEN r IS")
    with pytest.raises(ValueError):
        top(top_table="conservative")


def test_non_overestimating_table_matches_the_slices_and_the_rule():
    t = top(top_table="non_overestimating")
    for r3, rows in SLICES.items():
        for r2, row in zip(reversed(LEVELS), rows, strict=True):
            for r1, expected in zip(LEVELS, row.split(), strict=True):
                assert t.cell(r1, r2, r3) == expected == non_overestimating_cell(r1, r2, r3), (r1, r2, r3)


@pytest.mark.parametrize("table", ["non_overestimating", "additive"])
def test_tables_are_symmetric_and_follow_their_rule(table):
    t = top(top_table=table)
    rule = CELL_RULES[table]
    for combo in itertools.product(LEVELS, repeat=3):
        assert {t.cell(*p) for p in itertools.permutations(combo)} == {rule(*combo)}, combo
        assert t.combine(nodes(*combo))["term"] == rule(*combo), combo


def test_firing_strength_is_the_min_of_three_conditions():
    t = top()
    out = t.infer({"r1": 0.5, "r2": 0.2, "r3": 0.9})
    degrees = {k: t.fis.output.degrees(v) for k, v in {"r1": 0.5, "r2": 0.2, "r3": 0.9}.items()}
    for f in out["fired"]:
        a, b, c = f["id"].split("/")
        assert f["strength"] == pytest.approx(min(degrees["r1"][a], degrees["r2"][b], degrees["r3"][c]), abs=1e-4)
    assert len(out["fired"]) == 8                                                 # 2 × 2 × 2 terms overlap


def test_the_non_overestimating_table_is_milder_than_the_additive():
    sup, add = top(top_table="non_overestimating"), top(top_table="additive")
    assert sup.cell("M", "M", "L") == "M" and add.cell("M", "M", "L") == "H"
    assert sup.cell("H", "M", "L") == "H" and add.cell("H", "M", "L") == "HH"
    assert sup.cell("M", "M", "M") == "H" and add.cell("M", "M", "M") == "HH"
    order = {t: i for i, t in enumerate(LEVELS)}
    assert all(order[sup.cell(*c)] <= order[add.cell(*c)] for c in itertools.product(LEVELS, repeat=3))


def test_symmetric_between_the_levels():
    t = top()
    random.seed(7)
    for _ in range(100):
        x = [random.random() for _ in range(3)]
        values = [t.combine({k: {"value": v, "term": "L", "value_up": v}
                             for k, v in zip(("r1", "r2", "r3"), p, strict=True)})["overall"]
                  for p in itertools.permutations(x)]
        assert max(values) - min(values) < 1e-9


def test_missing_partial_and_decision_record():
    t = top()
    assert t.combine(nodes(None, None, None)) is None
    out = t.combine(nodes("M", None, "H"))
    assert out["partial"] and out["missing"] == ["r2"] and out["term"] == "H"     # M, (none = L), H → H
    full = t.combine(nodes("M", "L", "H"))
    assert full["r"]["term"] == "H" and full["level"] == "high" and "r12" not in full
    text = full["chain_text"]
    assert "повітря R1 — помірний" in text and "R = високий" in text and "R12" not in text
    assert full["fired"]["r"] and "без даних: відео R2" in out["chain_text"]


def test_missing_policies():
    """TOD-72 (T3): a sensor the location does not have vs one that failed"""
    assert top().missing_policy == {"not_installed": "absent_L", "failed": "absent_L"}        # top.yaml default
    absent = top().combine(nodes("M", None, "M"), failed=["r2"])
    assert absent["failed"] == ["r2"] and absent["sensor_fault"] and "unknown_corridor" not in absent
    assert "збій сенсора: відео R2" in absent["chain_text"] and "без даних" not in absent["chain_text"]
    two = top(missing_policy={"not_installed": "two_input_table"}).combine(nodes("M", None, "M"))
    assert two["overall"] == top().combine(nodes("M", None, "M"))["overall"] and two["term"] == "M"   # = slice at L
    unknown = top(missing_policy={"failed": "unknown_corridor"}).combine(nodes("M", None, "M"), failed=["r2"])
    lo, hi = unknown["unknown_corridor"]
    assert lo == pytest.approx(absent["overall"], abs=0.02) and hi >= 0.85      # R2 unknown in [L, HH] → up to HH
    assert unknown["overall"] == lo and unknown["sensor_fault"] and "рішення за нижньою межею" in unknown["chain_text"]
    with pytest.raises(ValueError):
        top(missing_policy={"failed": "guess"})


def test_failed_sensor_is_told_from_a_missing_one():
    from modules.hfs.v2.system import HierarchicalFuzzySystemV2

    clock = Clock()
    devices = [{"device_id": "cam", "kind": "camera", "location_id": "lab", "status": "offline"},
               {"device_id": "nh3", "kind": "gas", "location_id": "lab", "status": "online"}]
    system = HierarchicalFuzzySystemV2({"hfs": {"version": "v2", "it2": False}}, clock=clock,
                                       devices=lambda: devices, local_now=lambda: datetime(2026, 12, 2, 2, 0))
    system.observe(ev("gas", "gas_reading", {"gas": "ammonia", "concentration": 100, "unit": "ppm"}, "nh3"))
    [payload] = system.tick()
    assert payload["failed"] == ["r2"] and payload["sensor_fault"]             # the camera exists but sends nothing
    assert set(payload["missing"]) == {"camera", "audio"}                        # no microphone: not installed


def test_safety_invariant_on_top():
    t = top()
    safety = {"critical": True, "explosive": True, "text": "Ацетон 3 об.% — 120 % від критичного рівня"}
    out = t.combine(nodes("L", "L", "L"), safety)
    assert out["term"] == "HH" and out["safety_applied"] and out["explosive"] and out["overall"] >= 0.889
    assert out["safety_overruled"]["before"]["term"] == "L" and "піднято до критичного" in out["chain_text"]


# --- the V2 hierarchy in the HFS module -----------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def ev(source, type_, payload, device):
    return make_event(source, type_, payload, location_id="lab", device_id=device)


def v2_system(clock):
    from modules.hfs.v2.system import HierarchicalFuzzySystemV2

    config = {"hfs": {"version": "v2", "it2": False}}
    return HierarchicalFuzzySystemV2(config, clock=clock, local_now=lambda: datetime(2026, 12, 2, 2, 0))


def test_hfs_v2_publishes_the_chain():
    clock = Clock()
    system = v2_system(clock)
    system.observe(ev("gas", "gas_reading", {"gas": "ammonia", "concentration": 100, "unit": "ppm"}, "nh3"))
    system.observe(ev("camera", "person_identified", {"track_id": 1, "identity": "unknown_2", "person_id": "p2"},
                      "cam"))
    system.observe(ev("camera", "motion_level", {"intensity": 0.6}, "cam"))
    system.observe(ev("audio", "audio_level", {"intensity_db": 30.0, "background_db": -50.0}, "mic"))
    system.observe(ev("audio", "speech", {"text": "Допоможіть!"}, "mic"))
    [payload] = system.tick()
    assert payload["hfs_version"] == "v2" and payload["location_id"] == "lab"
    assert payload["level"] == "critical" and payload["overall"] == payload["v2"]["r"]["value"]
    assert payload["subsystems"]["camera"]["term"] == "HH"                         # strangers moving at night
    assert set(payload["fired_rules_by_level"]) == {"gas", "camera", "audio", "top"}
    assert "R = " in payload["explanation"] and "R12" not in payload["explanation"] and not payload["missing"]
    assert "escalation" not in payload                                             # TOD-51 is V1 only
    from modules.hfs.worker import rules_versions
    assert set(rules_versions(system)) == {"air_lower", "r1", "video", "acoustic", "top"}


def test_hfs_v2_gas_only_partial_and_safety():
    clock = Clock()
    system = v2_system(clock)
    system.observe(ev("gas", "gas_reading", {"gas": "acetone", "concentration": 3.0, "unit": "vol_pct"}, "g"))
    [payload] = system.tick()
    assert payload["partial"] and payload["missing"] == ["camera", "audio"]
    assert payload["level"] == "critical" and payload["explosive"]


def test_hfs_module_picks_the_version(monkeypatch):
    import types

    import core.locations
    from modules.hfs.v2.system import HierarchicalFuzzySystemV2
    from modules.hfs.worker import HFSModule, HierarchicalFuzzySystem

    class FakeRegistry:                                   # no data/devices.db in tests
        def __init__(self, path):
            self.devices = types.SimpleNamespace(list_devices=lambda: [])

        def rules(self, location_id):
            return {}

        def name(self, location_id):
            return location_id

    monkeypatch.setattr(core.locations, "LocationRegistry", FakeRegistry)
    for version, cls in (("v2", HierarchicalFuzzySystemV2), ("v1", HierarchicalFuzzySystem)):
        module = HFSModule(None, None, {"hfs": {"version": version, "it2": False}})
        module.setup()
        assert type(module.system) is cls, version


def test_top_compare_pack(tmp_path):
    import json

    from tools.top_compare import main

    assert main(["--out", str(tmp_path), "--points", "11", "--grid3", "6", "--no-scenarios"]) == 0
    for name in ("README.md", "summary.json", "surface_non_overestimating_r1_r2.png", "surface_additive_r1_r2.png",
                 "difference_r1_r2.png", "cube_non_overestimating.png", "slices_additive.png"):
        assert (tmp_path / name).is_file(), name
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["differ"] == 13 and summary["symmetry"] == {"non_overestimating": 0.0, "additive": 0.0}
    assert summary["difference"]["min"] >= 0
    assert summary["table_monotonic"] == {"non_overestimating": True, "additive": True}
