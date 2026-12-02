"""V2-5 (TOD-61): top level R from R1, R2, R3 (R1-style table, pairwise) and the V2 hierarchy in the HFS module."""
import itertools
import os
import random
from datetime import datetime

import pytest

from core.events import make_event
from modules.hfs.v2.hierarchy import Hierarchy
from modules.hfs.v2.top import TopLevelV2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
LEVELS = ["L", "M", "H", "HH"]
POINT = {"L": 0.0, "M": 1 / 3, "H": 2 / 3, "HH": 1.0}        # pass_up peaks: a subsystem fully at a level


def top(**kwargs):
    return TopLevelV2(Hierarchy(V2), V2, **kwargs)


def nodes(*terms):
    return {k: None if t is None else {"value": POINT[t], "term": t, "value_up": POINT[t]}
            for k, t in zip(("r1", "r2", "r3"), terms, strict=True)}


@pytest.mark.parametrize("composition", ["chain", "joint"])
def test_additive_order_free_on_all_64_combinations(composition):
    t = top(top_table="additive", composition=composition)
    for combo in itertools.product(LEVELS, repeat=3):
        expected = LEVELS[min(3, sum(LEVELS.index(x) for x in combo))]          # add the levels, cap at HH
        found = {t.combine(nodes(*p))["term"] for p in set(itertools.permutations(combo))}
        assert found == {expected}, combo


def test_spec_checks():
    t = top()
    assert t.table_name == "additive" and t.composition == "chain"              # defaults of top.yaml
    assert t.combine(nodes("L", "L", "L"))["term"] == "L"
    for i in range(3):                                                          # HH in any input → HH
        terms = ["L", "L", "L"]
        terms[i] = "HH"
        assert t.combine(nodes(*terms))["term"] == "HH"
    assert t.combine(nodes("M", "M", "M"))["term"] == "HH"                      # additive: M + M + M → HH
    conservative = top(top_table="conservative")
    assert conservative.combine(nodes("M", "M", "M"))["term"] == "M"            # documented: M + M stays M
    assert conservative.combine(nodes("M", "M", "H"))["term"] == "HH"
    assert conservative.combine(nodes("H", "L", "L"))["term"] == "H"
    with pytest.raises(ValueError):
        top(top_table="strict")


def test_joint_is_symmetric_between_levels_chain_nearly():
    chain, joint = top(), top(composition="joint")
    random.seed(7)
    spread = {"chain": 0.0, "joint": 0.0}
    for _ in range(200):
        x = [random.random() for _ in range(3)]
        for name, t in (("chain", chain), ("joint", joint)):
            values = [t.combine({k: {"value": v, "term": "L", "value_up": v}
                                 for k, v in zip(("r1", "r2", "r3"), p, strict=True)})["overall"]
                      for p in itertools.permutations(x)]
            spread[name] = max(spread[name], max(values) - min(values))
    assert spread["joint"] < 1e-9 and spread["chain"] < 0.25


def test_missing_partial_and_decision_record():
    t = top()
    assert t.combine(nodes(None, None, None)) is None
    out = t.combine(nodes("M", None, "H"))
    assert out["partial"] and out["missing"] == ["r2"] and out["term"] == "HH"    # M + (none = L) + H
    full = t.combine(nodes("M", "L", "H"))
    assert full["r12"]["term"] == "M" and full["r"]["term"] == "HH" and full["level"] == "critical"
    text = full["chain_text"]
    assert "повітря R1 — помірний" in text and "R12 = помірний" in text and "R = критичний" in text
    assert full["fired"]["r12"] and full["fired"]["r"]
    assert "без даних: відео R2" in out["chain_text"]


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
    assert "R12" in payload["explanation"] and not payload["missing"]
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
