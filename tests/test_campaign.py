"""TOD-72 test campaign: the harness, data sets, oracle, metrics, detectors and the report pieces (fast checks; the
campaign itself runs with ``python -m tests.campaign``)."""
import os

import numpy as np
import pytest

from tests.campaign import metrics, oracle
from tests.campaign.common import SCENARIOS
from tests.campaign.runner import Harness, sustained
from tests.campaign.scenario import Scenario, load, load_set, save, value


def scenario(**kw):
    base = {"id": "t1", "set": "test", "description_uk": "тест", "duration_s": 60, "event_start_s": None}
    return Scenario.from_dict({**base, **kw})


def test_profiles():
    assert value({"kind": "step", "base": 1, "value": 5, "at": 10}, 9.9) == 1 and \
        value({"kind": "step", "base": 1, "value": 5, "at": 10}, 10) == 5
    assert value({"kind": "ramp", "base": 0, "value": 10, "start": 0, "end": 10}, 5) == pytest.approx(5)
    assert value({"kind": "spike", "base": 0, "value": 9, "at": 4, "width": 2}, 5) == 9
    assert value({"kind": "series", "t": [0, 10], "v": [0, 10], "interp": "linear"}, 2.5) == pytest.approx(2.5)
    assert value({"kind": "series", "t": [0, 10], "v": [0, 10]}, 9) == 0                  # step hold
    assert value(None, 3) == 0


def test_scenario_file_round_trip(tmp_path):
    s = scenario(gas=[{"gas": "ammonia", "unit": "ppm", "profile": {"kind": "const", "value": 5}}], preroll_s=0,
                 step_s=60, expected_level="L")
    path = save(s, str(tmp_path))
    back = load(path)
    assert back.to_dict() == s.to_dict() and back.preroll_s == 0 and back.step_s == 60


def test_stored_sets_meet_the_sizes():
    sizes = {name: len(load_set(os.path.join(SCENARIOS, name))) for name in ("clean", "semi", "public", "edge")}
    assert sizes["clean"] >= 60 and sizes["semi"] >= 300 and sizes["public"] >= 150 and sizes["edge"] >= 20
    public = load_set(os.path.join(SCENARIOS, "public"))
    danger = sum(s.expected_level in ("H", "HH") for s in public)
    assert danger >= 50 and len(public) - danger >= 100                                   # T1a acceptance
    assert all(s.description_uk and s.expected_level for s in load_set(os.path.join(SCENARIOS, "clean")))


def test_harness_replays_through_the_real_system():
    shout = scenario(audio={"loudness": {"kind": "step", "base": 3, "value": 30, "at": 20},
                            "speech": [{"t": 21, "text": "Пожежа!", "loudness_db": 30}]}, event_start_s=20)
    r = Harness().run(shout, 1)
    assert r["predicted"]["non_overestimating"] == "HH" and r["delay_s"]["non_overestimating"] <= 2.0
    assert set(r["predicted"]) == {"non_overestimating", "additive"}
    step = next(st for st in r["steps"] if st["t"] == 30.0)                           # the phrase within 30 s
    assert step["r3_term"] == "HH" and step["fired"]["r"] and "t_threat" in step["inputs"]


def test_gas_history_before_the_scenario():
    """A gas present from t = 0 has lasted: with the pre-roll it is not read as rising. Without it (a hub start) the
    first CO₂ reading makes the asphyxiant index 0.01, the CO reading right after 0.61 — a rise of 0.6 for a minute"""
    kit = [{"gas": "carbon_dioxide", "unit": "ppm", "profile": {"kind": "const", "value": 450}, "noise": 0.0},
           {"gas": "carbon_monoxide", "unit": "ppm", "profile": {"kind": "const", "value": 720}, "noise": 0.0},
           {"gas": "ammonia", "unit": "ppm", "profile": {"kind": "const", "value": 0}, "noise": 0.0},
           {"gas": "pm2_5", "unit": "ug_m3", "profile": {"kind": "const", "value": 0}, "noise": 0.0}]
    loc = {"camera": False, "gas": True, "mic": False}
    steady = Harness().run(scenario(gas=kit, location=loc), 1)
    start = Harness().run(scenario(id="t2", gas=kit, location=loc, preroll_s=0), 1)
    assert steady["steps"][5]["inputs"]["d_as"] == pytest.approx(0, abs=0.01)
    assert start["steps"][5]["inputs"]["d_as"] > 0.5                                     # the start-up transient


def test_oracle_follows_the_tables():
    assert oracle.lower(0.6, 0.0) == "H" and oracle.lower(0.6, 0.6) == "HH" and oracle.lower(0.03, 0) == "L"
    assert oracle.r1({"as": "M", "ir": "L", "pm25": "M"}) == "H"
    assert oracle.top({"r1": "M", "r2": "M", "r3": "M"}) == "H"
    assert oracle.top({"r1": "M", "r2": None, "r3": "M"}) == "M"
    assert oracle.top({"r1": "M", "r2": "M", "r3": "L"}, "additive") == "H"


def test_metrics_and_sustained_level():
    rows = [{"id": "a", "expected": "HH", "predicted": {"x": "H"}, "delay_s": {"x": None}, "event_start_s": 1},
            {"id": "b", "expected": "L", "predicted": {"x": "H"}, "delay_s": {"x": None}, "event_start_s": None},
            {"id": "c", "expected": "M", "predicted": {"x": "M"}, "delay_s": {"x": None}, "event_start_s": None}]
    s = metrics.scores(rows, "x")
    assert s["accuracy"] == pytest.approx(1 / 3, abs=1e-3) and s["missed_threats"] == 0 and s["false_alarms"] == 1
    assert s["confusion"][3][2] == 1 and s["missed_hh"] == 1
    assert sustained(["L", "M", "L", "L", "L", "M", "M", "M"]) == "M" and sustained(["L", "M", "L", "M"]) == "L"


def test_monte_carlo_core_and_checks():
    from tests.campaign import montecarlo as mc

    result = mc.run(np.random.default_rng(1), 200, 100, 30)
    s = mc.summary(result)
    assert s["samples"] == 300 and 0 <= s["uniform_non_overestimating"]["alarm_share"] <= 1
    assert s["monotonic_non_overestimating"]["jumps"] == 0                       # no jumps at 1 % steps
    assert s["monotonic_non_overestimating"]["worst"] > -0.05                    # only small centroid dips


def test_edge_allowed_levels():
    from tests.campaign.sets.edge import CALM, allowed_levels

    assert allowed_levels({**CALM, "x_ir": 1.2}) == ["HH"]
    assert allowed_levels({**CALM, "t_threat": 1.0, "l_loudness": 40.0}) == ["HH"]
    assert "L" in allowed_levels(CALM)


def test_detectors_see_the_faults():
    from tests.campaign import detectors

    rng = np.random.default_rng(1)
    s = scenario(duration_s=30)
    s.faults = [{"sensor": "camera", "kind": "dropout", "start": 10}]
    events = detectors.camera(s, "loc", s.faults[0], rng)
    first = min(t for t, e in events if "no_frames" in e.payload["failing"])
    assert 14.5 <= first <= 15.5                                                         # interval_sec 5
    assert not any(e.payload["failing"] for _, e in detectors.camera(s, "loc", None, rng))    # healthy: no check
    s.faults = [{"sensor": "mic", "kind": "dropout", "start": 5}]
    assert any("no_signal" in e.payload["failing"] for _, e in detectors.mic(s, "loc", s.faults[0], rng))


def test_wer_and_report_numbers():
    from tests.campaign.t4 import wer
    from tests.campaign.t6 import num, pct

    assert wer("Він з ножем!", "він з ножем") == {"errors": 0, "words": 3}
    assert wer("Допоможіть, будь ласка", "Допомолжеть будь злазка") == {"errors": 2, "words": 3}
    assert num(0.4344, 2) == "0,43" and num(None) == "—" and pct(0.25) == "25 %"


def test_report_reads_without_the_code():
    """TOD-81: no file / stage / code names in the report, every citation resolves, no sensitivity maps"""
    import re

    from tests.campaign.common import REPORTS
    from tests.campaign.t6 import REFERENCES, check_text

    with open(os.path.join(REPORTS, "REPORT_uk.md"), encoding="utf-8") as f:
        text = f.read()
    assert check_text(text) == []
    body, _, refs = text.partition("## Список джерел")
    groups = [g for g in re.findall(r"\[(\d+(?:, \d+)*)\]", body) if not g.startswith("0")]   # not «[0, 1]»
    cited = {int(n) for group in groups for n in group.split(", ")}
    assert cited == set(range(1, len(REFERENCES) + 1))                                 # every entry cited, none missing
    assert all(f"[{n}] " in refs for n in cited) and "DOI:" in refs
    assert "gradient_" not in text and "|∇R|" not in text.replace("$|\\nabla R|$", "")
    numbers = [int(n) for n in re.findall(r"\*Рисунок (\d+)\.", text)]
    assert numbers == list(range(1, len(numbers) + 1))


def test_report_check_finds_internal_names():
    from tests.campaign.t6 import check_text

    assert check_text("Джерело: T1/scores.csv")
    assert check_text("політика absent_L") and check_text("на Apple M2") and check_text("через Azure")
    assert check_text("![x](T2/surface.png)\n\n$x_g = c_i^{cr}$ — частка") == []         # links and formulas are fine


def test_report_constants_come_from_the_configs():
    from tests.campaign.t6 import constants

    c = constants()
    assert c["lm_boundary"] == pytest.approx(1 / 6, abs=1e-3) and c["l_centroid"] == pytest.approx(1 / 9, abs=1e-3)
    assert c["sustain_s"] == c["sustain"] * c["step_s"] and 0 < c["pm25_background_x"] < c["moderate_start"] * 2
