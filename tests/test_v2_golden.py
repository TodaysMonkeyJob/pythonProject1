"""V2-6 (TOD-62): golden examples, monotonicity of the tables, IT2 corridor on V2, the verification pack."""
import os

import pytest

from core.fuzzy.table import infer_interval, load_all
from tools.v2_report import SPEC_R1_HAND, golden, it2_example, table_monotonic

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")


@pytest.fixture(scope="module")
def examples():
    return golden(V2, os.path.join(REPO, "config", "gases.yaml"), {"seed": os.path.join(REPO, "data", "lexicon")})


def test_supervisor_r1_example(examples):
    """R_AS 0.1, R_IR 0.05, R_PM2.5 0.25 → R1 ≈ 0.4 by hand; exact centroid with the figure's terms 0.4344.
    Tolerance 0.05: the hand value approximates the centroid, the term breakpoints are an approximate reading."""
    r1 = examples["spec_r1"]["result"]
    assert r1["value"] == pytest.approx(0.4344, abs=1e-3) and abs(r1["value"] - SPEC_R1_HAND) < 0.05
    assert r1["term"] == "M"


def test_worked_example_per_subsystem(examples):
    air = examples["air"]["result"]
    assert air["inputs"]["x_ir"] == pytest.approx(1.05, abs=1e-3)              # NH₃ 0.55 + Cl₂ 0.5
    assert air["nodes"]["r_ir"]["term"] == "HH" and air["r1"]["term"] == "HH"
    assert examples["video"]["result"]["term"] == "HH"                           # a stranger moving at night
    assert examples["acoustic"]["result"]["term"] == "HH"                        # «Допоможіть, пожежа!» loud
    top = examples["top"]["result"]
    assert [top[k]["term"] for k in ("r1", "r2", "r3")] == ["M", "M", "M"]
    assert top["overall"] == pytest.approx(0.5, abs=0.02)                        # between M and H: M, M, M → H
    assert {f["term"] for f in top["fired"]["r"] if f["text"].startswith("IF r1 IS M AND r2 IS M AND r3 IS M")} \
        == {"H"}
    assert "R12" not in top["chain_text"] and "загальна загроза R" in top["chain_text"]


def test_every_table_is_monotonic():
    for name, fis in load_all(V2).items():
        assert all(not falls for falls in table_monotonic(fis).values()), name


def test_it2_corridor_on_v2():
    example = it2_example(V2)
    nodes = example["nodes"]
    assert nodes["r_as"]["width"] == 0                                           # δ = 0 → the type-1 value
    assert nodes["r_ir"]["width"] > 0 and nodes["r1"]["width"] > 0
    for r in nodes.values():
        lo, hi = r["interval"]
        assert lo <= r["value"] <= hi
    fis = load_all(V2)["r1"]
    values = {"r_as": 0.3, "r_ir": 0.1, "r_pm25": 0.5}
    narrow, wide = (infer_interval(fis, values, {"r_as": d, "r_pm25": d})["width"] for d in (0.02, 0.08))
    assert wide > narrow > 0                                                     # more uncertainty, wider


def test_report_pack(tmp_path):
    from tools.v2_report import main

    assert main(["--out", str(tmp_path), "--no-scenarios"]) == 0
    for name in ("rules.md", "monotonicity.md", "golden.md", "it2_example.md", "surfaces/README.md"):
        assert (tmp_path / name).is_file(), name
    rules = (tmp_path / "rules.md").read_text(encoding="utf-8")
    assert "| video | 24 |" in rules and "| acoustic | 9 |" in rules and "| air_lower | 12 × 3 |" in rules
    assert "| r1 | 16 |" in rules and "| top | 64 |" in rules                  # the active table: 4 × 4 × 4


def test_relabel_list_matches_the_scenarios():
    import yaml

    scenarios = {s["id"]: s for s in yaml.safe_load(open(os.path.join(REPO, "experiments", "hfs", "scenarios.yaml"),
                                                         encoding="utf-8"))["scenarios"]}
    relabel = yaml.safe_load(open(os.path.join(REPO, "experiments", "hfs", "relabel_v2.yaml"),
                                  encoding="utf-8"))["labels"]
    for sid, r in relabel.items():
        assert scenarios[sid]["label"] == r["from"] and r["to"] != r["from"], sid
        assert r["removed"] in ("noise type", "speaker identity", "danger word") and r["why"]


def test_v2_scenario_run_and_scores(tmp_path):
    import yaml

    from experiments.hfs.v2 import labels, run_all, score

    spec = yaml.safe_load(open(os.path.join(REPO, "experiments", "hfs", "scenarios.yaml"), encoding="utf-8"))
    chosen = [s for s in spec["scenarios"] if s["id"] in ("g04", "g16", "a01", "a09")]
    relabel = {"a09": {"from": "low", "to": "medium"}}
    results = run_all(chosen, {"hfs": {}}, 42, str(tmp_path), V2)
    assert set(results) == {"v2", "v2_additive", "v2_peaks", "v2_centroid"}
    v2 = results["v2"]
    assert v2["g04"]["level"] == "critical" and v2["a01"]["level"] == "low"     # NH₃ at its IDLH; quiet room
    assert v2["g16"]["level"] == "critical" and v2["g16"]["explosive"]            # 5 vol % acetone ≥ LEL
    assert v2["a09"]["level"] == "medium"                                         # loud, no words
    s = score(v2, labels(chosen, relabel))
    assert s["accuracy"] == 1.0 and s["false_alarms"] == 0 and s["missed_critical"] == 0
