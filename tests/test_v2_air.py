"""V2-2 (TOD-58): air-pollution subsystem — mixture index, dynamics, R_AS / R_IR / R_PM2.5, R1, safety."""
import os

import pytest
import yaml

from core.fuzzy.table import TableFIS
from modules.hfs.gas_normalize import GasTable, UnitError
from modules.hfs.v2.air import AirPollution
from modules.hfs.v2.hierarchy import Hierarchy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
GASES = os.path.join(REPO, "config", "gases.yaml")


def air(**hierarchy_changes) -> AirPollution:
    if not hierarchy_changes:
        return AirPollution.from_files(V2, GASES, uncertainty=None)
    spec = yaml.safe_load(open(os.path.join(V2, "hierarchy.yaml"), encoding="utf-8"))
    return AirPollution(Hierarchy(V2, {**spec, **hierarchy_changes}), GasTable.load(GASES))


def reading(*items):
    """items: (gas, share of its NIOSH C_crit) — ppm gases and PM2.5 in µg/m³"""
    table = GasTable.load(GASES)
    return {"readings": [{"gas": g, "concentration": share * table.substances[g].c_crit,
                          "unit": table.substances[g].unit} for g, share in items]}


def test_gases_map_to_the_three_systems_and_the_article_gases():
    a = air().inputs
    assert {a.system("carbon_dioxide"), a.system("ammonia"), a.system("pm2_5")} == {"as", "ir", "pm25"}
    assert a.system("carbon_monoxide") == "as" and a.system("nitrogen_dioxide") == "ir"
    assert a.system("acetone") == "ir"                        # solvents counted with the irritants (to confirm)
    assert all(a.system(g) for g in GasTable.load(GASES).substances)


def test_two_critical_sets_each_with_a_source():
    default, spec = GasTable.load(GASES), GasTable.load(GASES, "spec")
    assert default.critical_set == "niosh_idlh" and default.substances["ammonia"].c_crit == 300
    assert spec.substances["ammonia"].c_crit == 750 and "spec" in spec.substances["ammonia"].source
    assert spec.substances["carbon_dioxide"].c_crit == 10000 and spec.substances["pm2_5"].c_crit == 250
    assert spec.substances["acetone"].c_crit == default.substances["acetone"].c_crit   # not in the set: kept
    assert all(s.source for s in spec.substances.values())
    with pytest.raises(UnitError, match="critical_set"):
        GasTable.load(GASES, "who")
    spec_air = AirPollution.from_files(V2, GASES, uncertainty=None, critical_set="spec")
    spec_air.observe("loc", "nh3", {"gas": "ammonia", "concentration": 375, "unit": "ppm"}, 0)
    assert spec_air.evaluate("loc", 0)["inputs"]["x_ir"] == pytest.approx(0.5)      # 375 / 750, not 375 / 300


@pytest.mark.parametrize("share, term", [(0.0, "L"), (0.25, "M"), (0.55, "H"), (1.0, "HH")])
def test_single_gas_at_each_level(share, term):
    a = air()
    a.observe("loc", "nh3", reading(("ammonia", share)), 0)
    result = a.evaluate("loc", 0)
    assert result["inputs"]["x_ir"] == pytest.approx(share) and result["inputs"]["d_ir"] == 0
    assert result["nodes"]["r_ir"]["term"] == term
    assert result["nodes"]["r_as"] is None and result["r1"]["partial"]      # no asphyxiant / particle sensor


def test_two_irritants_add_up_to_critical():
    a = air()
    a.observe("loc", "ec", reading(("ammonia", 0.6), ("sulfur_dioxide", 0.6)), 0)
    a.observe("loc", "co2", reading(("carbon_dioxide", 0.0)), 0)
    a.observe("loc", "pm", reading(("pm2_5", 0.0)), 0)
    result = a.evaluate("loc", 0)
    assert result["inputs"]["x_ir"] == pytest.approx(1.2)                     # 0.6 + 0.6, clipped at 1.2
    assert result["inputs"]["gases"]["ir"] == {"ammonia": 0.6, "sulfur_dioxide": 0.6}
    assert result["nodes"]["r_ir"]["term"] == "HH" and not result["r1"]["partial"]
    assert result["safety"] is None                                           # no single gas at its C_crit
    assert result["r1"]["term"] == "HH"                # pass_up peaks (shipped): R_IR fully HH is read as HH
    for mode, term in (("centroid", "H"), ("rescaled", "HH")):   # centroid: 0.889 reads as H / HH one level up
        other = air(pass_up=mode)
        for device, items in (("ec", [("ammonia", 0.6), ("sulfur_dioxide", 0.6)]),
                              ("co2", [("carbon_dioxide", 0.0)]), ("pm", [("pm2_5", 0.0)])):
            other.observe("loc", device, reading(*items), 0)
        assert other.evaluate("loc", 0)["r1"]["term"] == term, mode


def test_rising_mixture_is_one_level_higher_than_stable():
    stable, rising, falling = air(), air(), air()
    for t in range(0, 61, 5):
        stable.observe("loc", "nh3", reading(("ammonia", 0.55)), t)
        rising.observe("loc", "nh3", reading(("ammonia", 0.55 * t / 60)), t)        # 0 → 0.55 in Δt
        falling.observe("loc", "nh3", reading(("ammonia", 1.1 - 0.55 * t / 60)), t)  # 1.1 → 0.55 in Δt
    s, r, f = (x.evaluate("loc", 60) for x in (stable, rising, falling))
    assert s["inputs"]["d_ir"] == 0 and r["inputs"]["d_ir"] == pytest.approx(0.55)
    assert f["inputs"]["d_ir"] == pytest.approx(-0.55)
    assert s["nodes"]["r_ir"]["term"] == "H" and r["nodes"]["r_ir"]["term"] == "HH"
    assert f["nodes"]["r_ir"]["value"] == s["nodes"]["r_ir"]["value"]      # falling = stable rows of the table


def test_dynamics_of_the_mixture_index_and_the_window():
    a = air()
    a.observe("loc", "s1", reading(("ammonia", 0.1)), 0)
    assert a.evaluate("loc", 0)["inputs"]["d_ir"] == 0                       # one sample: no change yet
    a.observe("loc", "s2", reading(("chlorine", 0.3)), 20)                   # a second irritant appears
    assert a.evaluate("loc", 20)["inputs"]["d_ir"] == pytest.approx(0.3)     # the index, not one gas
    for t in (40, 60, 80, 100):
        a.observe("loc", "s1", reading(("ammonia", 0.1)), t)
        a.observe("loc", "s2", reading(("chlorine", 0.3)), t)
    assert a.evaluate("loc", 100)["inputs"]["d_ir"] == 0                     # Δt = 60 s later: steady again


def test_particles_and_gas_together_raise_r1():
    gas_only, both = air(), air()
    for a, pm in ((gas_only, 0.0), (both, 0.55)):
        a.observe("loc", "nh3", reading(("ammonia", 0.55)), 0)
        a.observe("loc", "co2", reading(("carbon_dioxide", 0.0)), 0)
        a.observe("loc", "pm", reading(("pm2_5", pm)), 0)
    g, b = gas_only.evaluate("loc", 0), both.evaluate("loc", 0)
    assert g["nodes"]["r_pm25"]["term"] == "L" and g["r1"]["term"] == "H"      # R1 table: L row, H column → H
    assert b["nodes"]["r_pm25"]["term"] == "H" and b["r1"]["term"] == "HH"     # H row, H column → HH


def test_supervisor_r1_example_with_the_shipped_table():
    r1 = TableFIS.load(os.path.join(V2, "r1.yaml"))
    assert r1.infer({"r_as": 0.1, "r_ir": 0.05, "r_pm25": 0.25})["value"] == pytest.approx(0.4344, abs=1e-3)
    assert len(TableFIS.load(os.path.join(V2, "air_lower.yaml")).rules()) == 12 and len(r1.rules()) == 16


def test_missing_stale_and_clean_air():
    a = air()
    assert a.evaluate("loc", 0)["r1"] is None                                 # no sensor at all
    a.observe("loc", "nh3", reading(("ammonia", 0.3)), 0)
    a.observe("loc", "nh3", {"gas": "clean_air", "concentration_pct": 0.0}, 5)  # same sensor, clean air → known 0
    result = a.evaluate("loc", 5)
    assert result["inputs"]["x_ir"] == 0 and result["nodes"]["r_ir"]["term"] == "L"
    assert set(result["r1"]["unknown"]) == {"r_as", "r_pm25"} and result["r1"]["partial"]   # no AS / PM2.5 sensor
    assert a.evaluate("loc", 100)["r1"] is None                               # the reading went stale


def test_safety_invariant_and_explosion_flag_after_r1():
    a = air()
    a.observe("loc", "nh3", reading(("ammonia", 1.0)), 0)
    result = a.evaluate("loc", 0)
    assert result["nodes"]["r_ir"]["term"] == "HH"
    assert result["r1"]["term"] == "HH" and not result["safety_applied"]      # peaks: the tables already say HH
    centroid = air(pass_up="centroid")                                         # the spec's pass-up: R1 = H …
    centroid.observe("loc", "nh3", reading(("ammonia", 1.0)), 0)
    result = centroid.evaluate("loc", 0)
    assert result["safety_applied"] and result["r1"]["term"] == "HH" and result["r1"]["value"] >= 0.889
    assert result["r1"]["safety_overruled"]["before"]["term"] == "H"           # … the invariant makes it HH
    boom = air()
    boom.observe("loc", "g", {"gas": "acetone", "concentration": 3.0, "unit": "vol_pct"}, 0)   # ≥ LEL 2.5 %
    result = boom.evaluate("loc", 0)
    assert result["explosive"] and result["r1"]["term"] == "HH" and result["inputs"]["x_ir"] == 1.2


def test_surfaces_are_written_and_nearly_monotonic(tmp_path):
    from tools.plot_surfaces_v2 import levels_of, main, monotonicity, surface

    assert main(["--out", str(tmp_path), "--points", "11"]) == 0
    assert (tmp_path / "air_lower.png").is_file() and (tmp_path / "r1.png").is_file()
    assert "Level drops" in (tmp_path / "README.md").read_text(encoding="utf-8")
    for name in ("air_lower", "r1"):
        fis = TableFIS.load(os.path.join(V2, f"{name}.yaml"))
        _, _, _, z = surface(fis, 61)
        m = monotonicity(z, levels_of(fis, z))
        # min / max Mamdani: equal rows crossing at 0.5 dip the centroid by ≈ 0.03 (documented, not exact)
        assert max(m["x"]["max_fall"], m["y"]["max_fall"]) < 0.035, name
        assert m["x"]["level_drops"] + m["y"]["level_drops"] <= 0.01 * 2 * m["x"]["steps"], name
