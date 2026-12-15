"""The rules page: every rule table of the autonomous system, generated from the configs (docs/rules.html, /rules)."""
import os
import re
import shutil

import yaml
from fastapi.testclient import TestClient

from core.events import make_event
from tools import make_rules_page as rp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
GASES = os.path.join(REPO, "config", "gases.yaml")
AUTH = ("admin", "s3cret")


def blocks(text):
    """:return: [(rules in the list, cells in the matrices)] per system, in page order"""
    out = []
    for part in text.split('<div class="system"')[1:]:
        out.append((len(re.findall(r'<li class="rule', part)), len(re.findall(r'<td class="cell', part))))
    return out


def test_rule_counts_per_system():
    assert rp.counts(rp.model(V2, GASES)) == {"air_lower": [12, 12, 12], "r1": [16], "video": [24], "acoustic": [9],
                                              "top": [64, 64], "safety": [2]}


def test_every_rule_is_in_a_table_and_in_the_list():
    text = rp.page(V2, GASES)
    # air ×3: 12 rules / 12 cells; R1 16 / 16; video 24 rules from two 4 × 4 tables; sound 9 / 9; top 64 / 64 twice
    assert blocks(text) == [(12, 12)] * 3 + [(16, 16), (24, 32), (9, 9), (64, 64), (64, 64), (2, 0)]
    assert "Правило 7: якщо концентрація — небезпечна і зміна — не змінюється, то R_IR — H" in text
    assert "спільне для обох таблиць" in text and "ACTIV — ні (нікого не має бути)" in text
    assert text.count('<span class="active">діє зараз</span>') == 1 and "альтернатива для порівняння" in text
    assert "<script src" not in text and "<link" not in text and "http://" not in text.split("<table class")[0]


def test_the_active_top_table_comes_first():
    text = rp.page(V2, GASES)
    main, additive = text.index("R — підхід без завищення небезпеки"), text.index("R — адитивний підхід")
    assert main < additive < text.index('<span class="alt">')


def test_a_changed_config_cell_changes_the_page(tmp_path):
    directory = tmp_path / "v2"
    shutil.copytree(V2, directory)
    before = rp.page(str(directory), GASES)
    path = directory / "top.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["switch"]["tables"]["non_overestimating"]["cells"]["L"][0][0] = "M"          # R1 L, R2 L, R3 L → M
    path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    after = rp.page(str(directory), GASES)
    first = "Правило 1: якщо R1 — L і R2 — L і R3 — L, то R — "
    assert first + "L" in before and first + "M" in after and before != after
    assert rp.counts(rp.model(str(directory), GASES))["top"] == [64, 64]


def test_write_the_static_file(tmp_path):
    path = rp.write(str(tmp_path / "rules.html"), V2, GASES)
    text = open(path, encoding="utf-8").read()
    assert text.startswith("<!DOCTYPE html>") and "Правила автономної системи" in text
    assert open(os.path.join(REPO, "docs", "rules.html"), encoding="utf-8").read() == text   # committed copy is fresh


def test_dashboard_rules_page_highlights_the_last_decision(tmp_path):
    from dashboard.server import DashboardState, create_app

    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update({"dashboard": {"user": AUTH[0], "password": AUTH[1]}, "logging": {"dir": str(tmp_path / "logs")},
                "aggregator": {"export_dir": str(tmp_path / "exports"),
                               "outbox_path": str(tmp_path / "exports" / "outbox.db")},
                "identity": {"registry_path": str(tmp_path / "identity.db"), "faces_dir": str(tmp_path / "persons")},
                "network": {"devices_path": str(tmp_path / "devices.db"), "node_port": 0},
                "locations": {"notify": {"path": str(tmp_path / "notifications.db")}},
                "trust": {"registry_db": str(tmp_path / "trust.db")},
                "sensor_calibration": {**cfg["sensor_calibration"], "dir": str(tmp_path / "calibration")}})
    state = DashboardState(cfg)
    http = TestClient(create_app(state, cfg))
    assert http.get("/rules").status_code == 401
    plain = http.get("/rules", auth=AUTH)
    assert plain.status_code == 200 and "Правила автономної системи" in plain.text and "li class=\"rule fired" \
        not in plain.text
    fired = "IF r1 IS M AND r2 IS H AND r3 IS M THEN r IS H"                # a rule of the active table
    state.on_event(make_event("system", "hfs_risk", {"level": "critical", "fired_rules_by_level": {"top": [fired]}},
                              location_id="store", device_id="hub").to_json())
    page = http.get("/rules", params={"location": "store"}, auth=AUTH).text
    assert page.count('<li class="rule fired"') == 1 and "Локація store" in page
    assert "рішень ще не було" in http.get("/rules", params={"location": "other"}, auth=AUTH).text
