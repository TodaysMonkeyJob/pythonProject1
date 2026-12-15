"""
T1 (TOD-73) edge cases: exactly at term breakpoints, outside the ranges, NaN / missing values, sudden jumps, exactly
at C_cr, an empty frame, silence, one word fragment, invalid payloads, a hub start with gas present.
``python -m tests.campaign.sets.edge`` writes ``tests/campaign/scenarios/edge/``: ``_node_cases.yaml`` (inputs straight
into the decision core) and one YAML per pipeline case (events through the whole HFS).

Every case must give a valid decision (no exception, R in [0, 1], a level) — or none when no subsystem has data —
and, where the case states it, a level from ``allowed``.
"""
import math
import os
from typing import Any, Dict, List

import yaml

from tests.campaign import oracle
from tests.campaign.common import SCENARIOS
from tests.campaign.montecarlo import RANGES
from tests.campaign.scenario import Scenario, save
from tests.campaign.sets.clean import const, gas, mic, say

CALM = {"x_as": 0.01, "d_as": 0.0, "x_ir": 0.0, "d_ir": 0.0, "x_pm25": 0.03, "d_pm25": 0.0, "p_unknown": 0.0,
        "m_motion": 0.02, "t_threat": 0.0, "l_loudness": 2.0, "activ": True}
BREAKPOINTS = {"x": [0.0, 0.02, 0.25, 0.5, 1.0, 1.2], "d": [-1.0, -0.5, 0.0, 0.5, 1.0],
               "p_unknown": [0.0, 0.05, 0.35, 0.65, 0.95, 1.0], "m_motion": [0.0, 0.1, 0.2, 0.3, 0.5, 1.0],
               "l_loudness": [0.0, 5.0, 15.0, 25.0, 40.0], "t_threat": [0.0, 0.1, 0.3, 0.6, 1.0]}
SUBSYSTEM_OF = {"x_as": "r1", "d_as": "r1", "x_ir": "r1", "d_ir": "r1", "x_pm25": "r1", "d_pm25": "r1",
                "p_unknown": "r2", "m_motion": "r2", "t_threat": "r3", "l_loudness": "r3"}


def allowed_levels(x: Dict[str, Any]) -> List[str]:
    """:return: the top levels the requirements allow for crisp inputs (both neighbours at a crossover point)"""
    sys_ = oracle.systems()
    options: Dict[str, set] = {"r1": set(), "r2": set(), "r3": set()}

    def terms(fis, name, v):
        d = fis.inputs[name].terms.degrees(v)
        best = max(d.values())
        return [t for t, m in d.items() if m >= best - 1e-9]

    air = sys_["air_lower"]
    per = {}
    for g in ("as", "ir", "pm25"):
        cs = terms(air, "concentration", min(1.2, max(0.0, x[f"x_{g}"])))
        ds = terms(air, "dynamics", min(1.0, max(-1.0, x[f"d_{g}"])))
        per[g] = {air.table_for().cell({"concentration": c, "dynamics": d}, air.inputs) for c in cs for d in ds}
        if x[f"x_{g}"] >= 1.0:
            per[g] = {"HH"}
    for a in per["as"]:
        for i in per["ir"]:
            for p in per["pm25"]:
                options["r1"].add("HH" if max(x["x_as"], x["x_ir"], x["x_pm25"]) >= 1.0 else
                                  oracle.r1({"as": a, "ir": i, "pm25": p}))
    video = sys_["video"]
    for s in terms(video, "share", min(1.0, max(0.0, x["p_unknown"]))):
        for m in terms(video, "intensity", min(1.0, max(0.0, x["m_motion"]))):
            options["r2"].add(video.table_for(x["activ"]).cell({"share": s, "intensity": m}, video.inputs))
    ac = sys_["acoustic"]
    for t in terms(ac, "threat", min(1.0, max(0.0, x["t_threat"]))):
        for lo in terms(ac, "loudness", min(40.0, max(0.0, x["l_loudness"]))):
            options["r3"].add(ac.table_for().cell({"threat": t, "loudness": lo}, ac.inputs))
    out = set()
    for a in options["r1"]:
        for b in options["r2"]:
            for c in options["r3"]:
                out.add(oracle.top({"r1": a, "r2": b, "r3": c}))
    return sorted(out, key=["L", "M", "H", "HH"].index)


def node_cases() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(id_, uk, x, allowed=None, kind="breakpoint", decision=True):
        out.append({"id": id_, "kind": kind, "description_uk": uk, "inputs": x,
                    "allowed": allowed if allowed is not None else allowed_levels(x), "decision": decision})

    for g in ("as", "ir", "pm25"):
        for v in BREAKPOINTS["x"]:
            add(f"e_bp_x_{g}_{v:g}", f"x_{g} = {v:g} (точка зламу терма концентрації)", {**CALM, f"x_{g}": v})
        for v in BREAKPOINTS["d"]:
            add(f"e_bp_d_{g}_{v:g}", f"d_{g} = {v:g} при x_{g} = 0,5 (точка зламу терма динаміки)",
                {**CALM, f"x_{g}": 0.5, f"d_{g}": v})
    for activ in (True, False):
        for v in BREAKPOINTS["p_unknown"]:
            add(f"e_bp_p_{v:g}_{activ}", f"частка невідомих {v:g}, рух 0,2, ACTIV {'так' if activ else 'ні'}",
                {**CALM, "p_unknown": v, "m_motion": 0.2, "activ": activ})
        for v in BREAKPOINTS["m_motion"]:
            add(f"e_bp_m_{v:g}_{activ}", f"рух {v:g}, частка невідомих 1, ACTIV {'так' if activ else 'ні'}",
                {**CALM, "m_motion": v, "p_unknown": 1.0, "activ": activ})
    for v in BREAKPOINTS["l_loudness"]:
        add(f"e_bp_l_{v:g}", f"гучність {v:g} дБ, загроза 0,6", {**CALM, "l_loudness": v, "t_threat": 0.6})
    for v in BREAKPOINTS["t_threat"]:
        add(f"e_bp_t_{v:g}", f"загроза {v:g}, гучність 25 дБ", {**CALM, "t_threat": v, "l_loudness": 25.0})
    for name, (lo, hi) in RANGES.items():
        span = hi - lo
        for label, v in (("below", lo - 0.5 * span), ("above", hi + 2 * span)):
            x = {**CALM, name: v}
            clipped = {**CALM, name: min(hi, max(lo, v))}
            add(f"e_range_{name}_{label}", f"{name} = {v:g} — поза діапазоном [{lo:g}, {hi:g}]", x,
                allowed_levels(clipped), "out_of_range")
    for sub, names in (("r1", ["x_as", "d_as", "x_ir", "d_ir", "x_pm25", "d_pm25"]), ("r2", ["p_unknown", "m_motion"]),
                       ("r3", ["t_threat", "l_loudness"])):
        add(f"e_missing_{sub}", f"немає даних підсистеми {sub}", {**CALM, **{n: None for n in names}},
            ["L", "M"], "missing")
    add("e_missing_all", "немає даних жодної підсистеми", {**{n: None for n in RANGES}, "activ": True}, [],
        "missing", decision=False)
    for g in ("as", "ir", "pm25"):
        add(f"e_missing_x_{g}", f"немає концентрації x_{g}, динаміка є", {**CALM, f"x_{g}": None, f"d_{g}": 0.3},
            ["L", "M", "H"], "missing")
    for name in RANGES:
        add(f"e_nan_{name}", f"{name} = NaN (зіпсоване значення)", {**CALM, name: float("nan")}, ["L", "M"], "nan")
    return out


def _sc(id_, uk, allowed, **kw) -> Scenario:
    s = Scenario.from_dict({"id": id_, "set": "edge", "description_uk": uk, "duration_s": kw.pop("dur", 90),
                            "event_start_s": kw.pop("start", None), "expected_level": allowed[0] if len(allowed) == 1
                            else None, "source": "generated", "tags": ["edge", *kw.pop("tags", [])], **kw})
    s.tags.append("allowed:" + ",".join(allowed))
    return s


def pipeline_cases() -> List[Scenario]:
    out = []
    for name, unit, crit, slot in (("ammonia", "ppm", 300.0, 1), ("pm2_5", "ug_m3", 225.5, 2),
                                   ("carbon_dioxide", "ppm", 40000.0, 0)):
        for label, factor, allowed in (("at", 1.0, ["HH"]), ("below1pct", 0.99, ["H", "HH"]),
                                       ("above1pct", 1.01, ["HH"])):
            g = gas()
            g[slot] = {**g[slot], "profile": const(crit * factor), "noise": 0.0}
            out.append(_sc(f"e_crit_{name}_{label}", f"{name} рівно {factor:g} × C_cr ({crit * factor:g} {unit}), "
                           "без шуму", allowed, gas=[dict(x) for x in g], tags=["c_crit"]))
    g = gas() + [{"gas": "carbon_monoxide", "unit": "ppm", "profile": const(1200.0), "noise": 0.0}]
    out.append(_sc("e_crit_carbon_monoxide_at", "CO рівно C_cr (1200 ppm), без шуму", ["HH"], gas=g,
                   tags=["c_crit"]))
    g = gas()
    g[1] = {**g[1], "profile": {"kind": "spike", "base": 0.5, "value": 600, "at": 40, "width": 2}, "noise": 0.0}
    out.append(_sc("e_jump_gas_one_sample", "Аміак 0 → 2 × C_cr → 0 за один показ (2 с)", ["HH"], gas=g, start=40,
                   tags=["jump"]))
    out.append(_sc("e_jump_person_flicker", "Невідома людина з'являється і зникає щосекунди вночі",
                   ["L", "M", "H", "HH"],
                   activ=False, camera={"persons": [{"known": False, "from": t, "to": t + 1} for t in range(30, 60, 4)],
                                        "motion": const(0.1)}, start=30, tags=["jump"]))
    out.append(_sc("e_jump_loudness", "Гучність 0 → 40 дБ → 0 за один крок", ["L", "M"],
                   audio=mic({"kind": "spike", "base": 0, "value": 40, "at": 40, "width": 2}), start=40,
                   tags=["jump"]))
    out.append(_sc("e_empty_frame", "Камера онлайн, але жодної події (порожній кадр)", ["L", "M"],
                   location={"camera": True, "gas": False, "mic": False}, gas=[],
                   raw_events=[], camera={"persons": [], "motion": None}, tags=["empty"]))
    out.append(_sc("e_silence", "Мікрофон онлайн, повна тиша, жодної події", ["L", "M"],
                   location={"camera": False, "gas": False, "mic": True}, gas=[], audio={"loudness": None},
                   tags=["empty"]))
    for id_, text, loud, allowed in (("e_word_fragment", "Пож", 30, ["L", "M", "H"]),
                                     ("e_empty_text", "", 30, ["L", "M"]),
                                     ("e_punctuation", "!!! ... ???", 30, ["L", "M"]),
                                     ("e_long_one_word", "Ми сьогодні довго говорили про роботу, плани, відпустки, "
                                      "погоду, ціни, дітей, ремонт і раптом хтось сказав пожежа а потім знову про "
                                      "каву, обід, автобус і вихідні", 8, ["L", "M"]),
                                     ("e_apostrophe", "Не підходь, вб’ю!", 28, ["H", "HH"]),
                                     ("e_mixed_language", "Help, тут пожежа!", 28, ["HH"]),
                                     ("e_surzhyk", "Помогіте, тут пожар!", 28, ["H", "HH"]),
                                     ("e_word_forms", "Пожежі, пожежею, пожежу!", 28, ["HH"])):
        out.append(_sc(id_, f"Фрагмент мовлення «{text}» на {loud} дБ", allowed,
                       audio=mic({"kind": "pulse", "base": 2, "value": loud, "start": 40, "end": 44},
                                 [say(41, text, loud)]), start=40, tags=["speech"]))
    bad = [("e_unknown_gas", {"gas": "unobtainium", "concentration": 5, "unit": "ppm"}, ["L", "M"]),
           ("e_unknown_unit", {"gas": "ammonia", "concentration": 5, "unit": "furlongs"}, ["L", "M"]),
           ("e_negative", {"gas": "ammonia", "concentration": -50, "unit": "ppm"}, ["L", "M"]),
           ("e_string_value", {"gas": "ammonia", "concentration": "abc", "unit": "ppm"}, ["L", "M"]),
           ("e_huge_value", {"gas": "ammonia", "concentration": 1e9, "unit": "ppm"}, ["HH"]),
           ("e_nan_value", {"gas": "ammonia", "concentration": float("nan"), "unit": "ppm"}, ["L", "M", "H", "HH"]),
           ("e_missing_unit", {"gas": "ammonia", "concentration": 200}, ["L", "M", "H", "HH"])]
    for id_, payload, allowed in bad:
        out.append(_sc(id_, f"Некоректний показ газу: {payload}", allowed,
                       location={"camera": False, "gas": True, "mic": False}, gas=[],
                       raw_events=[{"t": t, "sensor": "gas", "type": "gas_reading", "payload": payload}
                                   for t in range(0, 91, 2)], tags=["invalid"]))
    g = gas()
    g[1] = {**g[1], "profile": const(150.0)}
    out.append(_sc("e_startup_gas_present", "Хаб стартує, коли аміак уже 150 ppm (без передісторії)", ["H", "HH"],
                   gas=g, preroll_s=0, tags=["startup"]))
    out.append(_sc("e_late_events", "Показ газу приходить на 25 с пізніше (поза порядком)", ["L", "M", "H", "HH"],
                   location={"camera": False, "gas": True, "mic": False}, gas=[],
                   raw_events=[{"t": t, "sensor": "gas", "type": "gas_reading", "delay": 25.0,
                                "payload": {"gas": "ammonia", "concentration": 200, "unit": "ppm"}}
                               for t in range(0, 91, 2)], tags=["delay"]))
    return out


def main() -> int:
    folder = os.path.join(SCENARIOS, "edge")
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):
        os.remove(os.path.join(folder, name))
    nodes = node_cases()
    with open(os.path.join(folder, "_node_cases.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"cases": [{**c, "inputs": {k: (None if v is None else ("nan" if isinstance(v, float) and
                                                                                 math.isnan(v) else v))
                                                   for k, v in c["inputs"].items()}} for c in nodes]},
                       f, allow_unicode=True, sort_keys=False, width=120, default_flow_style=None)
    pipes = pipeline_cases()
    for s in pipes:
        save(s, folder)
    print(f"{len(nodes)} node cases + {len(pipes)} pipeline cases → {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
