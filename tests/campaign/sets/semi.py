"""
T1 (TOD-73) semi-synthetic data set: recorded data combined with generated parts. ``python -m tests.campaign.sets.semi
[--seed 42]`` writes ``tests/campaign/scenarios/semi/<id>.yaml``.

* graphene — resistance curves of the graphene data set through the gas worker / model; generated: curve noise
  0–3 %, the moment the gas appears;
* gas — the turbulent-plume fluctuation (UCI 309) as reading noise; generated: step / ramp / spike / slow rise, level
  band, reading noise, a slower sensor;
* background — city / office reference series (SensEURCity, Occupancy) with a generated gas event on top;
* camera — generated persons (known / unknown / face hidden, people leaving), motion, ACTIV;
* sound — generated phrases (UK / EN, danger / calm), loudness, distance (quiet);
* combined — two or three subsystems at once.

Expected level = ``oracle.expected`` (requirements, no fuzzy inference); for the graphene group the data set's own
label (a gas at a concentration of the data set is ≥ its C_cr → HH; clean air → L, combined with the other
subsystems by the non-overestimating approach).
"""
import argparse
import glob
import os
from typing import Any, Dict, List

import numpy as np
import yaml

from tests.campaign import oracle
from tests.campaign.common import SCENARIOS
from tests.campaign.emulators import graphene_rows
from tests.campaign.scenario import Scenario, save
from tests.campaign.sets.clean import CLEAN, cam, const, gas, mic, say

DANGER_UK = ["Пожежа!", "Допоможіть!", "Рятуйте, горить!", "Допоможіть, мені погано!", "Поліція!",
             "Викличте швидку, людині погано!", "Він з ножем!", "Тут газ, всі на вихід!", "Стріляють!",
             "Не підходь, вб'ю!", "Горить склад, викликайте пожежників!", "Допоможіть, мене б'ють!",
             "Вибух у цеху!", "Людина не дихає!", "Відпусти мене, допоможіть!"]
DANGER_EN = ["Fire!", "Help me!", "Call an ambulance!", "He has a knife!", "Gas leak, everybody out!",
             "Help, he is attacking me!", "Somebody call the police!"]
CALM_UK = ["Добрий ранок, як справи?", "Передай, будь ласка, документи", "Сьогодні привезли нову партію товару",
           "Підемо на обід о першій", "Треба перевірити накладні", "Вимкни світло, коли підеш",
           "Завтра нарада о десятій", "Я поставлю коробки на полицю", "Чи можна відкрити вікно?",
           "Вчора дивилися фільм про пожежників", "Телефон розрядився, де зарядка?", "Кава готова"]
CALM_EN = ["Good morning, how are you?", "Let's meet after lunch", "The delivery arrived today",
           "Can you close the window?", "I will send the report tonight"]
SYSTEMS = {"as": ("carbon_monoxide", "ppm", 1200.0), "ir": ("ammonia", "ppm", 300.0),
           "pm25": ("pm2_5", "ug_m3", 225.5)}
BANDS = {"L": (0.03, 0.08), "M": (0.2, 0.3), "H": (0.55, 0.75), "HH": (1.05, 1.3)}   # cores of the term levels


def _s(id_: str, uk: str, rng, *, g=None, c=None, a=None, activ=True, start=None, dur=120,
       loc=None, tags=(), expected=None, source="generated") -> Scenario:
    s = Scenario.from_dict({"id": id_, "set": "semi", "description_uk": uk, "activ": activ, "duration_s": dur,
                            "event_start_s": start, "location": loc or {"camera": True, "gas": True, "mic": True},
                            "gas": g if g is not None else gas(), "camera": c or cam(), "audio": a or mic(),
                            "source": source, "tags": list(tags)})
    s.expected_level = expected or oracle.expected(s)
    return s


def calm_context(rng) -> Dict[str, Any]:
    """Random everyday camera / sound around a gas event"""
    known = int(rng.integers(0, 4))
    return {"c": cam([{"known": True, "from": 0} for _ in range(known)], round(float(rng.uniform(0, 0.06)), 3)),
            "a": mic(round(float(rng.uniform(0, 8)), 1),
                     [say(float(rng.uniform(20, 80)), str(rng.choice(CALM_UK)), 8)] if rng.random() < 0.4 else [])}


def gas_profile(rng, band: str, crit: float, start: float) -> Dict[str, Any]:
    level = float(rng.uniform(*BANDS[band])) * crit
    base = 0.01 * crit
    kind = str(rng.choice(["step", "ramp", "spike", "slow_rise"]))
    if kind == "step":
        return {"kind": "step", "base": base, "value": level, "at": start}
    if kind == "ramp":
        return {"kind": "ramp", "base": base, "value": level, "start": start, "end": start + float(rng.uniform(20, 90))}
    if kind == "spike":
        return {"kind": "spike", "base": base, "value": level, "at": start, "width": float(rng.uniform(4, 20))}
    return {"kind": "slow_rise", "base": base, "value": level, "start": start, "tau": float(rng.uniform(30, 120))}


def graphene_group(rng, n_gas: int = 40, n_clean: int = 20) -> List[Scenario]:
    rows = graphene_rows()
    clean = [r for r in rows if r["gas"] == "clean_air"]
    gases = [r for r in rows if r["gas"] != "clean_air"]
    out = []
    for k in range(n_gas + n_clean):
        noise = float(rng.choice([0.0, 0.005, 0.01, 0.02, 0.03]))
        base = clean[int(rng.integers(len(clean)))]
        ctx = calm_context(rng)
        if k < n_gas:
            target = gases[int(rng.integers(len(gases)))]
            at = float(rng.uniform(20, 60))
            rows_prof = {"kind": "step", "base": base["row"], "value": target["row"], "at": round(at, 1)}
            uk = (f"Графеновий сенсор: чисте повітря, потім {target['gas']} {target['vol_pct']:g} об.% "
                  f"(крива з набору даних, шум {noise:.1%})")
            truth = [{"gas": target["gas"], "unit": "vol_pct",
                      "profile": {"kind": "step", "base": 0.0, "value": target["vol_pct"], "at": at}}]
            start = at
        else:
            rows_prof = const(base["row"])
            uk = f"Графеновий сенсор: чисте повітря (крива з набору даних, шум {noise:.1%})"
            truth, start = [], None
        sensor = {"driver": "graphene", "rows": rows_prof, "curve_noise": noise, "sample_s": 2}
        probe = _s(f"s_gr_{k:03d}", uk, rng, g=truth or gas(), c=ctx["c"], a=ctx["a"], start=start)
        s = _s(f"s_gr_{k:03d}", uk, rng, g=[sensor], c=ctx["c"], a=ctx["a"], start=start,
               expected=probe.expected_level, source="graphene", tags=["graphene", f"curve_noise_{noise}"])
        out.append(s)
    return out


def gas_group(rng, n: int = 120) -> List[Scenario]:
    turb = _turbulence_cv()
    out = []
    for k in range(n):
        band = str(rng.choice(list(BANDS)))
        system = str(rng.choice(list(SYSTEMS)))
        name, unit, crit = SYSTEMS[system]
        start = float(rng.uniform(20, 50))
        prof = gas_profile(rng, band, crit, start)
        noise = float(rng.choice([0.01, 0.03, 0.05, turb]))
        sensors = gas()
        idx = {"as": None, "ir": 1, "pm25": 2}[system]
        sensor = {"gas": name, "unit": unit, "profile": prof, "noise": noise}
        if rng.random() < 0.2:
            sensor["sample_s"] = 5.0                     # a slower sensor
        if idx is None:
            sensors.append(sensor)
        else:
            sensors[idx] = sensor
        if band in ("M", "H") and rng.random() < 0.25:   # a second gas of another group at a moderate level
            other = str(rng.choice([s for s in SYSTEMS if s != system]))
            oname, ounit, ocrit = SYSTEMS[other]
            extra = {"gas": oname, "unit": ounit, "profile": const(float(rng.uniform(*BANDS["M"])) * ocrit),
                     "noise": 0.02}
            if other == "as":
                sensors.append(extra)
            else:
                sensors[{"ir": 1, "pm25": 2}[other]] = extra
        ctx = calm_context(rng)
        uk = (f"{prof['kind']} {name} до {prof['value']:.4g} {unit} ({prof['value'] / crit:.2f} C_cr), шум "
              f"{noise:.1%}" + (", повільний сенсор" if sensor.get("sample_s") == 5.0 else ""))
        out.append(_s(f"s_gas_{k:03d}", uk, rng, g=sensors, c=ctx["c"], a=ctx["a"], start=start,
                      dur=float(rng.choice([120, 180])), tags=["gas", prof["kind"], f"band_{band}"]))
    return out


def background_group(rng, n: int = 20) -> List[Scenario]:
    """Recorded city / office series with a generated gas event added on top"""
    pool = sorted(glob.glob(os.path.join(SCENARIOS, "public", "p_antwerp_*.yaml")) +
                  glob.glob(os.path.join(SCENARIOS, "public", "p_office_*.yaml")))
    out = []
    for k in range(min(n, len(pool))):
        with open(pool[int(rng.integers(len(pool)))], encoding="utf-8") as f:
            src = yaml.safe_load(f)
        sensors = [dict(g) for g in src["gas"]]
        for g in sensors:                                # the first 10 min of the recording, 2 s steps
            p = g["profile"]
            keep = [i for i, t in enumerate(p["t"]) if t <= 660]
            g["profile"] = {**p, "t": [p["t"][i] for i in keep], "v": [p["v"][i] for i in keep]}
            g["sample_s"] = 2.0
        band = str(rng.choice(["M", "H", "HH"]))
        system = str(rng.choice(list(SYSTEMS)))
        name, unit, crit = SYSTEMS[system]
        start = float(rng.uniform(60, 200))
        prof = gas_profile(rng, band, crit, start)
        sensors.append({"gas": name, "unit": unit, "profile": prof, "noise": 0.02})
        if not any(g["gas"] == "ammonia" for g in sensors):
            sensors.append({"gas": "ammonia", "unit": "ppm", "profile": const(CLEAN["nh3"]), "noise": 0.05})
        if not any(g["gas"] == "pm2_5" for g in sensors):
            sensors.append({"gas": "pm2_5", "unit": "ug_m3", "profile": const(CLEAN["pm"]), "noise": 0.05})
        uk = f"Записаний фон ({src['source']}) + {prof['kind']} {name} до {prof['value'] / crit:.2f} C_cr"
        out.append(_s(f"s_bg_{k:03d}", uk, rng, g=sensors, loc={"camera": False, "gas": True, "mic": False},
                      start=start, dur=600, source=src["source"], tags=["background", f"band_{band}"]))
    return out


def camera_group(rng, n: int = 60) -> List[Scenario]:
    out = []
    for k in range(n):
        activ = bool(rng.random() < 0.5)
        known, unknown, faceless = (int(rng.integers(0, 4)), int(rng.integers(0, 3)), int(rng.random() < 0.15))
        start = float(rng.uniform(10, 40))
        persons = [{"known": True, "from": 0} for _ in range(known)]
        persons += [{"known": False, "from": start} for _ in range(unknown)]
        persons += [{"known": False, "face": "none", "from": start} for _ in range(faceless)]
        if rng.random() < 0.2 and persons:               # someone walks out of view
            persons[-1]["to"] = start + float(rng.uniform(10, 40))
        m = float(rng.choice([0.0, 0.03, 0.08, 0.15, 0.3, 0.6]))
        motion = {"kind": "step", "base": round(min(m, 0.02), 3), "value": m, "at": start}
        uk = (f"{'Робочий час' if activ else 'Нікого не має бути'}: відомих {known}, невідомих {unknown}"
              + (", обличчя закрите" if faceless else "") + f", рух {m:.2f}")
        g = gas()
        out.append(_s(f"s_cam_{k:03d}", uk, rng, g=g, c=cam(persons, motion), activ=activ,
                      start=start if (unknown or faceless or m >= 0.15) else None, tags=["camera"]))
    return out


def sound_group(rng, n: int = 40) -> List[Scenario]:
    out = []
    for k in range(n):
        danger = rng.random() < 0.55
        english = rng.random() < 0.25
        bank = (DANGER_EN if english else DANGER_UK) if danger else (CALM_EN if english else CALM_UK)
        text = str(rng.choice(bank))
        loud = float(rng.choice([4, 10, 18, 28, 33]))
        t0 = float(rng.uniform(20, 60))
        bg = float(rng.choice([0, 3, 8]))
        a = mic({"kind": "pulse", "base": bg, "value": loud, "start": t0, "end": t0 + 4}, [say(t0 + 1, text, loud)])
        uk = f"Фраза «{text}» на {loud:g} дБ над фоном" + (" (англійською)" if english else "")
        out.append(_s(f"s_snd_{k:03d}", uk, rng, a=a, start=t0 if danger else None,
                      tags=["sound", "danger_phrase" if danger else "calm_phrase", "en" if english else "uk"]))
    return out


def combined_group(rng, n: int = 40) -> List[Scenario]:
    out = []
    for k in range(n):
        start = float(rng.uniform(20, 50))
        band = str(rng.choice(["L", "M", "H"]))
        system = str(rng.choice(list(SYSTEMS)))
        name, unit, crit = SYSTEMS[system]
        sensors = gas()
        sensor = {"gas": name, "unit": unit, "profile": gas_profile(rng, band, crit, start), "noise": 0.02}
        if system == "as":
            sensors.append(sensor)
        else:
            sensors[{"ir": 1, "pm25": 2}[system]] = sensor
        activ = bool(rng.random() < 0.5)
        unknown = int(rng.integers(0, 2))
        m = float(rng.choice([0.03, 0.08, 0.2]))
        c = cam([{"known": True, "from": 0}] * int(rng.integers(0, 3)) + [{"known": False, "from": start}] * unknown,
                {"kind": "step", "base": 0.0, "value": m, "at": start})
        danger = rng.random() < 0.4
        text = str(rng.choice(DANGER_UK if danger else CALM_UK))
        loud = float(rng.choice([6, 15, 28]))
        a = mic({"kind": "pulse", "base": 3, "value": loud, "start": start + 10, "end": start + 14},
                [say(start + 11, text, loud)])
        uk = (f"Газ {name} ({band}), {'робочий час' if activ else 'нікого не має бути'}, невідомих {unknown}, "
              f"рух {m:.2f}, фраза «{text}» {loud:g} дБ")
        out.append(_s(f"s_mix_{k:03d}", uk, rng, g=sensors, c=c, a=a, activ=activ, start=start,
                      tags=["combined"]))
    return out


def _turbulence_cv() -> float:
    import json

    from tests.campaign.common import REPORTS

    try:
        with open(os.path.join(REPORTS, "T1a", "turbulence.json"), encoding="utf-8") as f:
            return round(float(json.load(f)["cv_p90"]), 4)
    except (OSError, KeyError, TypeError, ValueError):
        return 0.05


def build(seed: int) -> List[Scenario]:
    rng = np.random.default_rng(seed)
    return (graphene_group(rng) + gas_group(rng) + background_group(rng) + camera_group(rng) + sound_group(rng)
            + combined_group(rng))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    folder = os.path.join(SCENARIOS, "semi")
    for path in glob.glob(os.path.join(folder, "*.yaml")):
        os.remove(path)
    items = build(args.seed)
    for s in items:
        save(s, folder)
    print(f"{len(items)} semi-synthetic scenarios → {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
