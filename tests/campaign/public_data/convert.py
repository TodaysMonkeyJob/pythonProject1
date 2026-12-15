"""
T1a (TOD-79) public gas data → campaign scenarios + sensor-error statistics::

    python -m tests.campaign.public_data.convert [--seed 42]

* **Scenarios** (``tests/campaign/scenarios/public/<id>.yaml``): the reference / set concentration is the reading, in
  the data set's own unit (ppm, mg/m³, µg/m³); the gas goes through the same conversion to C / C_cr, mixture index
  and dynamics as live readings. Expected level = ``oracle.expected`` (C / C_cr of the reference through the R1
  table; a gas ≥ C_cr → HH). Slow data (hourly, one-minute) are replayed in real time: linear interpolation between
  samples, a reading every 20 s, a decision every 60 s — no speed-up, so a change over an hour is not read as a rise
  within a minute. Lab series (dynamic mixtures) at 1 s; the drift set (features only) → a step to the labelled
  concentration. Gases without a C_cr in ``config/gases.yaml`` (ethylene, methane, acetaldehyde, benzene) are left
  out: the system has no scale for them.
* **Sensor error** (``reports/tests/T1a/sensor_error.csv``): low-cost sensor vs reference where a data set has both —
  bias, RMSE, residual percentiles, and δ = 90th percentile of |residual| / C_cr (in units of the concentration
  input of the air systems, the width of the type-2 corridor this sensor class would need). Turbulent plumes (no
  concentration over time) give the relative fluctuation of MOS signals during a release (noise model).
* ``reports/tests/T1a/datasets.md``: data set, paper, sensor, gases, range, samples used, licence.
"""
import argparse
import glob
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from tests.campaign import oracle
from tests.campaign.common import RAW, REPO, SCENARIOS, out_dir, run_record, write_csv, write_json
from tests.campaign.public_data.download import registry
from tests.campaign.scenario import Scenario, save

GAS_ONLY = {"camera": False, "gas": True, "mic": False}
DRIFT_GASES = {1: "ethanol", 3: "ammonia", 5: "acetone", 6: "toluene"}   # UCI 270 ids with a C_cr (2, 4: none)
SLOW = {"sample_s": 20.0, "step_s": 60.0}


def series_profile(t: np.ndarray, v: np.ndarray, interp: str = "linear") -> Dict[str, Any]:
    return {"kind": "series", "interp": interp, "t": [round(float(x), 1) for x in t],
            "v": [round(float(x), 4) for x in v]}


def scenario(id_: str, uk: str, source: str, gases: List[Dict[str, Any]], duration: float, *, step_s: float = 2.0,
             location: Optional[Dict[str, bool]] = None, camera: Optional[Dict[str, Any]] = None,
             tags=()) -> Scenario:
    s = Scenario.from_dict({"id": id_, "set": "public", "description_uk": uk, "location": location or GAS_ONLY,
                            "activ": True, "duration_s": float(duration), "event_start_s": None, "gas": gases,
                            "camera": camera or {}, "step_s": step_s, "source": source, "tags": list(tags)})
    s.expected_level = oracle.expected(s)
    return s


def reading(gas: str, unit: str, profile: Dict[str, Any], sample_s: float = 2.0, noise: float = 0.0):
    return {"gas": gas, "unit": unit, "profile": profile, "sample_s": sample_s, "noise": noise}


# --- per data set --------------------------------------------------------------------------------------------------

def drift() -> List[Scenario]:
    pairs = set()
    for path in glob.glob(os.path.join(RAW, "uci_drift", "unzipped", "*.dat")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                gas, conc = line.split(" ", 1)[0].split(";")
                if int(gas) in DRIFT_GASES:
                    pairs.add((int(gas), round(float(conc), 2)))
    out = []
    for gas, conc in sorted(pairs):
        name = DRIFT_GASES[gas]
        prof = {"kind": "step", "base": 0.0, "value": conc, "at": 30}
        s = scenario(f"p_drift_{name}_{str(conc).replace('.', '_')}",
                     f"Лабораторна подача: {name} {conc:g} ppm (крок з чистого повітря на 30 с)", "uci_drift",
                     [reading(name, "ppm", prof)], 120, tags=["step", "lab"])
        s.event_start_s = 30.0
        s.expected_level = oracle.expected(s)
        out.append(s)
    return out


def dynamic(rng: np.random.Generator, n: int = 30, window: int = 600) -> List[Scenario]:
    cache = os.path.join(RAW, "uci_dynamic", "ethylene_CO_1hz.npz")
    if not os.path.exists(cache):
        df = pd.read_csv(os.path.join(RAW, "uci_dynamic", "unzipped", "ethylene_CO.txt"), sep=r"\s+", skiprows=1,
                         header=None, usecols=[0, 1, 2], names=["t", "co", "et"])
        df = df.iloc[::100]
        np.savez(cache, t=df["t"].to_numpy(), co=df["co"].to_numpy())
    data = np.load(cache)
    t, co = data["t"], data["co"]
    starts = sorted(rng.choice(np.arange(0, len(t) - window, window), size=n, replace=False))
    out = []
    for k, i in enumerate(starts):
        seg_t, seg = t[i:i + window] - t[i], co[i:i + window]
        s = scenario(f"p_dynamic_{k:02d}",
                     f"Лабораторна суміш CO з етиленом, зміни кожні 80–120 с (CO {seg.min():.0f}–{seg.max():.0f} ppm)",
                     "uci_dynamic", [reading("carbon_monoxide", "ppm", series_profile(seg_t, seg, "step"))], window,
                     tags=["dynamics", "mixture", "lab"])
        out.append(s)
    return out


def air_quality(rng: np.random.Generator, n: int = 30, hours: int = 6) -> List[Scenario]:
    df = _air_quality_frame()
    ok = df.dropna(subset=["co", "no2"]).reset_index(drop=True)
    out, k = [], 0
    for i in sorted(rng.choice(np.arange(0, len(ok) - hours), size=n * 3, replace=False)):
        seg = ok.iloc[i:i + hours + 1]
        if (seg["when"].diff().dropna() != pd.Timedelta(hours=1)).any():
            continue
        t = np.arange(len(seg)) * 3600.0
        s = scenario(f"p_airq_{k:02d}", f"Міська вулиця {seg['when'].iloc[0]:%Y-%m-%d %H:%M}: CO "
                     f"{seg['co'].min():.1f}–{seg['co'].max():.1f} мг/м³, NO₂ {seg['no2'].max():.0f} мкг/м³",
                     "uci_air_quality",
                     [reading("carbon_monoxide", "mg_m3", series_profile(t, seg["co"].to_numpy()), SLOW["sample_s"]),
                      reading("nitrogen_dioxide", "ug_m3", series_profile(t, seg["no2"].to_numpy()),
                              SLOW["sample_s"])], hours * 3600, step_s=SLOW["step_s"], tags=["background", "city"])
        out.append(s)
        k += 1
        if k >= n:
            break
    return out


def _air_quality_frame() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, "uci_air_quality", "unzipped", "AirQualityUCI.csv"), sep=";", decimal=",")
    df = df.dropna(subset=["Date"])
    df["when"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S")
    out = pd.DataFrame({"when": df["when"], "co": df["CO(GT)"], "no2": df["NO2(GT)"], "s1": df["PT08.S1(CO)"]})
    return out.replace(-200, np.nan)


def occupancy(rng: np.random.Generator, n: int = 20, minutes: int = 180) -> List[Scenario]:
    frames = [pd.read_csv(os.path.join(RAW, "uci_occupancy", "unzipped", f)) for f in
              ("datatraining.txt", "datatest.txt", "datatest2.txt")]
    df = pd.concat(frames).sort_values("date").reset_index(drop=True)
    df["when"] = pd.to_datetime(df["date"])
    out = []
    for k, i in enumerate(sorted(rng.choice(np.arange(0, len(df) - minutes, minutes), size=n, replace=False))):
        seg = df.iloc[i:i + minutes]
        t = (seg["when"] - seg["when"].iloc[0]).dt.total_seconds().to_numpy()
        occupied = seg["Occupancy"].to_numpy()
        persons, inside = [], None
        for ts, o in zip(t, occupied, strict=True):
            if o and inside is None:
                inside = ts
            elif not o and inside is not None:
                persons.append({"known": True, "from": float(inside), "to": float(ts)})
                inside = None
        if inside is not None:
            persons.append({"known": True, "from": float(inside)})
        s = scenario(f"p_office_{k:02d}", f"Офіс {seg['when'].iloc[0]:%Y-%m-%d %H:%M}: CO₂ "
                     f"{seg['CO2'].min():.0f}–{seg['CO2'].max():.0f} ppm, люди присутні "
                     f"{100 * occupied.mean():.0f} % часу", "uci_occupancy",
                     [reading("carbon_dioxide", "ppm", series_profile(t, seg["CO2"].to_numpy()), SLOW["sample_s"])],
                     float(t[-1]), step_s=SLOW["step_s"], location={"camera": True, "gas": True, "mic": False},
                     camera={"persons": persons, "motion": {"kind": "const", "value": 0.0}},
                     tags=["background", "office", "people"])
        out.append(s)
    return out


def _senseurcity_frame() -> pd.DataFrame:
    cache = os.path.join(RAW, "senseurcity", "antwerp_402723_ref.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    cols = ["date", "Ref.CO_ppm", "Ref.CO2", "Ref.PM2.5", "D300", "5325CAT", "OPCN3PM25"]
    df = pd.read_csv(os.path.join(RAW, "senseurcity", "Antwerp_402723.csv"), usecols=cols, encoding="latin-1",
                     low_memory=False)
    df["when"] = pd.to_datetime(df["date"], utc=True)
    df = df.drop(columns="date")
    df.to_pickle(cache)
    return df


def senseurcity(rng: np.random.Generator, n: int = 20, minutes: int = 180) -> List[Scenario]:
    df = _senseurcity_frame()
    ok = df.dropna(subset=["Ref.CO_ppm", "Ref.CO2", "Ref.PM2.5"]).reset_index(drop=True)
    out, k = [], 0
    for i in sorted(rng.choice(np.arange(0, len(ok) - minutes), size=n * 4, replace=False)):
        seg = ok.iloc[i:i + minutes]
        span = (seg["when"].iloc[-1] - seg["when"].iloc[0]).total_seconds()
        if span > minutes * 60 * 1.5:                    # a gap in the reference data
            continue
        t = (seg["when"] - seg["when"].iloc[0]).dt.total_seconds().to_numpy()
        s = scenario(f"p_antwerp_{k:02d}", f"Антверпен, вулиця {seg['when'].iloc[0]:%Y-%m-%d %H:%M}: CO "
                     f"{seg['Ref.CO_ppm'].max():.2f} ppm, CO₂ {seg['Ref.CO2'].max():.0f} ppm, PM2.5 "
                     f"{seg['Ref.PM2.5'].max():.0f} мкг/м³ (еталонна станція)", "senseurcity",
                     [reading("carbon_monoxide", "ppm", series_profile(t, seg["Ref.CO_ppm"].to_numpy()),
                              SLOW["sample_s"]),
                      reading("carbon_dioxide", "ppm", series_profile(t, seg["Ref.CO2"].to_numpy()), SLOW["sample_s"]),
                      reading("pm2_5", "ug_m3", series_profile(t, seg["Ref.PM2.5"].to_numpy()), SLOW["sample_s"])],
                     float(t[-1]), step_s=SLOW["step_s"], tags=["background", "city"])
        out.append(s)
        k += 1
        if k >= n:
            break
    return out


def _iscape_frames():
    ref = pd.read_csv(os.path.join(RAW, "iscape", "2019-03_EXT_UCD_URBAN_BACKGROUND_API_CITY_COUNCIL_REF.csv"))
    ref["when"] = pd.to_datetime(ref["Time"]).dt.tz_localize("Europe/Dublin", ambiguous="NaT",
                                                               nonexistent="NaT").dt.tz_convert("UTC")
    ref = ref.dropna(subset=["when", "CO_ppm"])
    kit = pd.read_csv(os.path.join(RAW, "iscape", "5262_PROCESSED.csv"), usecols=["Time", "CO_DELTAS_OVL_0-5-50"])
    kit["when"] = pd.to_datetime(kit["Time"], utc=True)
    return ref, kit


def iscape(rng: np.random.Generator, n: int = 10, hours: int = 6) -> List[Scenario]:
    ref, _ = _iscape_frames()
    ref = ref.reset_index(drop=True)
    per = hours * 4
    out, k = [], 0
    for i in sorted(rng.choice(np.arange(0, len(ref) - per), size=n * 4, replace=False)):
        seg = ref.iloc[i:i + per + 1]
        span = (seg["when"].iloc[-1] - seg["when"].iloc[0]).total_seconds()
        if span > hours * 3600 * 1.2:
            continue
        t = (seg["when"] - seg["when"].iloc[0]).dt.total_seconds().to_numpy()
        s = scenario(f"p_dublin_{k:02d}", f"Дублін, міський фон {seg['when'].iloc[0]:%Y-%m-%d %H:%M}: CO "
                     f"{seg['CO_ppm'].min():.2f}–{seg['CO_ppm'].max():.2f} ppm (еталон міської ради)", "iscape",
                     [reading("carbon_monoxide", "ppm", series_profile(t, seg["CO_ppm"].clip(lower=0).to_numpy()),
                              SLOW["sample_s"])], float(t[-1]), step_s=SLOW["step_s"], tags=["background", "city"])
        out.append(s)
        k += 1
        if k >= n:
            break
    return out


def _smoke_frame() -> pd.DataFrame:
    cache = os.path.join(RAW, "epa_smoke", "hourly.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    path = glob.glob(os.path.join(RAW, "epa_smoke", "unzipped", "*", "Finaldataset_correcteddatasetwholding_*.csv"))[0]
    df = pd.read_csv(path, usecols=["hr", "id", "PA", "ref", "adj"])
    df["when"] = pd.to_datetime(df["hr"])
    df = df.drop(columns="hr").dropna(subset=["ref"])
    # one row per correction type and hour: PA / ref are the same, adj = median over the EPA corrections
    df = df.groupby(["id", "when"], as_index=False).agg(PA=("PA", "first"), ref=("ref", "first"), adj=("adj", "median"))
    df = df.sort_values(["id", "when"]).reset_index(drop=True)
    df.to_pickle(cache)
    return df


def smoke(rng: np.random.Generator, n_danger: int = 60, n_calm: int = 15, hours: int = 6) -> List[Scenario]:
    df = _smoke_frame()
    crit = oracle.gas_table().get("pm2_5").c_crit
    picks: Dict[str, List[Any]] = {"danger": [], "calm": []}
    for sid, g in df.groupby("id"):
        g = g.reset_index(drop=True)
        if len(g) <= hours:
            continue
        roll = g["ref"].rolling(hours + 1).max().shift(-hours)
        hot = np.flatnonzero(roll.to_numpy() >= 0.45 * crit)
        calm = np.flatnonzero(roll.to_numpy() < 0.1 * crit)
        for kind, idx in (("danger", hot), ("calm", calm)):
            taken: List[int] = []
            for i in rng.permutation(idx):                     # up to 4 windows per station, ≥ 1 day apart
                if all(abs(int(i) - j) >= 24 for j in taken):
                    taken.append(int(i))
                if len(taken) >= 4:
                    break
            picks[kind] += [(sid, g, i) for i in taken]
    out = []
    for kind, n in (("danger", n_danger), ("calm", n_calm)):
        chosen = [picks[kind][i] for i in sorted(rng.choice(len(picks[kind]), size=min(n, len(picks[kind])),
                                                            replace=False))]
        for k, (sid, g, i) in enumerate(chosen):
            seg = g.iloc[i:i + hours + 1]
            if (seg["when"].diff().dropna() != pd.Timedelta(hours=1)).any():
                continue
            t = np.arange(len(seg)) * 3600.0
            s = scenario(f"p_smoke_{kind}_{k:02d}", f"Дим лісових пожеж, станція {sid} "
                         f"{seg['when'].iloc[0]:%Y-%m-%d %H:%M}: PM2.5 {seg['ref'].min():.0f}–{seg['ref'].max():.0f}"
                         f" мкг/м³ (еталонний монітор)", "epa_smoke",
                         [reading("pm2_5", "ug_m3", series_profile(t, seg["ref"].clip(lower=0).to_numpy()),
                                  SLOW["sample_s"])], hours * 3600, step_s=SLOW["step_s"],
                         tags=["smoke", kind])
            out.append(s)
    return out


# --- sensor error ----------------------------------------------------------------------------------------------------

def residual_row(name: str, sensor: str, gas: str, unit: str, est: np.ndarray, ref: np.ndarray, note: str = ""
                 ) -> Dict[str, Any]:
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref = est[ok], ref[ok]
    res = est - ref
    sub = oracle.gas_table().get(gas)
    crit = sub.ratio(1.0, unit) if sub is not None else None          # C_cr share of one unit
    to_x = (lambda v: v * crit) if crit else (lambda v: np.nan)
    return {"dataset": name, "sensor": sensor, "gas": gas, "unit": unit, "n": int(len(res)),
            "ref_mean": float(np.mean(ref)), "ref_max": float(np.max(ref)), "bias": float(np.mean(res)),
            "rmse": float(np.sqrt(np.mean(res ** 2))), "mae": float(np.mean(np.abs(res))),
            "p05": float(np.percentile(res, 5)), "p50": float(np.percentile(res, 50)),
            "p95": float(np.percentile(res, 95)), "r": float(np.corrcoef(est, ref)[0, 1]),
            "rmse_x": float(to_x(np.sqrt(np.mean(res ** 2)))),
            "delta_x": float(to_x(np.percentile(np.abs(res), 90))), "note": note}


def sensor_errors() -> List[Dict[str, Any]]:
    rows = []
    sec = _senseurcity_frame()
    rows.append(residual_row("senseurcity", "ELT D-300 (NDIR)", "carbon_dioxide", "ppm", sec["D300"].to_numpy(float),
                             sec["Ref.CO2"].to_numpy(float), "заводське калібрування"))
    for col, name in (("5325CAT", "Plantower PMS5003 (CF=ATM)"), ("OPCN3PM25", "Alphasense OPC-N3")):
        rows.append(residual_row("senseurcity", name, "pm2_5", "ug_m3", sec[col].to_numpy(float),
                                 sec["Ref.PM2.5"].to_numpy(float), "заводське калібрування"))
    ref, kit = _iscape_frames()
    kit15 = kit.set_index("when")["CO_DELTAS_OVL_0-5-50"].resample("15min").mean()
    joined = ref.set_index("when")[["CO_ppm"]].join(kit15, how="inner")
    rows.append(residual_row("iscape", "Alphasense CO-B4 (Smart Citizen)", "carbon_monoxide", "ppm",
                             joined["CO_DELTAS_OVL_0-5-50"].to_numpy(float), joined["CO_ppm"].to_numpy(float),
                             "оцінка проєкту iSCAPE, 15-хв середні"))
    aq = _air_quality_frame().dropna(subset=["co", "s1"])
    half = len(aq) // 2
    fit = np.polyfit(aq["s1"].iloc[:half], aq["co"].iloc[:half], 1)
    rows.append(residual_row("uci_air_quality", "MOS PT08.S1 (лінійне калібрування на 1-й половині року)",
                             "carbon_monoxide", "mg_m3", np.polyval(fit, aq["s1"].iloc[half:]),
                             aq["co"].iloc[half:].to_numpy(float), "перевірка на 2-й половині року"))
    sm = _smoke_frame()
    rows.append(residual_row("epa_smoke", "PurpleAir (PMS5003), сирі", "pm2_5", "ug_m3", sm["PA"].to_numpy(float),
                             sm["ref"].to_numpy(float), "погодинні, з димом"))
    rows.append(residual_row("epa_smoke", "PurpleAir (PMS5003), скориговані EPA", "pm2_5", "ug_m3",
                             sm["adj"].to_numpy(float), sm["ref"].to_numpy(float), "погодинні, з димом"))
    path = glob.glob(os.path.join(RAW, "epa_collocation", "unzipped", "*", "Full24hrdataset.csv"))[0]
    co = pd.read_csv(path, usecols=["PM25FM", "PM25cf1", "PM25PARHcor"])
    rows.append(residual_row("epa_collocation", "PurpleAir (PMS5003), сирі CF=1", "pm2_5", "ug_m3",
                             co["PM25cf1"].to_numpy(float), co["PM25FM"].to_numpy(float), "добові середні"))
    rows.append(residual_row("epa_collocation", "PurpleAir (PMS5003), корекція з RH", "pm2_5", "ug_m3",
                             co["PM25PARHcor"].to_numpy(float), co["PM25FM"].to_numpy(float), "добові середні"))
    return rows


def turbulence() -> Dict[str, Any]:
    """:return: fluctuation of the MOS signals during a release relative to their response (change from the baseline
    before the release): the short-term std around the moving mean / the mean response"""
    cvs = []
    for path in sorted(glob.glob(os.path.join(RAW, "uci_turbulent", "unzipped", "dataset_twosources_downsampled",
                                              "*"))):
        name = os.path.basename(path)
        if "_n_" in name and name.endswith("_n"):
            continue
        x = np.loadtxt(path, delimiter=",")
        if x.ndim != 2 or len(x) < 200:
            continue
        signal = x[:, 3:]
        t = x[:, 0]
        release = (t > 60) & (t < 180)                     # the gas is released between 60 s and 180 s
        if release.sum() < 50:
            continue
        seg, base = signal[release], signal[t < 55].mean(axis=0) if (t < 55).sum() else signal[0]
        trend = pd.DataFrame(seg).rolling(50, center=True, min_periods=1).mean().to_numpy()
        response = np.abs(trend.mean(axis=0) - base)          # the sensors' change caused by the gas
        keep = response > 1e-6
        if keep.any():
            cvs.append(float(np.median(np.std(seg - trend, axis=0)[keep] / response[keep])))
    return {"trials": len(cvs), "cv_median": float(np.median(cvs)) if cvs else None,
            "cv_p90": float(np.percentile(cvs, 90)) if cvs else None}


# --- report ---------------------------------------------------------------------------------------------------------

def datasets_md(counts: Dict[str, Dict[str, int]], errors: List[Dict[str, Any]], turb: Dict[str, Any],
                record: Dict[str, Any]) -> str:
    specs = registry()
    lines = ["# Публічні дані газових сенсорів (T1a)", "",
             f"Згенеровано `python -m tests.campaign.public_data.convert` ({record['date']}, seed {record['seed']}, "
             f"git {record['git_commit']}, конфіг {record['config_hash']}). Файли завантажує "
             "`python -m tests.campaign.public_data.download` (sha256 у `tests/campaign/public_data/datasets.yaml`).",
             "", "| Набір даних | Стаття | Сенсор | Гази | Діапазон | Використано | Ліцензія |",
             "| -- | -- | -- | -- | -- | -- | -- |"]
    for key, spec in specs.items():
        c = counts.get(key, {})
        used = []
        if c.get("scenarios"):
            used.append(f"{c['scenarios']} сценаріїв ({c.get('calm', 0)} без небезпеки, {c.get('danger', 0)} "
                        f"з небезпекою)")
        if c.get("samples"):
            used.append(f"{c['samples']} пар сенсор–еталон")
        if c.get("note"):
            used.append(c["note"])
        papers = "; ".join(spec.get("papers") or [])
        lines.append(f"| {spec['name']} | {papers} | {spec['sensor']} | {spec['gases']} | {spec['range']} | "
                     f"{'; '.join(used) or '—'} | {spec['licence']} |")
    lines += ["", "Гази без C_cr у `config/gases.yaml` (етилен, метан, ацетальдегід, бензол) не використано: для них "
              "система не має шкали.", "", "## Похибка сенсорів відносно еталону", "",
              "δ_x = 90-й перцентиль |сенсор − еталон| / C_cr — ширина коридору типу 2 для вхідної концентрації.", "",
              "| Набір | Сенсор | Газ | n | Середнє еталону | Зміщення | RMSE | r | RMSE / C_cr | δ_x |",
              "| -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |"]
    for e in errors:
        lines.append(f"| {e['dataset']} | {e['sensor']} | {e['gas']} | {e['n']} | {e['ref_mean']:.2f} {e['unit']} | "
                     f"{e['bias']:+.2f} | {e['rmse']:.2f} | {e['r']:.2f} | {e['rmse_x']:.4f} | {e['delta_x']:.4f} |")
    lines += ["", f"Турбулентні шлейфи (UCI 309, {turb['trials']} подач газу): відносна флуктуація сигналу "
              f"MOS-сенсорів під час подачі відносно їхнього відгуку на газ — медіана {turb['cv_median']:.3f}, "
              f"90-й перцентиль {turb['cv_p90']:.3f} "
              "(модель шуму для згенерованих шлейфів у напівсинтетичному наборі).", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    record = run_record("T1a", args.seed)
    folder = os.path.join(SCENARIOS, "public")
    for path in glob.glob(os.path.join(folder, "*.yaml")):
        os.remove(path)
    made: Dict[str, List[Scenario]] = {}
    for key, fn in (("uci_drift", lambda: drift()), ("uci_dynamic", lambda: dynamic(rng)),
                    ("uci_air_quality", lambda: air_quality(rng)), ("uci_occupancy", lambda: occupancy(rng)),
                    ("senseurcity", lambda: senseurcity(rng)), ("iscape", lambda: iscape(rng)),
                    ("epa_smoke", lambda: smoke(rng))):
        made[key] = fn()
        for s in made[key]:
            save(s, folder)
        print(f"{key}: {len(made[key])} scenarios", flush=True)
    errors = sensor_errors()
    turb = turbulence()
    counts: Dict[str, Dict[str, Any]] = {}
    for key, items in made.items():
        danger = sum(s.expected_level in ("H", "HH") for s in items)
        counts[key] = {"scenarios": len(items), "danger": danger, "calm": len(items) - danger}
    for e in errors:
        counts.setdefault(e["dataset"], {})["samples"] = counts.get(e["dataset"], {}).get("samples", 0) + e["n"]
    counts.setdefault("uci_turbulent", {})["note"] = f"модель шуму з {turb['trials']} подач"
    counts.setdefault("graphene", {})["note"] = "напівсинтетичний набір T1 (відтворення кривих через модель)"
    out = out_dir("T1a")
    write_csv(os.path.join(out, "sensor_error.csv"), errors, record)
    rows = [{"dataset": k, **v} for k, v in counts.items()]
    write_csv(os.path.join(out, "scenario_counts.csv"), rows, record)
    write_json(os.path.join(out, "turbulence.json"), {**turb, "record": record})
    with open(os.path.join(out, "datasets.md"), "w", encoding="utf-8") as f:
        f.write(datasets_md(counts, errors, turb, record))
    total = sum(len(v) for v in made.values())
    danger = sum(c.get("danger", 0) for c in counts.values())
    print(f"{total} public scenarios ({danger} with danger) → {os.path.relpath(folder, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
