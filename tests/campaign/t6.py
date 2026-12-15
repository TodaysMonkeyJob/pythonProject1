"""
T6 (TOD-78, TOD-81) the test report: ``reports/tests/REPORT_uk.md`` (+ ``.pdf``, ``.docx``) generated from the
result files of T1a–T5 (no number typed by hand). It is written for readers who never saw the code: no file names,
stage names or code identifiers in the text (``check_text`` fails the build), formulas in LaTeX math (typeset by
``tools/logic_docs/texmath``), numbered references with checked DOIs::

    python -m tests.campaign.t6 [--no-pdf]

Template: ``tests/campaign/report_uk.md.j2`` (Jinja2). Same writing rules as the system documentation: what was done
and what came out, short sentences, plain language. Numbers the text quotes come from the result files, the configs
or the campaign's own constants (``constants()``); ``inventory()`` lists every result file of T1a–T5 so the report
includes or links all of them (``tests/test_campaign.py`` checks it).
"""
import argparse
import json
import os
import re
from importlib import metadata
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from tests.campaign.common import CAMPAIGN, REPORTS, read_csv

TEMPLATE = "report_uk.md.j2"
TITLE = "Тестування автономної системи безпеки — звіт"
REPORT = os.path.join(REPORTS, "REPORT_uk.md")
LEVEL_UK = {"L": "L", "M": "M", "H": "H", "HH": "HH"}
TABLE_UK = {"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}
TASKS = ("T1a", "T1", "T2", "T3", "T4", "T5")
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "PyYAML", "Jinja2", "faster-whisper",
            "ctranslate2", "torch", "ultralytics", "opencv-python", "webrtcvad", "psutil")
SENSOR_UK = {"gas": "газ", "camera": "камера", "mic": "мікрофон", "graphene": "графеновий сенсор"}
GROUP_UK = {"background": "фон", "camera": "камера", "combined": "кілька підсистем", "gas": "газ",
            "graphene": "графеновий сенсор", "sound": "звук"}
T4_UK = {"uk": "українська", "en": "англійська", "fleurs": "FLEURS", "tts": "синтез", "fleurs+tts": "FLEURS + синтез",
         "calm": "спокійне", "danger": "небезпечне", "mixed": "змішане", "normal": "звичайне", "shout": "крик",
         "far": "далеко", "clean": "без шуму", "babble": "гомін людей", "white": "білий шум",
         "civil": "цивільна небезпека", "crime": "злочин", "fire": "пожежа", "help": "заклик по допомогу",
         "medical": "медична допомога"}
STAGE_UK = {
    "gas: conversion to C / C_cr": "газ: перерахунок у частку критичної концентрації",
    "gas: mixture index + dynamics (event intake)": "газ: індекс суміші й зміна (прийом події)",
    "gas: lower level + R1": "газ: нижній рівень і R1",
    "camera: R2": "камера: R2",
    "microphone: R3": "мікрофон: R3",
    "decision: whole location (subsystems + top)": "рішення для локації (підсистеми + верхній рівень)",
    "gas: sensor frame parsing (PMS5003)": "газ: розбір кадру сенсора (PMS5003)",
    "gas: graphene model (classifier + regressor)": "газ: модель графенового сенсора (класифікатор + регресор)",
    "camera: frame capture (JPEG decode)": "камера: отримання кадру (декодування JPEG)",
    "camera: motion (adaptive MOG2)": "камера: рух (адаптивний MOG2)",
    "camera: face detection (YuNet)": "камера: пошук облич (YuNet)",
    "camera: face embedding (SFace)": "камера: ознаки обличчя (SFace)",
    "microphone: lexicon lookup + threat t": "мікрофон: пошук у словнику і загроза t",
    "microphone: WAV read": "мікрофон: читання WAV",
    "end to end: event → decision in the log (one process)": "наскрізно: подія → рішення в журналі (один процес)",
    "end to end: event → bus → decision process → log (two processes)":
        "наскрізно: подія → шина → процес рішень → журнал (два процеси)"}
CHECK_UK = {"sensor_error": "помилка читання", "flat_readings": "завмерлі покази", "noisy": "шум",
            "spikes": "стрибки", "out_of_range": "показ поза діапазоном", "no_frames": "немає кадрів",
            "frozen_frame": "завмерлий кадр", "lens_covered": "закритий об'єктив", "camera_moved": "камеру зрушено",
            "no_signal": "немає сигналу", "digital_silence": "цифрова тиша", "clipping": "перевантаження"}
WAY_UK = {"absent_L": "вважати відсутній вхід низьким (L)", "two_input_table": "таблиця з двома входами",
          "unknown_corridor": "коридор для несправного сенсора"}
# TOD-81: numbered references in the order of first citation; every DOI checked at doi.org / Crossref / DataCite
REFERENCES = (
    ("vergara2012", "Vergara A., Vembu S., Ayhan T., Ryan M. A., Homer M. L., Huerta R. Chemical gas sensor drift "
                    "compensation using classifier ensembles // Sensors and Actuators B: Chemical. 2012. Vol. "
                    "166–167. P. 320–329. DOI: 10.1016/j.snb.2012.01.074."),
    ("rodriguez2014", "Rodríguez-Luján I., Fonollosa J., Vergara A., Homer M., Huerta R. On the calibration of sensor"
                      " arrays for pattern recognition using the minimal number of experiments // Chemometrics and "
                      "Intelligent Laboratory Systems. 2014. Vol. 130. P. 123–134. DOI: "
                      "10.1016/j.chemolab.2013.10.012."),
    ("fonollosa2015", "Fonollosa J., Sheik S., Huerta R., Marco S. Reservoir computing compensates slow response of "
                      "chemosensor arrays exposed to fast varying gas concentrations in continuous monitoring // "
                      "Sensors and Actuators B: Chemical. 2015. Vol. 215. P. 618–629. DOI: 10.1016/j.snb.2015.03.028."),
    ("fonollosa2014", "Fonollosa J., Rodríguez-Luján I., Trincavelli M., Vergara A., Huerta R. Chemical "
                      "discrimination in turbulent gas mixtures with MOX sensors validated by gas chromatography-mass"
                      " spectrometry // Sensors. 2014. Vol. 14, No. 10. P. 19336–19353. DOI: 10.3390/s141019336."),
    ("devito2008", "De Vito S., Massera E., Piga M., Martinotto L., Di Francia G. On field calibration of an "
                   "electronic nose for benzene estimation in an urban pollution monitoring scenario // Sensors and "
                   "Actuators B: Chemical. 2008. Vol. 129, No. 2. P. 750–757. DOI: 10.1016/j.snb.2007.09.060."),
    ("candanedo2016", "Candanedo L. M., Feldheim V. Accurate occupancy detection of an office room from light, "
                      "temperature, humidity and CO2 measurements using statistical learning models // Energy and "
                      "Buildings. 2016. Vol. 112. P. 28–39. DOI: 10.1016/j.enbuild.2015.11.071."),
    ("vanpoppel2023", "Van Poppel M., Schneider P., Peters J., Yatkin S., Gerboles M., Matheeussen C., Bartonova A., "
                      "Davila S., Signorini M., Vogt M., Dauge F., Skaar J., et al. SensEURCity: A multi-city air "
                      "quality dataset collected for 2020/2021 using open low-cost sensor systems // Scientific Data."
                      " 2023. Vol. 10. Art. 322. DOI: 10.1038/s41597-023-02135-w."),
    ("senseurcity_data", "Yatkin S., Gerboles M., Van Poppel M., Schneider P., Peters J., Matheeussen C., Bartonova "
                         "A., Davila S., et al. SensEURCity: A multi-city air quality dataset collected using "
                         "networks of open low-cost sensor systems. Version 3.0.0. Zenodo, 2025. DOI: "
                         "10.5281/zenodo.17858205."),
    ("iscape_data", "González Ó., Barberán V., Camprodon G., Gharbia S., Pilla F., Ottosen T.-B., Kumar P., "
                    "Kalaiarasan G., et al. iSCAPE Outdoor Sensor Deployment Data. Zenodo, 2019. DOI: "
                    "10.5281/zenodo.3570700."),
    ("camprodon2019", "Camprodon G., González Ó., Barberán V., Pérez M., Smári V., de Heras M. Á., Bizzotto A. Smart "
                      "Citizen Kit and Station: An open environmental monitoring system for citizen participation and"
                      " scientific experimentation // HardwareX. 2019. Vol. 6. Art. e00070. DOI: "
                      "10.1016/j.ohx.2019.e00070."),
    ("barkjohn2022", "Barkjohn K. K., Holder A. L., Frederick S. G., Clements A. L. Correction and accuracy of "
                     "PurpleAir PM2.5 measurements for extreme wildfire smoke // Sensors. 2022. Vol. 22, No. 24. Art."
                     " 9669. DOI: 10.3390/s22249669."),
    ("epa_smoke_data", "U.S. EPA Office of Research and Development. Dataset: Correction and accuracy of PurpleAir "
                       "PM2.5 measurements for extreme wildfire smoke. 2023. DOI: 10.23719/1528138."),
    ("barkjohn2021", "Barkjohn K. K., Gantt B., Clements A. L. Development and application of a United States-wide "
                     "correction for PM2.5 data collected with the PurpleAir sensor // Atmospheric Measurement "
                     "Techniques. 2021. Vol. 14. P. 4617–4637. DOI: 10.5194/amt-14-4617-2021."),
    ("epa_us_data", "U.S. EPA Office of Research and Development. Dataset: Development and application of a United "
                    "States-wide correction for PM2.5 data collected with the PurpleAir sensor. 2021. DOI: "
                    "10.23719/1522388."),
    ("conneau2023", "Conneau A., Ma M., Khanuja S., Zhang Y., Axelrod V., Dalmia S., Riesa J., Rivera C., Bapna A. "
                    "FLEURS: Few-shot learning evaluation of universal representations of speech // 2022 IEEE Spoken "
                    "Language Technology Workshop (SLT). 2023. P. 798–805. DOI: 10.1109/SLT54892.2023.10023141."),
    ("radford2023", "Radford A., Kim J. W., Xu T., Brockman G., McLeavey C., Sutskever I. Robust speech recognition "
                    "via large-scale weak supervision // Proceedings of the 40th International Conference on Machine "
                    "Learning. PMLR, 2023. Vol. 202. P. 28492–28518. DOI: 10.48550/arXiv.2212.04356."),
)
DATASET_REFS = {"uci_drift": ("vergara2012", "rodriguez2014"), "uci_dynamic": ("fonollosa2015",),
                "uci_turbulent": ("fonollosa2014",), "uci_air_quality": ("devito2008",),
                "uci_occupancy": ("candanedo2016",), "senseurcity": ("vanpoppel2023", "senseurcity_data"),
                "iscape": ("iscape_data", "camprodon2019"), "epa_smoke": ("barkjohn2022", "epa_smoke_data"),
                "epa_collocation": ("barkjohn2021", "epa_us_data")}
# TOD-81: the report is for readers who never saw the code — the build fails on any of these in its text
FORBIDDEN = ((r"\bT[0-9]", "назва етапу"), (r"\.(csv|json|ya?ml|md|py|pt|gz)\b", "назва файлу"),
             (r"Джерело:", "рядок «Джерело»"), (r"Apple|macOS|Darwin", "марка комп'ютера"), (r"Azure", "хмара"),
             (r"[Пп]олітик", "слово «політика»"), (r"`", "код"), (r"\b[a-z]+_[a-z_]+\b", "ідентифікатор коду"),
             (r"Hierarchical|FuzzySystem|SUSTAIN|WARMUP", "назва з коду"))


def cite(keys) -> str:
    """:return: «[1, 2]» for reference keys"""
    order = [k for k, _ in REFERENCES]
    return "[" + ", ".join(str(order.index(k) + 1) for k in keys) + "]"


def check_text(text: str) -> List[str]:
    """:return: problems of the report's text for a reader without the code (link targets are not text)"""
    visible = re.sub(r"\]\([^)]*\)", "]", text)
    visible = re.sub(r"\$\$.*?\$\$", "", visible, flags=re.S)    # formulas: letters and indices, not code
    visible = re.sub(r"\$[^$]*\$", "", visible)
    problems = []
    for pattern, what in FORBIDDEN:
        for m in re.finditer(pattern, visible):
            line = visible[:m.start()].count("\n") + 1
            problems.append(f"line {line}: {what}: {visible[max(0, m.start() - 30):m.end() + 30]!r}")
    return problems


def platform(machine: Dict[str, Any]) -> str:
    """The test computer in words: a Raspberry Pi by its model, RAM and OS; any other computer without a brand"""
    cpu = str(machine.get("cpu", ""))
    if "raspberry" in cpu.lower() or "raspberry" in str(machine.get("model", "")).lower():
        return f"{machine.get('model') or cpu}, {num(machine.get('ram_gb'), 1)} ГБ RAM, {machine.get('os')}"
    return f"настільний комп'ютер, {machine.get('cores')} ядер, {num(machine.get('ram_gb'), 0)} ГБ RAM"


# every result file of T1a–T5: (pattern, what it holds) — the report's appendix lists them all
DESCRIBE = (
    (r"datasets\.md", "публічні набори даних: сенсори, ліцензії, статті для цитування"),
    (r"scenario_counts\.csv", "скільки сценаріїв дав кожен публічний набір"),
    (r"sensor_error\.csv", "похибка сенсорів проти еталону (зміщення, RMSE, δ_x)"),
    (r"turbulence\.json", "модель шуму показів з турбулентних подач (UCI 309)"),
    (r"results_([\w.]+)\.csv", "рівень системи для кожного сценарію набору"),
    (r"steps_([\w.]+)\.jsonl\.gz", "покроковий журнал рішень набору (входи, правила, R)"),
    (r"scores\.csv", "точність, пропущені загрози, хибні тривоги, затримка за набором і підходом"),
    (r"confusion\.csv", "матриці «очікуваний рівень × рівень системи» у числах"),
    (r"confusion_([\w.]+)_sustained\.png", "матриця для стійкого рівня"),
    (r"confusion_([\w.]+)\.png", "матриця для найвищого рівня"),
    (r"groups\.csv", "напівсинтетичний набір за групами"),
    (r"edge\.csv", "граничні випадки: дозволені рівні й отриманий"),
    (r"montecarlo\.json", "Монте-Карло: розподіл рівнів, монотонність"),
    (r"montecarlo_sample\.csv", "Монте-Карло: вибірка входів і рішень"),
    (r"montecarlo_violations\.csv", "Монте-Карло: кроки, де R спадає при зростанні входу"),
    (r"montecarlo_jumps\.csv", "Монте-Карло: стрибки R (порожній, якщо стрибків немає)"),
    (r"montecarlo_r\.png", "розподіл R на випадкових входах"),
    (r"surfaces\.csv", "показники кожної поверхні"),
    (r"analysis\.json", "показники поверхонь і висновки до них"),
    (r"surface_top_([\w.]+)_3d\.png", "верхній рівень, тривимірні поверхні"),
    (r"surface_([\w.]+)\.png", "поверхня «вхід → вихід»"),
    (r"top_difference\.png", "різниця двох підходів верхнього рівня"),
    (r"it2_width_pm25\.png", "ширина коридору типу 2 для PM2.5"),
    (r"configurations\.csv", "конфігурації сенсорів: точність і помилки"),
    (r"configurations\.png", "конфігурації сенсорів, рисунок"),
    (r"failures\.csv", "збої: виявлення, пропущені загрози, хибні HH за типом"),
    (r"failure_runs\.csv", "збої: кожен прогін окремо"),
    (r"detection_time\.png", "час виявлення збою"),
    (r"self_diagnostics_false\.csv", "перевірки самодіагностики на справних сенсорах"),
    (r"two_input_tables\.md", "двовходові таблиці для локації без одного сенсора"),
    (r"fragments\.csv", "кожен фрагмент мовлення: еталон, розпізнаний текст, WER, знайдені слова"),
    (r"audio_list\.csv", "аудіофайли, їх джерела й ліцензії"),
    (r"by_([\w.]+)\.csv", "показники мовлення за групою"),
    (r"lost_words\.csv", "небезпечні слова, які загубило розпізнавання"),
    (r"false_finds\.csv", "слова, знайдені на спокійному мовленні"),
    (r"stages\.csv", "час кожного етапу"),
    (r"stages\.png", "час етапів, рисунок"),
    (r"cameras\.csv", "пам'ять, кадри й CPU залежно від кількості камер"),
    (r"ram_vs_cameras\.png", "пам'ять і кадри залежно від кількості камер"),
    (r"locations\.csv", "час рішення залежно від кількості локацій"),
    (r"locations_scaling\.png", "час рішення залежно від кількості локацій, рисунок"),
    (r"latency_e2e\.png", "розподіл наскрізної затримки"),
    (r"summary\.json", "підсумок етапу (числа, які цитує звіт)"),
    (r"summary\.md", "короткий підсумок етапу"),
)


def _json(task: str, name: str = "summary.json") -> Optional[Dict[str, Any]]:
    path = os.path.join(REPORTS, task, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _csv(task: str, name: str) -> List[Dict[str, str]]:
    path = os.path.join(REPORTS, task, name)
    return read_csv(path) if os.path.exists(path) else []


def num(x: Any, digits: int = 2) -> str:
    """A number in Ukrainian notation (decimal comma); '—' for nothing"""
    if x is None or x == "":
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v.is_integer() and digits <= 2 and abs(v) >= 1:
        return f"{int(v)}"
    return f"{v:.{digits}f}".replace(".", ",")


def uk(text: Any) -> str:
    """Decimal points of a generated sentence → decimal commas"""
    import re

    return re.sub(r"(\d)\.(\d)", r"\1,\2", str(text))


def pct(x: Any, digits: int = 0) -> str:
    if x is None or x == "":
        return "—"
    return f"{100 * float(x):.{digits}f}".replace(".", ",") + " %"


def describe(name: str) -> str:
    for pattern, text in DESCRIBE:
        if re.fullmatch(pattern, name):
            return text
    return ""


def inventory() -> List[Dict[str, str]]:
    """:return: every result file of T1a–T5 with its description (the appendix lists them all)"""
    out = []
    for task in TASKS:
        folder = os.path.join(REPORTS, task)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            out.append({"task": task, "name": name, "path": f"{task}/{name}", "text": describe(name),
                        "figure": name.endswith(".png"), "caption": caption(task, name)})
    return out


SET_UK = {"clean": "чисті сценарії", "semi": "напівсинтетичні сценарії", "public": "сценарії з публічних даних"}


def caption(task: str, name: str) -> str:
    """Ukrainian caption of a figure of the appendix, from the result files' own titles"""
    stem = name[:-4] if name.endswith(".png") else name
    if stem.startswith("confusion_") and stem.endswith("_sustained"):
        kind = SET_UK.get(stem[len("confusion_"):-len("_sustained")], stem)
        return f"Стійкий рівень, {kind}: очікуваний рівень проти рівня системи"
    if stem.startswith("surface_top_") and stem.endswith("_3d"):
        return f"Верхній рівень R(R1, R2) у 3D при R3 = 0; 0,25; 0,5; 0,75; 1 — {TABLE_UK.get(stem[12:-3], stem)}"
    text = describe(name)
    return text[:1].upper() + text[1:]


def versions() -> List[Dict[str, str]]:
    out = []
    for package in PACKAGES:
        try:
            out.append({"package": package, "version": metadata.version(package)})
        except metadata.PackageNotFoundError:
            continue
    return out


def constants() -> Dict[str, Any]:
    """Numbers the text quotes that are not results: from the configs and the campaign's own constants"""
    import numpy as np
    import yaml

    from core.fuzzy.membership import evaluate, parse_term
    from tests.campaign import oracle, runner, t3
    from tests.campaign.common import V2
    from tests.campaign.scenario import Scenario
    from tests.campaign.streams import DEFAULT_KIT

    with open(os.path.join(V2, "common.yaml"), encoding="utf-8") as f:
        common = yaml.safe_load(f)
    with open(os.path.join(V2, "hierarchy.yaml"), encoding="utf-8") as f:
        hierarchy = yaml.safe_load(f)
    risk = common["risk"]["terms"]
    x = np.linspace(0, 1, 3001)
    low, mid = (np.asarray(evaluate(parse_term(risk[t]), x), dtype=float) for t in ("L", "M"))
    pm = next(g for g in DEFAULT_KIT if g["gas"] == "pm2_5")
    c_crit = oracle.gas_table().get("pm2_5").c_crit
    defaults = Scenario.from_dict({"id": "", "set": "", "description_uk": "", "duration_s": 0})
    return {"pm25_background": pm["profile"]["value"], "pm25_background_x": pm["profile"]["value"] / c_crit,
            "pm25_c_crit": c_crit, "moderate_start": common["concentration"]["terms"]["moderate"][1],
            "l_centroid": float((x * low).sum() / low.sum()),
            "lm_boundary": float(x[int(np.argmin(np.where((low > 0) & (mid > 0), np.abs(low - mid), np.inf)))]),
            "threat_police": oracle.threat_of("Поліція!", 30), "threat_help": oracle.threat_of("Допоможіть!", 12),
            "threat_high_full": common["threat"]["terms"]["H"][2],
            "loud_high_full": common["loudness"]["terms"]["H"][2],
            "preroll_s": defaults.preroll_s, "step_s": defaults.step_s, "sustain": runner.SUSTAIN,
            "sustain_s": runner.SUSTAIN * defaults.step_s, "warmup_s": runner.WARMUP,
            "fault_lead_s": t3.FAULT_LEAD_S, "stale_s": hierarchy["air"]["stale_sec"],
            "window_s": hierarchy["air"]["window_sec"]}


def context() -> Dict[str, Any]:
    t1, t2, t3, t4, t5 = (_json(t) for t in ("T1", "T2", "T3", "T4", "T5"))
    t2a = _json("T2", "analysis.json")
    counts = _csv("T1a", "scenario_counts.csv")
    groups = _csv("T1", "groups.csv")
    edge = _csv("T1", "edge.csv")
    return {"t1": t1, "t2": t2a, "t3": t3, "t4": t4, "t5": t5, "t1a_counts": counts,
            "t1a_errors": _csv("T1a", "sensor_error.csv"), "t1a_turbulence": _json("T1a", "turbulence.json"),
            "groups": groups, "edge_failed": [e for e in edge if e.get("passed") == "False"],
            "edge_n": len(edge), "edge_passed": sum(e.get("passed") == "True" for e in edge),
            "t3_failures": _csv("T3", "failures.csv"), "t3_configs": _csv("T3", "configurations.csv"),
            "t3_self": _csv("T3", "self_diagnostics_false.csv"), "t4_lost": _csv("T4", "lost_words.csv"),
            "t4_false": _csv("T4", "false_finds.csv"), "t5_stages": _csv("T5", "stages.csv"),
            "t5_cameras": _csv("T5", "cameras.csv"), "t5_locations": _csv("T5", "locations.csv"),
            "datasets_md": _read(os.path.join(REPORTS, "T1a", "datasets.md")),
            "two_input_md": _read(os.path.join(REPORTS, "T3", "two_input_tables.md")),
            "TABLE_UK": TABLE_UK, "SENSOR_UK": SENSOR_UK, "GROUP_UK": GROUP_UK, "STAGE_UK": STAGE_UK,
            "files": inventory(), "versions": versions(), "c": constants(), "CHECK_UK": CHECK_UK, "WAY_UK": WAY_UK,
            "references": [text for _, text in REFERENCES], "DATASET_REFS": DATASET_REFS, "cite": cite,
            "platform": platform(((_json("T5") or {}).get("record") or {}).get("machine") or {}),
            "records": {t: ((_json(t) or _json(t, "analysis.json") or {}).get("record") or _record_of(t))
                        for t in TASKS}}


def _record_of(task: str) -> Optional[Dict[str, Any]]:
    """The record line of a task without summary.json (T1a: the first line of its CSV)"""
    path = os.path.join(REPORTS, task, "scenario_counts.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        head = f.readline().lstrip("# ").split()
    fields = dict(part.split("=", 1) for part in head if "=" in part)
    return {"seed": fields.get("seed"), "git_commit": fields.get("git"), "config_hash": fields.get("config")}


def group_uk(name: str) -> str:
    """'graphene curve_noise_0.005' → 'графеновий сенсор, шум кривої 0,5 %'"""
    base, _, rest = name.partition(" ")
    text = GROUP_UK.get(base, base)
    if rest.startswith("curve_noise_"):
        text += f", шум кривої {pct(float(rest[len('curve_noise_'):]), 1)}"
    return text


def t4_uk(text: str) -> str:
    """'babble_10dB' → 'гомін людей, 10 дБ'; 'fleurs / calm' → 'FLEURS / спокійне'"""
    parts = []
    for word in str(text).split(" / "):
        kind, _, db = word.partition("_")
        parts.append(T4_UK.get(kind, kind) + (f", {db.replace('dB', ' дБ')}" if db else "") if db
                     else T4_UK.get(word, word))
    return " / ".join(parts)


def stage_uk(name: str) -> str:
    if name in STAGE_UK:
        return STAGE_UK[name]
    name = re.sub(r"\s*\S+\.pt,", "", name)                     # no model file names in the report
    for en, ua in (("top level: R (", "верхній рівень: R ("), ("camera: person detection", "камера: пошук людей"),
                   ("microphone: VAD per fragment", "мікрофон: VAD на фрагмент"),
                   ("microphone: Whisper", "мікрофон: Whisper")):
        if name.startswith(en):
            tail = (name[len(en):].replace(" per fragment", " на фрагмент").replace("ms frames", "мс кадри")
                    .replace(" s,", " с,"))
            return ua + (TABLE_UK.get(tail.rstrip(")"), tail.rstrip(")")) + ")" if en.startswith("top") else tail)
    return name


def full_context() -> Dict[str, Any]:
    ctx = context()
    ctx["d"] = derived(ctx)
    return ctx


def derived(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Numbers the text quotes, computed from the result files (never typed by hand)"""
    import yaml

    out: Dict[str, Any] = {}
    clean = _csv("T1", "results_clean.csv")
    out["clean_l_to_m"] = sum(r["expected"] == "L" and r["non_overestimating_max"] == "M" for r in clean)
    out["clean_l"] = sum(r["expected"] == "L" for r in clean)
    out["clean_l_sustained_ok"] = sum(r["expected"] == "L" and r["non_overestimating_sustained"] == "L" for r in clean)
    out["clean_changes_median"] = _median([float(r["non_overestimating_changes"]) for r in clean
                                           if r["expected"] == "L"])
    semi = _csv("T1", "results_semi.csv")
    graphene = [r for r in semi if r["group"] == "graphene"]
    out["graphene_clean"] = sum(r["expected"] == "L" for r in graphene)
    out["graphene_false"] = sum(r["expected"] == "L" and r["non_overestimating_max"] in ("H", "HH") for r in graphene)
    public = _csv("T1", "results_public.csv")
    out["public_l_to_m"] = sum(r["expected"] == "L" and r["non_overestimating_max"] == "M" for r in public)
    out["public_l"] = sum(r["expected"] == "L" for r in public)
    with open(os.path.join(CAMPAIGN, "public_data", "datasets.yaml"), encoding="utf-8") as f:
        registry = yaml.safe_load(f)["datasets"]
    counts = {r["dataset"]: r for r in ctx["t1a_counts"]}
    out["datasets"] = [{"id": k, **v, **{f"c_{a}": b for a, b in counts.get(k, {}).items()}}
                       for k, v in registry.items()]
    failures = [r for r in ctx["t3_failures"] if r["variant"] == "non_overestimating/unknown_corridor"]
    out["silent_types"] = [f"{SENSOR_UK.get(r['sensor'], r['sensor'])}: {r['fault_uk']}" for r in failures
                           if r["silent"] == r["runs"]]
    out["corridor_flagged"] = sum(int(r["missed_but_flagged"]) for r in failures)
    out["corridor_missed"] = sum(int(r["missed_threats"]) for r in failures)
    noise = [v for v in graphene_noise(ctx["groups"]) if v > 0]
    out["graphene_noise"] = (min(noise), max(noise)) if noise else (None, None)
    sizes = {name: (ctx["t1"] or {}).get("sets", {}).get(name, {}).get("n") for name in ("clean", "semi", "public")}
    montecarlo = (ctx["t1"] or {}).get("montecarlo", {})
    out["sizes"] = {**sizes, "edge": ctx["edge_n"], "montecarlo": montecarlo.get("samples"),
                    "speech": (ctx["t4"] or {}).get("fragments")}
    return out


def graphene_noise(groups: List[Dict[str, str]]) -> List[float]:
    return sorted({float(g["group"].split("curve_noise_")[1]) for g in groups if "curve_noise_" in g["group"]})


def _median(values: List[float]) -> Optional[float]:
    import statistics

    return statistics.median(values) if values else None


def _read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        return f.read()


def render() -> str:
    env = Environment(loader=FileSystemLoader(CAMPAIGN), undefined=StrictUndefined, trim_blocks=True,
                      lstrip_blocks=True, keep_trailing_newline=True)
    env.filters.update(num=num, pct=pct, uk=uk, group_uk=group_uk, t4_uk=t4_uk, stage_uk=stage_uk,
                       first_upper=lambda x: str(x)[:1].upper() + str(x)[1:],
                       sensor_uk=lambda x: SENSOR_UK.get(x, x))
    text = env.get_template(TEMPLATE).render(**full_context())
    problems = check_text(text)
    if problems:                                   # TOD-81: a report a reader without the code can follow
        raise ValueError("the report's text has internal names:\n" + "\n".join(problems[:20]))
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    return REPORT


def _blocks(path: str):
    from tools.logic_docs.build import markdown_blocks

    with open(path, encoding="utf-8") as f:
        text = f.read()
    blocks = []
    for block in markdown_blocks(text, os.path.dirname(path)):    # the renderer numbers h1 «N.» and h2 «N.M.»
        if block[0] == "h1":
            block = ("p", f"**{block[1]}**")                       # the report's title: not a numbered section
        elif block[0] == "h2":
            block = ("h3", block[1]) if block[1].startswith(("Додаток", "Список")) else ("h1", block[1])
        blocks.append(block)
    return blocks


def export_pdf(path: str = REPORT) -> str:
    """REPORT_uk.md → .pdf (headless Chrome, formulas as MathML); '' without Chrome"""
    from tools.logic_docs import render as r

    page = r.to_html(_blocks(path), TITLE)
    page = page.replace("page-break-before: always;", "page-break-before: auto;", 1)
    page = page.replace("figure img { max-width: 100%; }", "figure img { max-width: 82%; }", 1)
    html_path = os.path.splitext(path)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)
    pdf = os.path.splitext(path)[0] + ".pdf"
    ok = r.html_to_pdf(html_path, pdf)
    os.remove(html_path)
    return pdf if ok else ""


def export_docx(path: str = REPORT) -> str:
    """REPORT_uk.md → .docx (formulas as native Word equations)"""
    from tools.logic_docs import render as r

    return r.to_docx(_blocks(path), os.path.splitext(path)[0] + ".docx", TITLE)


def run(pdf: bool = True) -> Dict[str, str]:
    md = render()
    return {"md": md, "pdf": export_pdf(md) if pdf else "", "docx": export_docx(md) if pdf else ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)
    out = run(not args.no_pdf)
    print(out["md"], out["pdf"] or "(PDF not exported: headless Chrome not found)", out["docx"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
