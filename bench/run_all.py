"""
T5 (TOD-77) performance of the autonomous system on this machine → ``reports/tests/T5/``::

    python -m bench.run_all [--quick] [--repeat 1000] [--cameras 1,2,4,8]

Every stage is timed with ``time.perf_counter_ns`` around the real code, warm-up excluded, ≥ ``--repeat`` runs where
a run is short; results are p50 / p95 / p99 in ms (``stages.csv``) and the hardware is written with every file.

* camera (640 × 480): frame capture (JPEG decode, as a network camera / phone node delivers it), motion (adaptive
  MOG2), person detection (YOLO11n + ByteTrack), face detection (YuNet), face embedding (SFace), R2;
* microphone: WAV read, VAD (webrtcvad, 30 ms frames), Whisper tiny / base / small (ms per fragment, real-time
  factor), lexicon lookup, R3;
* gas: sensor frame parsing (PMS5003), graphene model (classifier + regressor per curve), conversion to C / C_cr,
  mixture index, lower level + R1;
* top level: R from R1, R2, R3 — both tables;
* end to end: an event in → the hfs_risk decision written to the log, in one process and across processes through
  the bus queue (JSON) as in the orchestrator.

Memory: resident set (RSS) of the HFS decision process, and of 1, 2, 4, 8 camera processes (YOLO + motion on
synthetic frames, ``vision.threads`` CPU threads each, as the device manager starts them) with the CPU load per core;
scaling: decision time of one HFS tick against the number of locations, and frames per second per camera against the
number of cameras. No emulators: a Raspberry Pi has to run
the same command itself (``cpu_temperature`` is read there).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import psutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests.campaign.common import machine, out_dir, run_record, write_csv, write_json  # noqa: E402

TIMES: Dict[str, List[float]] = {}


@contextmanager
def timed(stage: str):
    began = time.perf_counter_ns()
    yield
    TIMES.setdefault(stage, []).append((time.perf_counter_ns() - began) / 1e6)


def repeat(stage: str, fn: Callable[[], Any], n: int, warmup: int = 5) -> None:
    for _ in range(warmup):
        fn()
    for _ in range(n):
        with timed(stage):
            fn()


def pct(values: List[float]) -> Dict[str, float]:
    v = np.asarray(values, float)
    return {"n": int(len(v)), "mean_ms": round(float(v.mean()), 4), "p50_ms": round(float(np.percentile(v, 50)), 4),
            "p95_ms": round(float(np.percentile(v, 95)), 4), "p99_ms": round(float(np.percentile(v, 99)), 4),
            "max_ms": round(float(v.max()), 4)}


def cpu_temperature() -> Optional[float]:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


# --- camera ---------------------------------------------------------------------------------------------------------

def camera(n: int) -> None:
    import cv2

    from modules.vision.bench import synthetic_frames
    from modules.vision.identity import FaceEngine
    from modules.vision.motion import MotionDetector
    from modules.vision.yolo import ObjectDetector

    frames = synthetic_frames(640, 480)
    jpeg = [cv2.imencode(".jpg", next(frames))[1] for _ in range(30)]
    i = [0]

    def decode():
        i[0] += 1
        return cv2.imdecode(jpeg[i[0] % len(jpeg)], cv2.IMREAD_COLOR)

    repeat("camera: frame capture (JPEG decode)", decode, n)
    motion = MotionDetector()
    repeat("camera: motion (adaptive MOG2)", lambda: motion.detect(next(frames)), n)
    yolo_path = os.path.join(REPO, "models", "yolo11n_ncnn_model")
    yolo_path = yolo_path if os.path.isdir(yolo_path) else os.path.join(REPO, "yolo11n.pt")
    if os.path.exists(yolo_path):
        detector = ObjectDetector(yolo_path, imgsz=320, classes=[0])
        detector.load()
        repeat(f"camera: person detection (YOLO11n {os.path.basename(yolo_path)}, 320 px)",
               lambda: detector.track(next(frames)), max(50, n // 10))
    faces = FaceEngine(os.path.join(REPO, "models", "face_detection_yunet_2023mar.onnx"),
                       os.path.join(REPO, "models", "face_recognition_sface_2021dec.onnx"))
    frame = next(frames)
    repeat("camera: face detection (YuNet)", lambda: faces.detect(frame), n)
    row = np.array([200, 120, 112, 112, 230, 160, 280, 160, 255, 190, 235, 215, 275, 215, 0.95], np.float32)
    repeat("camera: face embedding (SFace)", lambda: faces.embed(frame, row), n)


# --- the decision system ------------------------------------------------------------------------------------------

def hfs_parts(n: int) -> None:
    from core.events import make_event
    from tests.campaign.runner import Harness

    h = Harness()
    s = h.system
    h.devices = [{"device_id": d, "kind": k, "location_id": "lab", "status": "online"}
                 for d, k in (("g1", "gas"), ("g2", "gas"), ("g3", "gas"), ("cam", "camera"), ("mic", "mic"))]
    h.rules_of["lab"] = {"activ": True}
    rng = np.random.default_rng(1)
    t = [1000.0]

    def gas_event():
        t[0] += 0.5
        h.now = t[0]
        return make_event("gas", "gas_reading", {"gas": "ammonia", "concentration": float(rng.uniform(0, 200)),
                                                 "unit": "ppm"}, location_id="lab", device_id="g2")

    for _ in range(80):
        s.observe(gas_event())
        s.observe(make_event("gas", "gas_reading", {"gas": "pm2_5", "concentration": 12.0, "unit": "ug_m3"},
                             location_id="lab", device_id="g3"))
    s.observe(make_event("camera", "object_detected", {"class": "person", "track_id": 1, "state": "appeared"},
                         location_id="lab", device_id="cam"))
    s.observe(make_event("camera", "motion_level", {"intensity": 0.2}, location_id="lab", device_id="cam"))
    s.observe(make_event("audio", "audio_level", {"intensity_db": 12.0}, location_id="lab", device_id="mic"))
    s.observe(make_event("audio", "speech", {"text": "Допоможіть, тут пожежа!", "loudness_db": 28.0},
                         location_id="lab", device_id="mic"))
    table = s.air.inputs.table
    nh3 = table.get("ammonia")
    repeat("gas: conversion to C / C_cr", lambda: nh3.ratio(150.0, "ppm"), n * 10)
    repeat("gas: mixture index + dynamics (event intake)", lambda: s.observe(gas_event()), n)
    repeat("gas: lower level + R1", lambda: s.air.evaluate("lab", h.now), n)
    repeat("camera: R2", lambda: s.video.evaluate("lab", h.now, True), n)
    repeat("microphone: R3", lambda: s.acoustic.evaluate("lab", h.now, True), n)
    air = s.air.evaluate("lab", h.now)
    nodes = {"r1": air["r1"], "r2": s.video.evaluate("lab", h.now, True)["r2"],
             "r3": s.acoustic.evaluate("lab", h.now, True)["r3"]}
    for name, top in h.tops.items():
        repeat(f"top level: R ({name})", lambda top=top: top.combine(nodes, air["safety"]), n)
    repeat("decision: whole location (subsystems + top)", lambda: s.evaluate("lab", h.now), n)


def gas_drivers(n: int) -> None:
    import struct

    from drivers.gas.particle import find_pms_frame
    from tests.campaign.emulators import _predictor, graphene_dataset

    words = [0x424D, 28, 3, 12, 9, 3, 12, 9] + [0] * 7
    body = struct.pack(">15H", *words)
    frame = body + struct.pack(">H", sum(body) & 0xFFFF)
    repeat("gas: sensor frame parsing (PMS5003)", lambda: find_pms_frame(b"\x00\x01" + frame), n * 10)
    data, _ = graphene_dataset()
    predictor = _predictor()
    curve = list(data.X[40])
    repeat("gas: graphene model (classifier + regressor)", lambda: predictor.predict(curve), max(100, n // 5))


def microphone(n: int, models: List[str]) -> Dict[str, Any]:
    import csv

    import soundfile as sf
    import webrtcvad

    from tests.campaign import oracle
    from tests.campaign.speech.build import AUDIO, MANIFEST

    words = oracle._words()
    texts = ["Добрий день, як справи на складі сьогодні", "Допоможіть, тут пожежа!", "Він з ножем, викличте поліцію!",
             "Ми сьогодні довго говорили про роботу, плани, відпустки, погоду, ціни і каву"]
    k = [0]

    def lookup():
        k[0] += 1
        return words.threat(texts[k[0] % len(texts)], "weighted", 20.0)

    repeat("microphone: lexicon lookup + threat t", lookup, n)
    out: Dict[str, Any] = {}
    if not os.path.exists(MANIFEST):
        return out
    with open(MANIFEST, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if os.path.exists(os.path.join(AUDIO, r["file"]))][:: 18]
    paths = [os.path.join(AUDIO, r["file"]) for r in rows]
    repeat("microphone: WAV read", lambda: sf.read(paths[0], dtype="int16"), max(50, n // 10))
    vad = webrtcvad.Vad(2)
    pcm = sf.read(paths[0], dtype="int16")[0]
    frames = [pcm[i:i + 480].tobytes() for i in range(0, len(pcm) - 480, 480)]
    seconds = len(pcm) / 16000

    def vad_all():
        return [vad.is_speech(f, 16000) for f in frames]

    repeat(f"microphone: VAD per fragment ({seconds:.1f} s, 30 ms frames)", vad_all, max(50, n // 10))
    from tests.campaign.t4 import Recogniser

    for model in models:
        rec = Recogniser(model)
        rtf = []
        for p in paths:
            audio = sf.read(p, dtype="float32")[0]
            with timed(f"microphone: Whisper {model} per fragment"):
                r = rec(audio)
            rtf.append(r["rtf"])
        out[model] = {"fragments": len(paths), "rtf_median": round(float(np.median(rtf)), 3),
                      "rtf_p95": round(float(np.percentile(rtf, 95)), 3),
                      "fragment_s_median": round(float(np.median([sf.info(p).duration for p in paths])), 2)}
    return out


# --- end to end ---------------------------------------------------------------------------------------------------

def _decision_worker(inbox, outbox, log_path: str) -> None:
    from core.events import Event, make_event
    from tests.campaign.runner import Harness

    h = Harness()
    h.devices = [{"device_id": "g", "kind": "gas", "location_id": "lab", "status": "online"}]
    h.rules_of["lab"] = {"activ": True}
    with open(log_path, "a", encoding="utf-8") as log:
        outbox.put("ready")
        while True:
            item = inbox.get()
            if item is None:
                break
            sent, text = item
            event = Event.from_json(text)
            h.now = time.time()
            h.system.observe(event)
            payload = h.system.evaluate("lab", h.now)
            decision = make_event("system", "hfs_risk", payload, location_id="lab", device_id="hub").to_json()
            log.write(decision + "\n")
            log.flush()
            outbox.put((sent, time.perf_counter_ns()))


def end_to_end(n: int, tmp: str) -> Dict[str, Any]:
    from core.events import Event, make_event
    from tests.campaign.runner import Harness

    h = Harness()
    h.devices = [{"device_id": "g", "kind": "gas", "location_id": "lab", "status": "online"}]
    h.rules_of["lab"] = {"activ": True}
    log_path = os.path.join(tmp, "e2e_inprocess.jsonl")
    rng = np.random.default_rng(2)
    with open(log_path, "w", encoding="utf-8") as log:
        for i in range(n + 20):
            text = make_event("gas", "gas_reading", {"gas": "ammonia", "concentration": float(rng.uniform(0, 300)),
                                                     "unit": "ppm"}, location_id="lab", device_id="g").to_json()
            began = time.perf_counter_ns()
            h.now = time.time()
            h.system.observe(Event.from_json(text))
            payload = h.system.evaluate("lab", h.now)
            log.write(make_event("system", "hfs_risk", payload, location_id="lab", device_id="hub").to_json() + "\n")
            log.flush()
            if i >= 20:
                TIMES.setdefault("end to end: event → decision in the log (one process)", []).append(
                    (time.perf_counter_ns() - began) / 1e6)
    ctx = mp.get_context("spawn")
    inbox, outbox = ctx.Queue(), ctx.Queue()
    worker = ctx.Process(target=_decision_worker, args=(inbox, outbox, os.path.join(tmp, "e2e_bus.jsonl")))
    worker.start()
    assert outbox.get(timeout=120) == "ready"
    rss = psutil.Process(worker.pid).memory_info().rss
    for i in range(n + 20):
        text = make_event("gas", "gas_reading", {"gas": "ammonia", "concentration": float(rng.uniform(0, 300)),
                                                 "unit": "ppm"}, location_id="lab", device_id="g").to_json()
        inbox.put((time.perf_counter_ns(), text))
        sent, done = outbox.get(timeout=30)
        if i >= 20:
            TIMES.setdefault("end to end: event → bus → decision process → log (two processes)", []).append(
                (done - sent) / 1e6)
    rss_after = psutil.Process(worker.pid).memory_info().rss
    inbox.put(None)
    worker.join(timeout=30)
    return {"hfs_process_rss_mb": round(rss / 2 ** 20, 1), "hfs_process_rss_after_mb": round(rss_after / 2 ** 20, 1)}


# --- memory and scaling ----------------------------------------------------------------------------------------------

def _camera_process(seconds: float, ready, result, threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(threads)                     # as the device manager starts a camera pipeline
    import cv2
    import torch

    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    from modules.vision.bench import synthetic_frames
    from modules.vision.motion import MotionDetector
    from modules.vision.yolo import ObjectDetector

    frames = synthetic_frames(640, 480)
    motion = MotionDetector()
    yolo_path = os.path.join(REPO, "models", "yolo11n_ncnn_model")
    yolo_path = yolo_path if os.path.isdir(yolo_path) else os.path.join(REPO, "yolo11n.pt")
    detector = ObjectDetector(yolo_path, imgsz=320, classes=[0])
    detector.load()
    for _ in range(5):
        detector.track(next(frames))
    ready.set()
    count, began = 0, time.perf_counter()
    while time.perf_counter() - began < seconds:
        frame = next(frames)
        motion.detect(frame)
        detector.track(frame)
        count += 1
    result.put(count / (time.perf_counter() - began))


def vision_threads() -> int:
    import yaml

    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return int((cfg.get("vision") or {}).get("threads") or (cfg.get("orchestrator") or {}).get("child_threads", 2))


def cameras(counts: List[int], seconds: float) -> List[Dict[str, Any]]:
    ctx = mp.get_context("spawn")
    threads = vision_threads()
    rows = []
    for n in counts:
        result = ctx.Queue()
        readies = [ctx.Event() for _ in range(n)]
        procs = [ctx.Process(target=_camera_process, args=(seconds, readies[i], result, threads))
                 for i in range(n)]
        for p in procs:
            p.start()
        for e in readies:
            e.wait(timeout=300)
        psutil.cpu_percent(percpu=True)
        time.sleep(min(seconds / 2, 5))
        per_core = psutil.cpu_percent(percpu=True)
        rss = [psutil.Process(p.pid).memory_info().rss / 2 ** 20 for p in procs if p.is_alive()]
        fps = [result.get(timeout=seconds + 120) for _ in procs]
        for p in procs:
            p.join(timeout=30)
        rows.append({"cameras": n, "rss_per_process_mb": round(float(np.mean(rss)), 1),
                     "rss_total_mb": round(float(np.sum(rss)), 1), "fps_per_camera_mean": round(float(np.mean(fps)), 2),
                     "fps_per_camera_min": round(float(np.min(fps)), 2), "cpu_mean_percent": round(float(np.mean(
                         per_core)), 1), "cpu_max_core_percent": round(float(np.max(per_core)), 1),
                     "cpu_per_core": per_core, "threads_per_camera": threads, "temperature_c": cpu_temperature()})
        print(f"  T5 {n} camera(s): {rows[-1]['fps_per_camera_mean']} fps each, {rows[-1]['rss_total_mb']} MB",
              flush=True)
    return rows


def locations_scaling(counts: List[int]) -> List[Dict[str, Any]]:
    from core.events import make_event
    from tests.campaign.runner import Harness

    rows = []
    for n in counts:
        h = Harness()
        h.now = 1000.0
        devices = []
        for k in range(n):
            loc = f"loc{k}"
            h.rules_of[loc] = {"activ": bool(k % 2)}
            for d, kind in (("g1", "gas"), ("g2", "gas"), ("g3", "gas"), ("cam", "camera"), ("mic", "mic")):
                devices.append({"device_id": f"{loc}-{d}", "kind": kind, "location_id": loc, "status": "online"})
            for gas, unit, dev in (("carbon_dioxide", "ppm", "g1"), ("ammonia", "ppm", "g2"), ("pm2_5", "ug_m3", "g3")):
                h.system.observe(make_event("gas", "gas_reading", {"gas": gas, "concentration": 10.0, "unit": unit},
                                            location_id=loc, device_id=f"{loc}-{dev}"))
            h.system.observe(make_event("camera", "motion_level", {"intensity": 0.05}, location_id=loc,
                                        device_id=f"{loc}-cam"))
            h.system.observe(make_event("audio", "audio_level", {"intensity_db": 5.0}, location_id=loc,
                                        device_id=f"{loc}-mic"))
        h.devices = devices
        ticks = []
        for _ in range(20):
            began = time.perf_counter_ns()
            for k in range(n):
                h.system.evaluate(f"loc{k}", h.now)
            ticks.append((time.perf_counter_ns() - began) / 1e6)
        rows.append({"locations": n, "devices": 5 * n, "tick_ms_p50": round(float(np.median(ticks)), 2),
                     "tick_ms_p95": round(float(np.percentile(ticks, 95)), 2),
                     "per_location_ms": round(float(np.median(ticks)) / n, 3)})
    return rows


def plots(out: str, stages: List[Dict[str, Any]], cams: List[Dict[str, Any]], locs: List[Dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tests.campaign.t6 import stage_uk       # TOD-81: Ukrainian stage names in the figures

    fig, ax = plt.subplots(figsize=(9, 0.32 * len(stages) + 1.5))
    names = [stage_uk(s["stage"]) for s in stages]
    y = np.arange(len(stages))
    ax.barh(y, [s["p50_ms"] for s in stages], color="#3182bd", label="p50")
    ax.scatter([s["p95_ms"] for s in stages], y, color="#e6550d", marker="|", s=120, label="p95")
    ax.set_xscale("log")
    ax.set_yticks(y, names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("мс (логарифмічна шкала)")
    ax.legend(fontsize=8)
    ax.set_title("Час етапів", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stages.png"), dpi=140)
    plt.close(fig)
    if cams:
        fig, ax1 = plt.subplots(figsize=(6, 3.6))
        n = [c["cameras"] for c in cams]
        ax1.plot(n, [c["rss_total_mb"] for c in cams], "o-", color="#3182bd", label="RAM усіх процесів камер, МБ")
        ax1.set_xlabel("кількість камер")
        ax1.set_ylabel("МБ")
        ax2 = ax1.twinx()
        ax2.plot(n, [c["fps_per_camera_mean"] for c in cams], "s--", color="#e6550d", label="кадр/с на камеру")
        ax2.axhline(5, color="#e6550d", linewidth=0.7, linestyle=":")
        ax2.set_ylabel("кадр/с")
        fig.legend(fontsize=8, loc="upper center")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ram_vs_cameras.png"), dpi=140)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([r["locations"] for r in locs], [r["tick_ms_p50"] for r in locs], "o-")
    ax.set_xlabel("кількість локацій")
    ax.set_ylabel("мс на одне рішення для всіх локацій")
    ax.set_xscale("log")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "locations_scaling.png"), dpi=140)
    plt.close(fig)
    lat = {k: v for k, v in TIMES.items() if k.startswith("end to end")}
    if lat:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for k, v in lat.items():
            ax.hist(v, bins=60, histtype="step", linewidth=1.5, label=stage_uk(k).replace("наскрізно: ", ""))
        ax.set_xlabel("мс")
        ax.set_ylabel("кількість рішень")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "latency_e2e.png"), dpi=140)
        plt.close(fig)


def main(argv=None) -> int:
    import logging
    import tempfile

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeat", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="200 repeats, cameras 1,2, Whisper tiny only")
    ap.add_argument("--cameras", default="1,2,4,8")
    ap.add_argument("--camera-seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    n = 200 if args.quick else args.repeat
    counts = [1, 2] if args.quick else [int(x) for x in args.cameras.split(",")]
    models = ["tiny"] if args.quick else ["tiny", "base", "small"]
    out = out_dir("T5")
    record = run_record("T5", args.seed, machine=machine(), repeat=n)
    TIMES.clear()
    print("T5 decision system …", flush=True)
    hfs_parts(n)
    gas_drivers(n)
    print("T5 camera stages …", flush=True)
    camera(n)
    print("T5 microphone stages …", flush=True)
    whisper = microphone(n, models)
    print("T5 end to end …", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        e2e = end_to_end(n, tmp)
    print("T5 cameras in parallel …", flush=True)
    cams = cameras(counts, args.camera_seconds if not args.quick else 8.0)
    locs = locations_scaling([1, 10, 50, 100, 200] if not args.quick else [1, 10, 50])
    stages = [{"stage": k, **pct(v)} for k, v in TIMES.items()]
    write_csv(os.path.join(out, "stages.csv"), stages, record)
    write_csv(os.path.join(out, "cameras.csv"), cams, record)
    write_csv(os.path.join(out, "locations.csv"), locs, record)
    update = 2000.0
    limit = next((r["locations"] for r in locs if r["tick_ms_p95"] > update), None)
    min_fps = 5.0
    max_cams = max((c["cameras"] for c in cams if c["fps_per_camera_min"] >= min_fps), default=0)
    summary = {"record": record, "stages": stages, "whisper": whisper, "end_to_end": e2e, "cameras": cams,
               "locations": locs, "max_cameras_at_5_fps": max_cams, "locations_beyond_update_sec": limit,
               "process_rss_mb": round(psutil.Process().memory_info().rss / 2 ** 20, 1)}
    write_json(os.path.join(out, "summary.json"), summary)
    plots(out, stages, cams, locs)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(summary))
    print(f"T5 → {out}")
    return 0


def summary_md(s: Dict[str, Any]) -> str:
    m = s["record"]["machine"]
    lines = ["# T5 — продуктивність", "", f"Машина: {m['cpu']}, {m['cores']} ядер, {m['ram_gb']} ГБ RAM, {m['os']}, "
             f"Python {m['python']}. Повторів на етап: {s['record']['repeat']} (без розігріву). Raspberry Pi не "
             "вимірювався.", "", "| Етап | n | p50, мс | p95, мс | p99, мс |", "| -- | -- | -- | -- | -- |"]
    for r in s["stages"]:
        lines.append(f"| {r['stage']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} |")
    lines += ["", "| Камер | RAM на процес, МБ | RAM разом, МБ | кадр/с на камеру | CPU середнє, % |",
              "| -- | -- | -- | -- | -- |"]
    for c in s["cameras"]:
        lines.append(f"| {c['cameras']} | {c['rss_per_process_mb']} | {c['rss_total_mb']} | "
                     f"{c['fps_per_camera_mean']} | {c['cpu_mean_percent']} |")
    lines += ["", f"Процес рішень (HFS) займає {s['end_to_end']['hfs_process_rss_mb']} МБ RAM. Найбільше камер, за "
              f"якого кожна ще дає ≥ 5 кадр/с: {s['max_cameras_at_5_fps']}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
