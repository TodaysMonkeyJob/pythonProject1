"""Shared pieces of the campaign: paths, the run record (seed, git commit, config hash) and result writers."""
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
from typing import Any, Dict, Iterable, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAMPAIGN = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = os.path.join(CAMPAIGN, "scenarios")
RAW = os.path.join(REPO, "data", "campaign", "raw")
REPORTS = os.path.join(REPO, "reports", "tests")
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
GASES = os.path.join(REPO, "config", "gases.yaml")
CONFIG_FILES = ("config/fuzzy/v2/common.yaml", "config/fuzzy/v2/air_lower.yaml", "config/fuzzy/v2/r1.yaml",
                "config/fuzzy/v2/video.yaml", "config/fuzzy/v2/acoustic.yaml", "config/fuzzy/v2/top.yaml",
                "config/fuzzy/v2/hierarchy.yaml", "config/gases.yaml", "config/uncertainty.yaml",
                "data/lexicon/danger_words.csv", "data/lexicon/danger_forms.csv")
DEFAULT_SEED = 42


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, capture_output=True, text=True,
                             timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "core", "modules",
                                "config", "tests/campaign"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def config_hash() -> str:
    """:return: a short sha256 over the rule tables, terms, gases, uncertainty and lexicon seed (the config snapshot)"""
    h = hashlib.sha256()
    for rel in CONFIG_FILES:
        path = os.path.join(REPO, rel)
        if os.path.exists(path):
            h.update(rel.encode())
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


def machine() -> Dict[str, Any]:
    import psutil

    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5).stdout.strip() or cpu
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.path.exists("/proc/device-tree/model"):                     # Raspberry Pi: "Raspberry Pi 5 Model B"
        with open("/proc/device-tree/model", encoding="utf-8", errors="ignore") as f:
            cpu = f.read().strip("\x00\n ") or cpu
    return {"cpu": cpu, "machine": platform.machine(),
            "cores": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()}


def run_record(task: str, seed: int, **extra) -> Dict[str, Any]:
    return {"task": task, "seed": seed, "git_commit": git_commit(), "config_hash": config_hash(),
            "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), **extra}


def out_dir(task: str) -> str:
    path = os.path.join(REPORTS, task)
    os.makedirs(path, exist_ok=True)
    return path


def stamp(record: Dict[str, Any]) -> str:
    return f"seed={record['seed']} git={record['git_commit']} config={record['config_hash']}"


def write_csv(path: str, rows: Iterable[Dict[str, Any]], record: Optional[Dict[str, Any]] = None,
              columns: Optional[List[str]] = None) -> str:
    """CSV with a first comment line ``# seed=… git=… config=…`` (pandas: ``read_csv(comment="#")``)"""
    rows = list(rows)
    columns = columns or (list(dict.fromkeys(k for r in rows for k in r)) if rows else [])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if record is not None:
            f.write(f"# {stamp(record)}\n")
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k)) for k in columns})
    return path


def _cell(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return v


def write_json(path: str, data: Any) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=str)
    return path


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(lines))
