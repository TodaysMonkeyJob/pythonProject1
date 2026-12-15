"""
T6 (TOD-78) the test report: ``reports/tests/REPORT_uk.md`` (+ ``.pdf``) generated from the result files of T1a–T5
(no number typed by hand; every table names its source file)::

    python -m tests.campaign.t6 [--no-pdf]

Template: ``tests/campaign/report_uk.md.j2`` (Jinja2). Same writing rules as the system documentation: what was done
and what came out, short sentences, plain language.
"""
import argparse
import json
import os
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from tests.campaign.common import CAMPAIGN, REPORTS, read_csv

TEMPLATE = "report_uk.md.j2"
REPORT = os.path.join(REPORTS, "REPORT_uk.md")
LEVEL_UK = {"L": "L", "M": "M", "H": "H", "HH": "HH"}
TABLE_UK = {"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}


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
            "TABLE_UK": TABLE_UK}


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
    out["silent_types"] = [f"{r['sensor']}: {r['fault_uk']}" for r in failures if r["silent"] == r["runs"]]
    out["corridor_flagged"] = sum(int(r["missed_but_flagged"]) for r in failures)
    out["corridor_missed"] = sum(int(r["missed_threats"]) for r in failures)
    return out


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
    env.filters.update(num=num, pct=pct, uk=uk)
    text = env.get_template(TEMPLATE).render(**full_context())
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    return REPORT


def export_pdf(path: str = REPORT) -> str:
    """REPORT_uk.md → .pdf (headless Chrome, ``tools/logic_docs/render.py``); '' without Chrome"""
    from tools.logic_docs import render as r
    from tools.logic_docs.build import markdown_blocks

    with open(path, encoding="utf-8") as f:
        text = f.read()
    blocks = markdown_blocks(text, os.path.dirname(path))
    page = r.to_html(blocks, "Тестування автономної системи — звіт")
    page = page.replace("page-break-before: always;", "page-break-before: auto;", 1)
    page = page.replace("figure img { max-width: 100%; }", "figure img { max-width: 82%; }", 1)
    html_path = os.path.splitext(path)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)
    pdf = os.path.splitext(path)[0] + ".pdf"
    ok = r.html_to_pdf(html_path, pdf)
    os.remove(html_path)
    return pdf if ok else ""


def run(pdf: bool = True) -> Dict[str, str]:
    md = render()
    return {"md": md, "pdf": export_pdf(md) if pdf else ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)
    out = run(not args.no_pdf)
    print(out["md"], out["pdf"] or "(PDF not exported: headless Chrome not found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
