"""
One page with every rule of the autonomous system, generated only from the configs (``config/fuzzy/v2/*.yaml`` and
``config/gases.yaml``) — never written by hand, so it always shows what the system runs.

    python -m tools.make_rules_page [--out docs/rules.html]

Sections in the order of the hierarchy: air lower level (R_AS, R_IR, R_PM2.5: 3 × 12), air upper level (R1: 16), video
(R2: 8 common + 8 + 8), sound (R3: 9), top level (R: the active table and the alternative one, 64 + 64), safety rules
(critical gas, explosion flag). For each system: the rule table as a coloured matrix (the top level as four slices by
R3), the same rules as a numbered Ukrainian list, the inputs with their terms and membership functions (inline SVG),
the inference method; the active variant is marked.

The page is one self-contained HTML file (no external CSS / JS / fonts). The dashboard serves the same page at
``/rules`` from the live configs; ``/rules?location=<id>`` highlights the rules that fired in the last decision of
that location.
"""
import argparse
import html
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import yaml

from core.fuzzy.membership import evaluate
from core.fuzzy.table import V2_DIR, Table, TableFIS, load_all

OUT = os.path.join("docs", "rules.html")
LEVELS = ("L", "M", "H", "HH")
COLOURS = {"L": "#7fcdbb", "M": "#ffeda0", "H": "#e6550d", "HH": "#8b0000"}       # as in docs/figures
TEXT_ON = {"L": "#000", "M": "#000", "H": "#fff", "HH": "#fff"}
LEVEL_UK = {"L": "низький", "M": "помірний", "H": "високий", "HH": "критичний"}
TERM_UK = {"safe": "безпечна", "moderate": "помірна", "dangerous": "небезпечна", "critical": "критична",
           "decreasing": "зменшується", "stable": "не змінюється", "increasing": "зростає",
           "none": "немає", "somewhat": "частково", "many": "багато", "all": "всі"}
INPUT_UK = {"concentration": "концентрація", "dynamics": "зміна", "r_as_or_ir": "(R_AS або R_IR)",
            "r_pm25": "R_PM2.5", "share": "частка невідомих", "intensity": "рух", "threat": "загроза слів",
            "loudness": "гучність", "r1": "R1", "r2": "R2", "r3": "R3"}
OUTPUT_UK = {"r_as": "R_AS", "r_ir": "R_IR", "r_pm25": "R_PM2.5", "r1": "R1", "r2": "R2", "r3": "R3", "r": "R"}
SWITCH_UK = {"activ": {"true": "ACTIV — так (людей очікують)", "false": "ACTIV — ні (нікого не має бути)"},
             "top_table": {"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}}
TERM_PALETTE = {3: ["#7fcdbb", "#fdb863", "#8b0000"], 4: list(COLOURS.values())}
METHOD = ("Мамдані: «і» — мінімум належностей умов (сила правила); висновок обрізається на силі правила; висновки "
          "об'єднуються максимумом; результат — центр мас.")
METHOD_OR = " «АБО» на вході — більше з двох значень."


def term_uk(term: str) -> str:
    return TERM_UK.get(term, term)


def esc(text: Any) -> str:
    return html.escape(str(text))


# --- the model: what the page shows ----------------------------------------------------------------------------------

def rule_items(fis: TableFIS, switch: Any = None) -> List[Dict[str, Any]]:
    """:return: every rule of the system (``TableFIS.rules``) with its terms, its Ukrainian text and the English text
    the inference reports when it fires (the key for highlighting)"""
    out = []
    for n, rule in enumerate(fis.rules(switch), start=1):
        key = rule.get("switch") or (fis.default if fis.alternatives else next(iter(fis.tables)))
        table = fis.table_for(key) if fis.switch_var else fis.table_for()     # a common cell: same in every table
        conditions = fis._conditions(table)
        terms = dict(zip(conditions, rule["id"].split(":")[-1].split("/"), strict=True))
        parts = [f"{INPUT_UK.get(a, a)} — {term_uk(terms[a])}" for a in fis.inputs if a in terms]   # input order
        if fis.switch_var and not fis.alternatives and not rule.get("common"):
            parts.insert(0, SWITCH_UK.get(fis.switch_var, {}).get(str(rule["switch"]), f"{fis.switch_var} = "
                                                                                       f"{rule['switch']}"))
        output = OUTPUT_UK.get(fis.output_name, fis.output_name)
        out.append({"n": n, "term": rule["term"], "common": rule.get("common"), "switch": rule.get("switch"),
                    "uk": f"Правило {n}: якщо {' і '.join(parts)}, то {output} — {rule['term']}",
                    "match": fis._text(table, terms)})
    return out


def membership_svg(name: str, fis: TableFIS) -> str:
    """A small plot of the terms of one input (inline SVG, no scripts)"""
    terms = fis.inputs[name].terms
    lo, hi = terms.universe
    w, h, pad = 300, 86, 18
    xs = np.linspace(lo, hi, 121)
    palette = TERM_PALETTE.get(len(terms.terms), TERM_PALETTE[4])
    lines, legend = [], []
    for i, (term, parts) in enumerate(terms.terms.items()):
        ys = np.asarray(evaluate(parts, xs), dtype=float)
        points = " ".join(f"{pad + (x - lo) / (hi - lo) * (w - 2 * pad):.1f},{h - pad - y * (h - 2 * pad):.1f}"
                          for x, y in zip(xs, ys, strict=True))
        colour = palette[i % len(palette)]
        stroke = "#333" if colour == COLOURS["M"] else colour
        lines.append(f'<polyline points="{points}" fill="none" stroke="{stroke}" stroke-width="2"/>')
        legend.append(f'<span><i style="background:{colour}"></i>{esc(term_uk(term))}: '
                      f'{esc(describe(parts))}</span>')
    axis = (f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#999"/>'
            f'<text x="{pad}" y="{h - 3}" font-size="9">{lo:g}</text>'
            f'<text x="{w - pad}" y="{h - 3}" font-size="9" text-anchor="end">{hi:g}</text>')
    label = fis.inputs[name].label or INPUT_UK.get(name, name)
    return (f'<div class="mf"><b>{esc(INPUT_UK.get(name, name))}</b> <small>{esc(label)}</small>'
            f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{axis}{"".join(lines)}</svg>'
            f'<div class="legend">{"".join(legend)}</div></div>')


def describe(parts) -> str:
    return " ∪ ".join(f"{shape}({', '.join(f'{p:g}' for p in params)})" for shape, params in parts)


def matrix_html(fis: TableFIS, table: Table, title: str = "", common: Optional[Dict] = None) -> str:
    rows = list(fis.inputs[table.rows].terms.terms)
    cols = list(fis.inputs[table.cols].terms.terms)
    head = "".join(f"<th>{esc(term_uk(c))}</th>" for c in cols)
    body = []
    for r, rt in reversed(list(enumerate(rows))):         # the most dangerous row on top, as in the figures
        cells = []
        for c in range(len(cols)):
            term = table.cells[r][c]
            mark = " common" if common is not None and common.get((r, c)) else ""
            cells.append(f'<td class="cell{mark}" data-level="{term}" style="background:{COLOURS[term]};'
                         f'color:{TEXT_ON[term]}">{term}</td>')
        body.append(f"<tr><th>{esc(term_uk(rt))}</th>{''.join(cells)}</tr>")
    corner = f"{INPUT_UK.get(table.rows, table.rows)} ↓ / {INPUT_UK.get(table.cols, table.cols)} →"
    return (f'<div class="matrix">{f"<div class=mt>{esc(title)}</div>" if title else ""}<table>'
            f"<tr><th class=corner>{esc(corner)}</th>{head}</tr>{''.join(body)}</table></div>")


def system_block(fis: TableFIS, title: str, switch: Any = None, badge: str = "", note: str = "",
                 fired: Iterable[str] = ()) -> Dict[str, Any]:
    """:return: {html, rules, count} of one system (``switch``: one table of an alternative switch)"""
    fired = set(fired)
    matrices = []
    if fis.switch_var and not fis.alternatives:          # video: both tables, the common cells marked
        first = next(iter(fis.tables.values()))
        common = {(r, c): len({t.cells[r][c] for t in fis.tables.values()}) == 1
                  for r in range(len(first.cells)) for c in range(len(first.cells[0]))}
        for key, table in fis.tables.items():
            matrices.append(matrix_html(fis, table, SWITCH_UK.get(fis.switch_var, {}).get(key, key), common))
    else:
        table = fis.table_for(switch) if fis.switch_var else fis.table_for()
        if table.layers:
            for term in table.slices:
                matrices.append(matrix_html(fis, table.layer(term),
                                            f"{INPUT_UK.get(table.layers, table.layers)} — {term}"))
        else:
            matrices.append(matrix_html(fis, table))
    rules = rule_items(fis, switch)
    items = "".join(f'<li class="rule{" fired" if r["match"] in fired else ""}" data-level="{r["term"]}"'
                    f' data-match="{esc(r["match"])}"><span class="lv" style="background:{COLOURS[r["term"]]};'
                    f'color:{TEXT_ON[r["term"]]}">{r["term"]}</span> {esc(r["uk"])}'
                    f'{" <em>(спільне для обох таблиць)</em>" if r["common"] else ""}</li>' for r in rules)
    inputs = list(fis.inputs)
    method = METHOD + (METHOD_OR if any(i.or_of for i in fis.inputs.values()) else "")
    common_note = ""
    if fis.switch_var and not fis.alternatives:
        n_common = sum(1 for r in rules if r["common"])
        common_note = (f"<p class=note>Клітинки з рамкою однакові в обох таблицях: {n_common} спільних правил без "
                       f"умови ACTIV + по {(len(rules) - n_common) // len(fis.tables)} для кожного значення.</p>")
    body = (f'<div class="system" data-count="{len(rules)}"><h3>{esc(title)} '
            f'<span class="count">{len(rules)} правил</span>{badge}</h3>'
            f'{f"<p class=note>{note}</p>" if note else ""}<p class="method">{esc(method)}</p>'
            f'<div class="inputs">{"".join(membership_svg(n, fis) for n in inputs)}</div>'
            f'<div class="matrices">{"".join(matrices)}</div>{common_note}'
            f'<ol class="rules">{items}</ol></div>')
    return {"html": body, "rules": rules, "count": len(rules)}


def safety_block(gases: str = os.path.join("config", "gases.yaml")) -> Dict[str, Any]:
    from modules.hfs.gas_normalize import GasTable

    table = GasTable.load(gases)
    rows = "".join(f"<tr><td>{esc(s.name_uk or s.name)}</td><td>{esc(s.formula)}</td>"
                   f"<td>{s.c_crit:g} {esc(s.unit)}</td><td>{'—' if s.lel_pct is None else f'{s.lel_pct:g} об.%'}"
                   f"</td><td><small>{esc(s.source)}</small></td></tr>" for s in table.substances.values())
    rules = [{"n": 1, "term": "HH", "uk": "Правило 1: якщо нижня межа показу газу (показ мінус похибка сенсора) "
                                          "досягає його C_кр, то R — HH, що б не дали таблиці"},
             {"n": 2, "term": "HH", "uk": "Правило 2: якщо концентрація горючого газу досягає нижньої межі "
                                          "вибуховості (НКМПР), то до рішення додається позначка "
                                          "«вибухонебезпечно»"}]
    items = "".join(f'<li class="rule" data-level="{r["term"]}"><span class="lv" style="background:'
                    f'{COLOURS["HH"]};color:#fff">HH</span> {esc(r["uk"])}</li>' for r in rules)
    body = (f'<div class="system" data-count="2"><h3>Запобіжники <span class="count">2 незмінні правила</span></h3>'
            f'<p class="method">Діють після всіх таблиць і в обох режимах; таблиці не можуть їх скасувати. '
            f'Набір критичних концентрацій: <b>{esc(table.critical_set)}</b>.</p><ol class="rules">{items}</ol>'
            f'<table class="gases"><tr><th>Речовина</th><th>Формула</th><th>C_кр</th><th>НКМПР</th><th>Джерело</th>'
            f"</tr>{rows}</table></div>")
    return {"html": body, "rules": rules, "count": 2}


def model(directory: str = V2_DIR, gases: str = os.path.join("config", "gases.yaml"),
          fired: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """:return: the sections of the page: {id, title, systems [{html, rules, count}]}"""
    systems = load_all(directory)
    with open(os.path.join(directory, "top.yaml"), encoding="utf-8") as f:
        top_spec = yaml.safe_load(f) or {}
    active = str(top_spec.get("top_table", systems["top"].default))
    fired = list(fired)
    air = systems["air_lower"]
    sections = [
        {"id": "air_lower", "title": "Повітря, нижній рівень: R_AS, R_IR, R_PM2.5 (концентрація × зміна)",
         "systems": [system_block(air.instance(node), OUTPUT_UK[node], fired=fired,
                                  note="Одна таблиця для трьох груп речовин.")
                     for node in ("r_as", "r_ir", "r_pm25")]},
        {"id": "r1", "title": "Повітря, верхній рівень: R1 ((R_AS або R_IR) × R_PM2.5)",
         "systems": [system_block(systems["r1"], "R1", fired=fired)]},
        {"id": "video", "title": "Відео: R2 (частка невідомих × рух), перемикач ACTIV",
         "systems": [system_block(systems["video"], "R2", fired=fired)]},
        {"id": "acoustic", "title": "Звук: R3 (загроза слів × гучність)",
         "systems": [system_block(systems["acoustic"], "R3", fired=fired)]},
        {"id": "top", "title": "Верхній рівень: R (R1 × R2 × R3)",
         "systems": [system_block(systems["top"], f"R — {SWITCH_UK['top_table'].get(t, t)}", t,
                                  '<span class="active">діє зараз</span>' if t == active
                                  else '<span class="alt">альтернатива для порівняння</span>',
                                  fired=fired if t == active else ())
                     for t in sorted(systems["top"].tables, key=lambda t: t != active)]},
        {"id": "safety", "title": "Запобіжники газу", "systems": [safety_block(gases)]},
    ]
    return sections


def counts(sections: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    return {s["id"]: [b["count"] for b in s["systems"]] for s in sections}


# --- the page --------------------------------------------------------------------------------------------------------

CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:#1d1d1f;background:#fafafa}
header{position:sticky;top:0;background:#1f3b73;color:#fff;padding:10px 18px;z-index:2;display:flex;gap:14px;
align-items:center;flex-wrap:wrap}header h1{font-size:17px;margin:0 12px 0 0}
header input,header select{font-size:14px;padding:4px 6px;border-radius:4px;border:none}
main{padding:8px 18px 40px;max-width:1280px}section{margin-top:22px}section>h2{color:#1f3b73;
border-bottom:2px solid #1f3b73;padding-bottom:3px;font-size:18px}
.system{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 14px;margin:12px 0}
.system h3{margin:2px 0 6px;font-size:16px}.count{font-weight:normal;color:#666;font-size:13px;margin-left:8px}
.active,.alt{font-size:12px;padding:2px 8px;border-radius:10px;margin-left:8px;font-weight:600}
.active{background:#1b7f3a;color:#fff}.alt{background:#ddd;color:#333}
.method{font-size:13px;color:#444;margin:4px 0}.note{font-size:13px;color:#444;margin:4px 0}
.inputs{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0}.mf{font-size:12px}.mf svg{display:block}
.legend span{display:block;font-size:11px;color:#333}.legend i{display:inline-block;width:10px;height:10px;
margin-right:4px;border:1px solid #555;vertical-align:middle}
.matrices{display:flex;flex-wrap:wrap;gap:18px;margin:8px 0}.matrix table{border-collapse:collapse;font-size:13px}
.matrix th{font-weight:normal;font-size:12px;padding:3px 6px;color:#333}.matrix .corner{font-size:11px;color:#666}
.mt{font-size:13px;font-weight:600;margin-bottom:3px}
.cell{width:46px;height:30px;text-align:center;font-weight:700;border:2px solid #fff}
.cell.common{outline:2px dashed #000;outline-offset:-4px}.cell.dim{opacity:.18}
ol.rules{columns:2;column-gap:28px;font-size:13px;padding-left:22px}ol.rules li{break-inside:avoid;margin:2px 0}
.lv{display:inline-block;min-width:22px;text-align:center;font-size:11px;font-weight:700;border-radius:3px;
padding:0 3px}li.fired{background:#fff3b0;outline:2px solid #e6550d}li.hidden,.hidden{display:none}
table.gases{border-collapse:collapse;font-size:12px;margin-top:6px}table.gases td,table.gases th{border-bottom:1px solid
#ddd;padding:2px 8px;text-align:left}.fired-note{background:#fff3b0;padding:6px 10px;border-radius:4px;font-size:13px}
footer{font-size:12px;color:#666;margin-top:30px}
"""

JS = """
const q=document.getElementById('q'),sec=document.getElementById('sec'),lvl=document.getElementById('lvl');
function apply(){const text=q.value.trim().toLowerCase(),s=sec.value,l=lvl.value;
 document.querySelectorAll('section').forEach(section=>{let shown=0;
  const on=!s||section.id===s;
  section.querySelectorAll('li.rule').forEach(li=>{const ok=on&&(!l||li.dataset.level===l)&&
   (!text||li.textContent.toLowerCase().includes(text));li.classList.toggle('hidden',!ok);if(ok)shown++;});
  section.querySelectorAll('td.cell').forEach(td=>td.classList.toggle('dim',!!l&&td.dataset.level!==l));
  section.classList.toggle('hidden',!on||(!!(text||l)&&shown===0));});
 document.getElementById('shown').textContent=document.querySelectorAll('li.rule:not(.hidden)').length;}
[q,sec,lvl].forEach(e=>e.addEventListener('input',apply));apply();
"""


def render(sections: List[Dict[str, Any]], subtitle: str = "", fired_note: str = "") -> str:
    total = sum(b["count"] for s in sections for b in s["systems"])
    options = "".join(f'<option value="{s["id"]}">{esc(s["title"].split(":")[0])}</option>' for s in sections)
    levels = "".join(f'<option value="{t}">{t} — {LEVEL_UK[t]}</option>' for t in LEVELS)
    body = "".join(f'<section id="{s["id"]}"><h2>{esc(s["title"])}</h2>'
                   + "".join(b["html"] for b in s["systems"]) + "</section>" for s in sections)
    summary = "; ".join(f'{s["title"].split(":")[0]}: {" + ".join(str(b["count"]) for b in s["systems"])}'
                        for s in sections)
    return (f'<!DOCTYPE html><html lang="uk"><head><meta charset="utf-8"><title>Правила системи безпеки</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head><body>'
            f'<header><h1>Правила автономної системи</h1><input id="q" type="search" placeholder="Пошук: '
            f'небезпечна, ACTIV, HH…" size="28"><select id="sec"><option value="">усі підсистеми</option>{options}'
            f'</select><select id="lvl"><option value="">усі рівні виходу</option>{levels}</select>'
            f'<span>показано <b id="shown">{total}</b> з {total} правил</span></header><main>'
            f'<p class="note">Згенеровано з налаштувань <code>config/fuzzy/v2/</code> і <code>config/gases.yaml</code>'
            f'{esc(subtitle)}. Кольори рівнів: '
            + " ".join(f'<span class="lv" style="background:{COLOURS[t]};color:{TEXT_ON[t]}">{t}</span> '
                       f'{LEVEL_UK[t]}' for t in LEVELS)
            + f'.</p><p class="note">Кількість правил: {esc(summary)}.</p>'
            f'{f"<p class=fired-note>{esc(fired_note)}</p>" if fired_note else ""}{body}'
            f'<footer>python -m tools.make_rules_page</footer></main><script>{JS}</script></body></html>')


def page(directory: str = V2_DIR, gases: str = os.path.join("config", "gases.yaml"),
         fired: Iterable[str] = (), subtitle: str = "", fired_note: str = "") -> str:
    return render(model(directory, gases, fired), subtitle, fired_note)


def fired_of(payload: Optional[Dict[str, Any]]) -> List[str]:
    """:return: the rule texts that fired in an ``hfs_risk`` payload (every level)"""
    if not payload:
        return []
    return [text for texts in (payload.get("fired_rules_by_level") or {}).values() for text in texts]


def write(out: str = OUT, directory: str = V2_DIR, gases: str = os.path.join("config", "gases.yaml")) -> str:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page(directory, gases))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="All rule tables of the autonomous system on one HTML page")
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--dir", default=V2_DIR)
    parser.add_argument("--gases", default=os.path.join("config", "gases.yaml"))
    args = parser.parse_args(argv)
    path = write(args.out, args.dir, args.gases)
    print(json.dumps(counts(model(args.dir, args.gases)), ensure_ascii=False), "→", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
