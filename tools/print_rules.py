"""
Rule printout of the V2 rule-table systems (TOD-57), for the article::

    python -m tools.print_rules                 # every system of config/fuzzy/v2: terms, table, IF–THEN list
    python -m tools.print_rules r1 --if-then    # one system, only the IF–THEN list

Tables come out as markdown in the same form as the supervisor's spec (rows × columns → output term); for systems
with two tables switched by a crisp variable, cells equal in both tables are in bold and listed once as "common"
rules without the switch condition (the spec's count: video 8 common + 8 + 8 = 24).
"""
import argparse
import sys

from core.fuzzy.table import V2_DIR, describe_terms, load_all, markdown_table


def render(fis, if_then_only: bool = False) -> str:
    out = [f"## {fis.name}" + (f" — {fis.description}" if fis.description else ""), ""]
    if not if_then_only:
        for name, i in fis.inputs.items():
            label = i.label or name
            members = f" = max({', '.join(i.or_of)})" if i.or_of else ""
            out.append(f"- input {label}{members}: {describe_terms(i.terms)}")
        out += [f"- output {fis.output_name}: {describe_terms(fis.output)}", ""]
        keys = [None] if fis.switch_var is None else [fis.default] if fis.alternatives else list(fis.tables)
        for key in keys:
            if key is not None:
                out += [f"**{fis.switch_var} = {key}**", ""]
            out += [markdown_table(fis, key), ""]
    rules = fis.rules()
    if fis.alternatives:
        out.append(f"{len(rules)} rules ({fis.switch_var} = {fis.default}; other tables: "
                   f"{', '.join(k for k in fis.tables if k != fis.default)}):")
    elif fis.switch_var:
        common = sum(r["common"] for r in rules)
        per = {k: sum(r["switch"] == k for r in rules) for k in fis.tables}
        out.append(f"{len(rules)} rules: {common} common (both tables, no {fis.switch_var} condition) + "
                   + " + ".join(f"{n} for {fis.switch_var} = {k}" for k, n in per.items()) + ":")
    else:
        out.append(f"{len(rules)} rules:")
    out += [f"{i}. {r['text']}" + ("  [common]" if r.get("common") else "") for i, r in enumerate(rules, start=1)]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Print the V2 rule-table fuzzy systems")
    parser.add_argument("systems", nargs="*", help="system names (default: all)")
    parser.add_argument("--dir", default=V2_DIR)
    parser.add_argument("--if-then", action="store_true", help="only the IF–THEN rule lists")
    args = parser.parse_args(argv)
    systems = load_all(args.dir)
    unknown = [s for s in args.systems if s not in systems]
    if unknown:
        print(f"unknown systems {unknown}; have {sorted(systems)}", file=sys.stderr)
        return 1
    for name in args.systems or sorted(systems):
        print(render(systems[name], args.if_then))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
