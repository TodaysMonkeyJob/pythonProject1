"""TOD-80: the top-level approaches are named by what they do — «підхід без завищення небезпеки» / non-overestimating
and «адитивний підхід» / additive — never after a person. The old config value is read silently by the loader only."""
import re
import subprocess

import pytest

from modules.hfs.v2.top import LEGACY_TABLES, TopLevelV2

OLD = "super" + "visor"                       # spelled in parts so this file does not match itself
OLD_UK = "кер" + "івник"
ALIAS_LINE = ("modules/hfs/v2/top.py", "LEGACY_TABLES = {")
SCOPES = ("*.py", "*.yaml", "*.yml", "*.j2", "*.md", "*.csv", "*.json", "*.jsonl", "*.html", "*.txt")


def tracked_text_hits():
    try:
        out = subprocess.run(["git", "grep", "-Iin", "-e", OLD, "-e", OLD_UK, "--", *SCOPES,
                              ":!data/rules/changelog.jsonl"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        pytest.skip("git is not available")
    hits = []
    for line in out.stdout.splitlines():
        path, _, text = line.split(":", 2)
        if path == ALIAS_LINE[0] and ALIAS_LINE[1] in text:
            continue
        hits.append(line[:160])
    return hits


def test_no_person_named_approach_anywhere():
    assert tracked_text_hits() == []


def test_the_old_config_value_is_an_alias():
    from modules.hfs.v2.hierarchy import Hierarchy

    assert LEGACY_TABLES == {OLD: "non_overestimating"}
    top = TopLevelV2(Hierarchy(), top_table=OLD)
    assert top.table_name == "non_overestimating" and re.search(OLD, repr(top.combine({}))) is None
