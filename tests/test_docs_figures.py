"""The short documentation of the autonomous system: figures from the configs, the threat cube, the writing rules."""
import json
import os
import re

import pytest

from tools import make_docs_figures as figures

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(REPO, "docs", "system_part1_uk.md")
LEVEL = {"L": 0, "M": 1, "H": 2, "HH": 3}


def test_the_cube_is_the_top_level_of_the_running_system():
    cells = figures.cube_cells()
    assert len(cells) == 64 and len({(c["r1"], c["r2"], c["r3"]) for c in cells}) == 64
    for c in cells:   # the additive table applied twice: levels add, capped at HH
        assert LEVEL[c["r"]] == min(3, LEVEL[c["r1"]] + LEVEL[c["r2"]] + LEVEL[c["r3"]]), c
        assert LEVEL[c["r12"]] == min(3, LEVEL[c["r1"]] + LEVEL[c["r2"]])
    assert {c["r"] for c in cells} == set(LEVEL)


def test_the_four_colours_differ_in_greyscale():
    def lightness(hex_colour):
        r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
        return 116 * (y ** (1 / 3) if y > 0.008856 else 7.787 * y + 16 / 116) - 16

    values = sorted(lightness(c) for c in figures.COLOURS.values())
    assert all(b - a >= 10 for a, b in zip(values, values[1:], strict=False)), values


def test_all_figures_regenerate_with_one_command(tmp_path):
    result = figures.build(str(tmp_path))
    names = {os.path.basename(f) for f in result["files"]}
    for expected in ("hierarchy.png", "threat_cube.png", "threat_cube_slices.png", "threat_cube.html",
                     "mf_type2.png", "rules_r1.png", "rules_video_true.png", "rules_top.png", "example.json"):
        assert expected in names
    html = (tmp_path / "threat_cube.html").read_text(encoding="utf-8")
    cells = json.loads(re.search(r"const CELLS = (\[.*?\]), COL", html).group(1))
    assert len(cells) == 64 and "R12" in html and "<script src" not in html          # self-contained


def test_the_worked_example_matches_the_document():
    example = figures.example()
    text = open(DOC, encoding="utf-8").read()
    for key in ("r1", "r2", "r3", "r12", "r"):
        value = f"{example[key]['value']:.2f}".replace(".", ",")
        assert value in text, (key, value)
    assert example["r"]["term"] == "HH" and example["r12"]["term"] == "HH"


@pytest.mark.parametrize("forbidden", ["TOD-", "було змінено", "було додано", "реалізовано", "У нас є", "V2",
                                        "версі"])
def test_the_document_follows_the_writing_rules(forbidden):
    assert forbidden not in open(DOC, encoding="utf-8").read()


def test_the_document_has_every_section_and_its_figures():
    text = open(DOC, encoding="utf-8").read()
    for title in ("Будова системи", "Забруднення повітря", "Відео", "Звук", "Загальна загроза",
                  "Функції належності", "Калібрування й режими", "Приклад"):
        assert re.search(rf"^# \d\. {title}", text, re.M), title
    for image in re.findall(r"\]\((figures/[^)]+)\)", text):
        assert os.path.isfile(os.path.join(REPO, "docs", image)), image
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text.split("# 9. Джерела")[0])}
    listed = {int(n) for n in re.findall(r"^\[(\d+)\]", text, re.M)}
    assert cited <= listed
