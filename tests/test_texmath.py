"""TOD-81: LaTeX math subset → MathML (PDF via Chrome) and OMML (Word equations)."""
import xml.dom.minidom

import pytest

from tools.logic_docs import render
from tools.logic_docs.texmath import MathError, parse, to_mathml, to_omml

OMML_NS = ('<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">{}</w:p>')


@pytest.mark.parametrize("src", [r"x_g = \sum_i \frac{c_i}{c_i^{cr}}, \quad d_g = x_g(t) - x_g(t - \Delta t)",
                                 r"t = \frac{\sum_i d_i}{N}", r"\mathrm{WER} = \frac{S + D + I}{N}",
                                 r"|\nabla R| < 0,05", r"\delta_x", r"N_{unk}/N"])
def test_formulas_become_valid_mathml_and_omml(src):
    xml.dom.minidom.parseString(to_mathml(src, display=True))
    xml.dom.minidom.parseString(OMML_NS.format(to_omml(src)))


def test_structure():
    m = to_mathml(r"\frac{\Delta C_g}{C_g^{cr}}")
    assert "<mfrac>" in m and "<mi>Δ</mi>" in m and "<mtext>cr</mtext>" in m       # a label index is upright
    assert "<munder><mo>∑</mo>" in to_mathml(r"\sum_i d_i")
    o = to_omml(r"\frac{a}{b_i}")
    assert "<m:f>" in o and "<m:sSub>" in o
    assert parse("0.05") == ("row", [("num", "0,05")])                                 # decimal comma


def test_unsupported_command_fails_loudly():
    with pytest.raises(MathError):
        to_mathml(r"\int_0^1 x")


def test_inline_math_in_html_and_docx_runs():
    assert "<math" in render.inline_html("вікно $\\Delta t$ = 60 с") and "$" not in render.inline_html("$x$")
    assert "<m:oMath>" in render._runs("частка $N_{unk}/N$")
