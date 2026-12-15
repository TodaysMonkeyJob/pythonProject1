"""
A small LaTeX math subset → MathML (HTML, printed to PDF by Chrome) and OMML (native Word equations in DOCX),
stdlib only (TOD-81: typeset formulas without pandoc / LaTeX).

Supported: ``\\frac{a}{b}``, ``x_{i}``, ``x^{cr}``, ``\\sum``, Greek letters (``\\Delta``, ``\\delta``, ``\\nabla`` …),
``\\cdot``, ``\\times``, ``\\le``, ``\\ge``, ``\\approx``, ``\\min`` / ``\\max``, ``\\text{…}``, ``\\mathrm{…}``,
groups ``{…}``, letters, numbers (decimal comma or point) and the operators ``= + - − / ( ) [ ] , ; | < >``.
Anything else raises ``MathError`` (better a failing build than a silently wrong formula).

In text: ``$…$`` inline, a paragraph ``$$…$$`` displayed (``tools/logic_docs/build.markdown_blocks``).
"""
import html
import re
from typing import List, Tuple

SYMBOLS = {"Delta": "Δ", "delta": "δ", "nabla": "∇", "sum": "∑", "sigma": "σ", "mu": "μ", "tau": "τ", "alpha": "α",
           "beta": "β", "gamma": "γ", "lambda": "λ", "theta": "θ", "cdot": "·", "times": "×", "le": "≤", "ge": "≥",
           "approx": "≈", "to": "→", "infty": "∞", "pm": "±", "ldots": "…"}
OPERATORS = set("=+-−/()[],;|<>·×≤≥≈→±…∑")
FUNCTIONS = ("min", "max", "log", "exp")

Node = Tuple


class MathError(ValueError):
    pass


def _tokens(src: str) -> List[str]:
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c.isspace():
            i += 1
        elif c == "\\":
            m = re.match(r"\\([A-Za-z]+|[,;!{} ])", src[i:])
            if not m:
                raise MathError(f"bad command at {src[i:]!r}")
            out.append(m.group(0))
            i += len(m.group(0))
        elif c.isdigit():
            m = re.match(r"\d+(?:[.,]\d+)?", src[i:])
            out.append(m.group(0))
            i += len(m.group(0))
        else:
            out.append(c)
            i += 1
    return out


class _Parser:
    def __init__(self, src: str):
        self.src, self.t, self.i = src, _tokens(src), 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise MathError(f"unexpected end of {self.src!r}")
        self.i += 1
        return tok

    def group(self) -> Node:
        if self.peek() == "{":
            self.take()
            row = self.row("}")
            self.take()
            return row
        return self.atom()

    def raw_group(self) -> str:
        if self.take() != "{":
            raise MathError(f"expected {{ in {self.src!r}")
        depth, parts = 1, []
        while True:
            tok = self.take()
            depth += {"{": 1, "}": -1}.get(tok, 0)
            if depth == 0:
                return "".join(parts)
            parts.append(" " if tok in ("\\ ", "\\,", "\\;") else tok)

    def atom(self) -> Node:
        tok = self.take()
        if tok == "\\frac":
            return ("frac", self.group(), self.group())
        if tok in ("\\text", "\\mathrm"):
            return ("text", self.raw_group())
        if tok in ("\\,", "\\;", "\\ ", "\\quad", "\\qquad"):
            return ("space",)
        if tok.startswith("\\"):
            name = tok[1:]
            if name in FUNCTIONS:
                return ("text", name)
            if name in SYMBOLS:
                sym = SYMBOLS[name]
                return ("op", sym) if sym in OPERATORS else ("id", sym)
            raise MathError(f"unsupported command {tok} in {self.src!r}")
        if tok[0].isdigit():
            return ("num", tok.replace(".", ","))
        if tok in OPERATORS or tok == "-":
            return ("op", "−" if tok == "-" else tok)
        if tok.isalpha():
            return ("id", tok)
        raise MathError(f"unsupported token {tok!r} in {self.src!r}")

    def row(self, end=None) -> Node:
        items: List[Node] = []
        while self.peek() is not None and self.peek() != end:
            base = self.atom() if self.peek() != "{" else self.group()
            sub = sup = None
            while self.peek() in ("_", "^"):
                if self.take() == "_":
                    sub = _label(self.group())
                else:
                    sup = _label(self.group())
            items.append(base if sub is None and sup is None else ("script", base, sub, sup))
        return ("row", items)


def _label(node: Node) -> Node:
    """A multi-letter index (``cr``, ``unk``, ``AS``) is a label, set upright — not a product of italic variables"""
    if node[0] == "row" and len(node[1]) > 1 and all(n[0] in ("id", "num") for n in node[1]) \
            and any(n[0] == "id" for n in node[1]) and all(n[1].isascii() for n in node[1]):
        return ("text", "".join(n[1] for n in node[1]))
    return node


def parse(src: str) -> Node:
    p = _Parser(src)
    node = p.row()
    if p.peek() is not None:
        raise MathError(f"unbalanced braces in {src!r}")
    return node


# --- MathML ------------------------------------------------------------------------------------------------------

def _mathml(node: Node) -> str:
    kind = node[0]
    if kind == "row":
        inner = "".join(_mathml(n) for n in node[1])
        return inner if len(node[1]) == 1 else f"<mrow>{inner}</mrow>"
    if kind == "id":
        return f"<mi>{html.escape(node[1])}</mi>"
    if kind == "num":
        return f"<mn>{html.escape(node[1])}</mn>"
    if kind == "op":
        fence = " stretchy='false'" if node[1] in "()[]|" else ""      # inline fences keep the text size
        return f"<mo{fence}>{html.escape(node[1])}</mo>"
    if kind == "text":
        return f"<mtext>{html.escape(node[1])}</mtext>"
    if kind == "space":
        return "<mspace width='1em'/>"
    if kind == "frac":
        return f"<mfrac>{_wrap(node[1])}{_wrap(node[2])}</mfrac>"
    _, base, sub, sup = node
    big = base[0] == "op" and base[1] == "∑"
    tag = {(True, False): "sub", (False, True): "sup", (True, True): "subsup"}[(sub is not None, sup is not None)]
    if big:
        tag = {"sub": "under", "sup": "over", "subsup": "underover"}[tag]
    parts = _wrap(base) + (_wrap(sub) if sub is not None else "") + (_wrap(sup) if sup is not None else "")
    return f"<m{tag}>{parts}</m{tag}>"


def _wrap(node: Node) -> str:
    out = _mathml(node)
    return out if out.startswith("<mrow>") or node[0] != "row" else f"<mrow>{out}</mrow>"


def to_mathml(src: str, display: bool = False) -> str:
    return (f"<math xmlns='http://www.w3.org/1998/Math/MathML' display='{'block' if display else 'inline'}'>"
            f"{_wrap(parse(src))}</math>")


# --- OMML (Word) ----------------------------------------------------------------------------------------------------

def _run(text: str, plain: bool) -> str:
    rpr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{rpr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>' \
           f'<m:t xml:space="preserve">{html.escape(text, quote=False)}</m:t></m:r>'


def _omml(node: Node) -> str:
    kind = node[0]
    if kind == "row":
        return "".join(_omml(n) for n in node[1])
    if kind == "id":
        return _run(node[1], plain=not node[1].isascii())          # Greek upright, Latin italic
    if kind in ("num", "op", "text"):
        return _run(node[1] if kind != "text" else node[1], plain=True)
    if kind == "space":
        return _run("\u2003", plain=True)
    if kind == "frac":
        return f"<m:f><m:num>{_omml(node[1])}</m:num><m:den>{_omml(node[2])}</m:den></m:f>"
    _, base, sub, sup = node
    e = f"<m:e>{_omml(base)}</m:e>"
    s = f"<m:sub>{_omml(sub)}</m:sub>" if sub is not None else ""
    p = f"<m:sup>{_omml(sup)}</m:sup>" if sup is not None else ""
    tag = {(True, False): "sSub", (False, True): "sSup", (True, True): "sSubSup"}[(sub is not None, sup is not None)]
    return f"<m:{tag}>{e}{s}{p}</m:{tag}>"


def to_omml(src: str) -> str:
    """:return: an ``m:oMath`` element (place it in a ``w:p``; wrap in ``m:oMathPara`` for a displayed formula)"""
    return f"<m:oMath>{_omml(parse(src))}</m:oMath>"


INLINE = re.compile(r"\$([^$]+)\$")
