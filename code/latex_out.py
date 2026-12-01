"""Helpers that write LaTeX: numbers, tables and macros.

The report never contains numbers typed by hand: every number quoted in the
text is a macro written here by the code, so a rerun updates text and tables
together.
"""
import math
import re

import config as C


def num(x, d=2):
    """Fixed-point number for LaTeX, with a minus sign that works both in text
    and inside math mode (\\ensuremath), e.g. in '$t=\\macro$'."""
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) != 0.0:
        return r"\ensuremath{-}" + s[1:]
    return s.lstrip("-")                      # avoid printing "-0.00"


def sci(x, d=1):
    """Scientific notation, e.g. 1.0e-16 -> $1.0\\times 10^{-16}$."""
    if x == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    mant = round(x / 10 ** exp, d)
    if abs(mant) >= 10:                       # e.g. 9.97e-17 rounds to 10.0
        mant, exp = mant / 10, exp + 1
    return rf"${mant:.{d}f}\times 10^{{{exp}}}$"


def pval(p, d=3):
    """p-value with d decimals; '<0.001' below the last printed digit."""
    floor = 10.0 ** (-d)
    return rf"\ensuremath{{<}}{floor:.{d}f}" if p < floor else f"{p:.{d}f}"


def prel(p, d=3):
    """p-value WITH its relation sign, for text written as '$p\\macro$':
    '=0.054', or '<0.001' below the last printed digit."""
    floor = 10.0 ** (-d)
    return rf"\ensuremath{{<}}{floor:.{d}f}" if p < floor else rf"\ensuremath{{=}}{p:.{d}f}"


def month_name(p):
    """pandas Period -> 'August 1963'."""
    return p.strftime("%B %Y")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


_MACRO_NAMES = set()          # all macro names written in this run


def write_macros(name, macros):
    """Write tables/<name>.tex with one \\newcommand per number quoted in text.
    A name used twice (in any macro file) would break the LaTeX compilation,
    so it stops the run here instead."""
    lines = [f"% Written by code/{name.split('_')[-1]}.py via run_all.py -- do not edit."]
    for key, value in macros.items():
        if not re.fullmatch(r"[A-Za-z]+", key):
            raise ValueError(f"macro name must contain letters only: {key}")
        if key in _MACRO_NAMES:
            raise ValueError(f"macro defined twice: {key}")
        _MACRO_NAMES.add(key)
        lines.append(rf"\newcommand{{\{key}}}{{{value}}}")
    write(C.TABLES / f"{name}.tex", "\n".join(lines) + "\n")
