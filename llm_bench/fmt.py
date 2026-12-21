"""Числа и цвета в консоли."""
from __future__ import annotations

import os
import sys

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def paint(s: str, code: str) -> str:
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def green(s): return paint(s, "38;2;118;185;0")
def dim(s): return paint(s, "2")
def bold(s): return paint(s, "1")
def red(s): return paint(s, "31")
def yellow(s): return paint(s, "33")


def num(v, digits: int | None = None) -> str:
    """1234.5 → «1 234», 7.05 → «7,05», None → «—»."""
    if v is None:
        return "—"
    if digits is None:
        digits = 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",")


def klen(n: int) -> str:
    return f"{n / 1000:.0f}K" if n >= 1000 else str(n)
