"""Deterministic scorers: exact match, contains and numeric tolerance."""

from __future__ import annotations

import math
import re
from typing import Any

from evalkit.scorers.base import Score, Scorer


def _text(v: Any) -> str:
    return v if isinstance(v, str) else ("" if v is None else str(v))


def _norm(s: str, case_sensitive: bool, strip: bool) -> str:
    if strip:
        s = " ".join(s.split())
    return s if case_sensitive else s.casefold()


class ExactMatch(Scorer):
    """1 if output equals expected (or any item, if expected is a list)."""

    def __init__(self, *, case_sensitive: bool = False, strip: bool = True, name: str = "exact"):
        self.case_sensitive, self.strip, self.name = case_sensitive, strip, name

    def score(self, input, output, expected=None) -> Score:
        if expected is None:
            return Score(None, "no expected value")
        options = expected if isinstance(expected, list) else [expected]
        out = _norm(_text(output), self.case_sensitive, self.strip)
        for opt in options:
            if out == _norm(_text(opt), self.case_sensitive, self.strip):
                return Score(1.0, "match")
        return Score(0.0, f"expected {expected!r}, got {_text(output)[:200]!r}")


class Contains(Scorer):
    """Share of required substrings found in the output.

    Substrings come from `values` or, if not given, from `expected` (string or list).
    With `mode='all'` the score is the fraction found; with `mode='any'` it is 1 if any is found.
    """

    def __init__(self, values: list[str] | None = None, *, mode: str = "all", case_sensitive: bool = False, name: str = "contains"):
        if mode not in ("all", "any"):
            raise ValueError("mode must be 'all' or 'any'")
        self.values, self.mode, self.case_sensitive, self.name = values, mode, case_sensitive, name

    def score(self, input, output, expected=None) -> Score:
        needles = self.values if self.values is not None else expected
        if needles is None:
            return Score(None, "nothing to look for")
        needles = [needles] if isinstance(needles, str) else list(needles)
        out = _norm(_text(output), self.case_sensitive, False)
        found = [n for n in needles if _norm(_text(n), self.case_sensitive, False) in out]
        missing = [n for n in needles if n not in found]
        if self.mode == "any":
            return Score(1.0 if found else 0.0, f"found {found}" if found else f"none of {needles} found")
        return Score(len(found) / len(needles), "all found" if not missing else f"missing {missing}")


_NUMBER = re.compile(r"[-+]?(?:\d+[.,]?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUMBER.findall(_text(v).replace("−", "-"))
    if not m:
        return None
    return float(m[-1].replace(",", "."))  # last number in the text is usually the answer


class NumericTolerance(Scorer):
    """1 if the (last) number in the output is within abs_tol or rel_tol of expected."""

    def __init__(self, *, abs_tol: float = 1e-6, rel_tol: float = 0.0, name: str = "numeric"):
        self.abs_tol, self.rel_tol, self.name = abs_tol, rel_tol, name

    def score(self, input, output, expected=None) -> Score:
        exp = parse_number(expected)
        if exp is None:
            return Score(None, "expected is not a number")
        got = parse_number(output)
        if got is None:
            return Score(0.0, "no number in output")
        ok = math.isclose(got, exp, abs_tol=self.abs_tol, rel_tol=self.rel_tol)
        return Score(1.0 if ok else 0.0, f"got {got}, expected {exp}")
