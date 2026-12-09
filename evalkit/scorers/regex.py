"""Regex scorer."""

from __future__ import annotations

import re

from evalkit.scorers.base import Score, Scorer

_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}


class Regex(Scorer):
    """1 if the pattern matches the output. Pattern from `pattern` or, if not given, from `expected`.

    `mode`: 'search' (anywhere), 'fullmatch' (whole output). `negate=True` scores 1 when it does NOT match
    (useful for "must not mention X").
    """

    def __init__(self, pattern: str | None = None, *, flags: str = "", mode: str = "search", negate: bool = False, name: str = "regex"):
        if mode not in ("search", "fullmatch"):
            raise ValueError("mode must be 'search' or 'fullmatch'")
        self.flags = 0
        for f in flags:
            self.flags |= _FLAGS[f]
        self.compiled = re.compile(pattern, self.flags) if pattern is not None else None
        self.mode, self.negate, self.name = mode, negate, name

    def score(self, input, output, expected=None) -> Score:
        rx = self.compiled
        if rx is None:
            if expected is None:
                return Score(None, "no pattern")
            rx = re.compile(str(expected), self.flags)
        text = output if isinstance(output, str) else str(output)
        m = rx.fullmatch(text.strip()) if self.mode == "fullmatch" else rx.search(text)
        hit = m is not None
        ok = hit != self.negate
        what = f"matched {m.group(0)[:80]!r}" if m else f"no match for /{rx.pattern}/"
        return Score(1.0 if ok else 0.0, what)
