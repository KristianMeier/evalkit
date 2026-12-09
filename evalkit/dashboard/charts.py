"""Server-rendered SVG charts (no JS charting library).

Colors are CSS custom properties (--series-1..8 etc.) defined in base.html, so light and dark
mode swap in one place. Categorical slots are assigned in fixed order by scorer, never by rank.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any, Sequence

from markupsafe import Markup

N_SLOTS = 8


def series_var(index: int) -> str:
    return f"var(--series-{index % N_SLOTS + 1})"


def ci_bar(mean: float, low: float, high: float, slot: int = 0, width: int = 90) -> Markup:
    """Tiny 0-1 scale with the CI as a segment and the mean as a dot, for table cells."""
    if any(math.isnan(v) for v in (mean, low, high)):
        return Markup("")
    pad = 5
    x = lambda v: pad + v * (width - 2 * pad)  # noqa: E731
    color = series_var(slot)
    return Markup(
        f'<svg class="cibar" width="{width}" height="14" viewBox="0 0 {width} 14" aria-hidden="true">'
        f'<line x1="{pad}" x2="{width - pad}" y1="7" y2="7" class="axis-line"/>'
        f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="7" y2="7" stroke="{color}" stroke-width="4" stroke-linecap="round" opacity="0.45"/>'
        f'<circle cx="{x(mean):.1f}" cy="7" r="4" fill="{color}" class="ringed"/></svg>'
    )


def line_chart(series: dict[str, list[dict[str, Any] | None]], x_labels: Sequence[str], *,
               width: int = 1180, height: int = 320, slots: dict[str, int] | None = None) -> Markup:
    """Mean per series over x (runs in time order) with a 95% CI band. Y is fixed to the 0-1 score scale.

    series: {name: [ {mean, low, high, href, tip} | None, ... ]}, aligned with x_labels.
    """
    slots = slots or {name: i for i, name in enumerate(series)}
    ml, mr, mt, mb = 44, 150, 14, 40
    pw, ph = width - ml - mr, height - mt - mb
    n = len(x_labels)
    X = (lambda i: ml + pw / 2) if n <= 1 else (lambda i: ml + i * pw / (n - 1))
    Y = lambda v: mt + (1 - v) * ph  # noqa: E731

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" style="max-width:100%;height:auto" role="img" aria-label="Scores over time">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        y = Y(t)
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" class="{"axis-line" if t == 0 else "grid-line"}"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{t:.2f}</text>')
    # x labels: first, last and a few in between, never overlapping
    step = max(1, math.ceil(n / 6))
    for i, lab in enumerate(x_labels):
        if i % step == 0 or i == n - 1:
            if i != n - 1 and n - 1 - i < step / 2:
                continue
            out.append(f'<text x="{X(i):.1f}" y="{height - mb + 18}" text-anchor="middle" class="tick">{escape(lab)}</text>')

    end_labels = []
    for name, pts in series.items():
        color = series_var(slots[name])
        # contiguous segments (a run may lack a scorer)
        segs, cur = [], []
        for i, p in enumerate(pts):
            if p is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append((i, p))
        if cur:
            segs.append(cur)
        for seg in segs:
            if len(seg) > 1:
                upper = " ".join(f"{X(i):.1f},{Y(p['high']):.1f}" for i, p in seg)
                lower = " ".join(f"{X(i):.1f},{Y(p['low']):.1f}" for i, p in reversed(seg))
                out.append(f'<polygon points="{upper} {lower}" fill="{color}" opacity="0.10"/>')
                line = " ".join(f"{X(i):.1f},{Y(p['mean']):.1f}" for i, p in seg)
                out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            else:
                i, p = seg[0]
                out.append(f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{Y(p["high"]):.1f}" y2="{Y(p["low"]):.1f}" stroke="{color}" stroke-width="2" opacity="0.35"/>')
        for i, p in enumerate(pts):
            if p is None:
                continue
            tip = escape(p.get("tip", ""))
            href = p.get("href")
            open_tag, close_tag = (f'<a href="{escape(href)}" class="pt">', '</a>') if href else ('<g class="pt">', '</g>')
            out.append(f'{open_tag}<title>{tip}</title>'
                       f'<circle cx="{X(i):.1f}" cy="{Y(p["mean"]):.1f}" r="11" fill="transparent"/>'
                       f'<circle cx="{X(i):.1f}" cy="{Y(p["mean"]):.1f}" r="4" fill="{color}" class="ringed"/>{close_tag}')
        last = next(((i, p) for i, p in reversed(list(enumerate(pts))) if p is not None), None)
        if last:
            end_labels.append([Y(last[1]["mean"]), name, color])

    # direct labels at the right edge, nudged apart (text in text ink, swatch carries identity)
    end_labels.sort()
    for k in range(1, len(end_labels)):
        if end_labels[k][0] - end_labels[k - 1][0] < 15:
            end_labels[k][0] = end_labels[k - 1][0] + 15
    lx = ml + pw + 14
    for y, name, color in end_labels:
        out.append(f'<line x1="{lx}" x2="{lx + 12}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<text x="{lx + 18}" y="{y + 4:.1f}" class="label">{escape(name)}</text>')
    out.append("</svg>")
    return Markup("".join(out))
