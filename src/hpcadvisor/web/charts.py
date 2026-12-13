"""Dependency-free server-side SVG charts (CSP-safe: no inline styles/scripts; colours come from CSS classes)."""
from __future__ import annotations

import math
from html import escape

from markupsafe import Markup

STATE_CLASS = {"COMPLETED": "c-ok", "SUCCESS": "c-ok", "RUNNING": "c-info", "PENDING": "c-warn", "SUBMITTED": "c-warn", "CREATED": "c-mut",
               "RESULT_PENDING": "c-warn", "FAILED": "c-bad", "TIMEOUT": "c-bad", "OUT_OF_MEMORY": "c-bad", "CANCELLED": "c-mut", "SUBMIT_FAILED": "c-bad"}


def _fmt(v: float) -> str:
    return f"{v:g}" if 0.001 <= abs(v) < 100000 else f"{v:.0e}"


def scatter_loglog(points, w: int = 520, h: int = 340, xlabel: str = "actual runtime (s)", ylabel: str = "predicted runtime (s)") -> Markup:
    pts = [(x, y) for x, y in points if x and y and x > 0 and y > 0]
    if not pts:
        return Markup('<p class="muted">No finished jobs with a measured runtime yet.</p>')
    vals = [v for p in pts for v in p]
    lo, hi = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
    if hi == lo:
        hi += 1
    L, R, T, B = 58, 14, 12, 44
    pw, ph = w - L - R, h - T - B

    def tx(v):
        return L + (math.log10(v) - lo) / (hi - lo) * pw

    def ty(v):
        return T + ph - (math.log10(v) - lo) / (hi - lo) * ph
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(ylabel)} versus {escape(xlabel)}">']
    for k in range(lo, hi + 1):
        x, y = tx(10.0**k), ty(10.0**k)
        out.append(f'<line class="gl" x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T + ph}"/><line class="gl" x1="{L}" y1="{y:.1f}" x2="{L + pw}" y2="{y:.1f}"/>'
                   f'<text class="tick" x="{x:.1f}" y="{h - 26}" text-anchor="middle">{_fmt(10.0**k)}</text><text class="tick" x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{_fmt(10.0**k)}</text>')
    out.append(f'<line class="ideal" x1="{tx(10.0**lo):.1f}" y1="{ty(10.0**lo):.1f}" x2="{tx(10.0**hi):.1f}" y2="{ty(10.0**hi):.1f}"/>')
    for x, y in pts:
        out.append(f'<circle class="dot c-brand" cx="{tx(x):.1f}" cy="{ty(y):.1f}" r="4.5"><title>actual {x:.4g}s, predicted {y:.4g}s</title></circle>')
    out.append(f'<text class="axl" x="{L + pw / 2:.0f}" y="{h - 6}" text-anchor="middle">{escape(xlabel)}</text>'
               f'<text class="axl" transform="rotate(-90 14 {T + ph / 2:.0f})" x="14" y="{T + ph / 2:.0f}" text-anchor="middle">{escape(ylabel)}</text></svg>')
    return Markup("".join(out))


def donut(counts: dict[str, int], size: int = 170) -> Markup:
    total = sum(counts.values())
    if not total:
        return Markup('<p class="muted">No jobs yet.</p>')
    r, cx, cy, sw = size / 2 - 14, size / 2, size / 2, 22
    circ = 2 * math.pi * r
    out = [f'<div class="donut-wrap"><svg class="donut" viewBox="0 0 {size} {size}" role="img" aria-label="Job states">']
    off = 0.0
    for state, n in counts.items():
        frac = n / total
        out.append(f'<circle class="seg {STATE_CLASS.get(state, "c-mut")}" cx="{cx}" cy="{cy}" r="{r:.1f}" stroke-width="{sw}" fill="none" '
                   f'stroke-dasharray="{frac * circ:.2f} {circ - frac * circ:.2f}" stroke-dashoffset="{-off:.2f}" transform="rotate(-90 {cx} {cy})"><title>{escape(state)}: {n}</title></circle>')
        off += frac * circ
    out.append(f'<text class="bigt" x="{cx}" y="{cy + 2}" text-anchor="middle">{total}</text><text class="tick" x="{cx}" y="{cy + 18}" text-anchor="middle">jobs</text></svg><ul class="legend">')
    out += [f'<li><span class="sw {STATE_CLASS.get(s, "c-mut")}"></span>{escape(s)} <b>{n}</b></li>' for s, n in counts.items()]
    out.append("</ul></div>")
    return Markup("".join(out))


def pair_bars(predicted, actual, w: int = 420) -> Markup:
    if predicted is None or actual is None or max(predicted, actual) <= 0:
        return Markup("")
    m, bw = max(predicted, actual), w - 120
    out = [f'<svg class="chart" viewBox="0 0 {w} 84" role="img" aria-label="Predicted versus actual runtime">']
    for i, (lab, v, cls) in enumerate((("predicted", predicted, "c-brand"), ("actual", actual, "c-ok"))):
        y = 8 + i * 36
        out.append(f'<text class="tick" x="0" y="{y + 17}">{lab}</text><rect class="barr {cls}" x="70" y="{y}" width="{max(2, v / m * bw):.1f}" height="24" rx="6"/>'
                   f'<text class="tick" x="{70 + max(2, v / m * bw) + 6:.1f}" y="{y + 17}">{v:.4g} s</text>')
    out.append("</svg>")
    return Markup("".join(out))


def topology(master: str, workers: list[dict], w: int = 640) -> Markup:
    n = max(1, len(workers))
    cols = min(n, 6)
    h = 100 + (-(-n // cols)) * 78
    mx, gap = w / 2, w / cols
    out = [f'<svg class="chart topo" viewBox="0 0 {w} {h}" role="img" aria-label="Cluster topology">']
    for i, nd in enumerate(workers):
        x, y = gap * ((i % cols) + 0.5), 110 + (i // cols) * 78
        ok = nd.get("connected", False)
        out.append(f'<line class="link" x1="{mx:.0f}" y1="62" x2="{x:.0f}" y2="{y}"/>'
                   f'<rect class="node {"ok" if ok else "down"}" x="{x - 62:.0f}" y="{y}" width="124" height="52" rx="10"/>'
                   f'<text class="nodet" x="{x:.0f}" y="{y + 22}" text-anchor="middle">{escape(nd["name"])}</text>'
                   f'<text class="tick" x="{x:.0f}" y="{y + 40}" text-anchor="middle">{"connected" if ok else "NOT connected"} - {nd["cpus"]} CPU</text>')
    out.append(f'<rect class="node master" x="{mx - 80:.0f}" y="10" width="160" height="52" rx="10"/><text class="nodet" x="{mx:.0f}" y="32" text-anchor="middle">{escape(master or "master")}</text>'
               f'<text class="tick" x="{mx:.0f}" y="50" text-anchor="middle">controller + dashboard</text></svg>')
    return Markup("".join(out))
