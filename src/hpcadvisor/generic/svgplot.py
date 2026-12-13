"""Dependency-free SVG charts (inline in pages; presentation attributes only, so they work under a strict CSP)."""
from __future__ import annotations

import html
import math

W, H, L, R, T, B = 560, 320, 62, 14, 28, 46
BLUE, GREEN, RED, GREY = "#1b4f8a", "#1d7a46", "#b3261e", "#9aa7b4"


def _ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        return [10.0 ** k for k in range(a, b + 1)]
    step = 10 ** math.floor(math.log10((hi - lo) / 4 or 1))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= 6:
            step *= m
            break
    t, out = math.ceil(lo / step) * step, []
    while t <= hi + 1e-12:
        out.append(t)
        t += step
    return out


def _fmt(v: float) -> str:
    return f"{v:.3g}" if abs(v) < 1e4 else f"{v:.0e}"


def _frame(title, xlabel, ylabel, body, xt, yt, sx, sy) -> str:
    g = [f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="#fff" stroke="#dde3ea"/>']
    for v in xt:
        x = sx(v)
        g.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="#eef2f7"/>'
                 f'<text x="{x:.1f}" y="{H - B + 14}" font-size="10" text-anchor="middle" fill="#5b6b7a">{_fmt(v)}</text>')
    for v in yt:
        y = sy(v)
        g.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#eef2f7"/>'
                 f'<text x="{L - 5}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#5b6b7a">{_fmt(v)}</text>')
    g.append(body)
    g.append(f'<text x="{W / 2}" y="16" font-size="13" font-weight="bold" text-anchor="middle" fill="#1c2733">{html.escape(title)}</text>'
             f'<text x="{(L + W - R) / 2}" y="{H - 8}" font-size="11" text-anchor="middle" fill="#5b6b7a">{html.escape(xlabel)}</text>'
             f'<text x="14" y="{(T + H - B) / 2}" font-size="11" text-anchor="middle" fill="#5b6b7a" transform="rotate(-90 14 {(T + H - B) / 2})">{html.escape(ylabel)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg">' + "".join(g) + "</svg>"


def accuracy_scatter(pairs: list[list[float]], title="Predicted vs actual runtime (out-of-fold)") -> str:
    pts = [(a, p) for a, p in pairs if a > 0 and p > 0]
    if not pts:
        return ""
    lo = min(min(a, p) for a, p in pts) * 0.8
    hi = max(max(a, p) for a, p in pts) * 1.25
    sx = lambda v: L + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (W - L - R)  # noqa: E731
    sy = lambda v: H - B - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (H - T - B)  # noqa: E731
    body = [f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke="{GREY}" stroke-dasharray="4 3"/>']
    for a, p in pts:
        err = abs(p - a) / a * 100
        col = GREEN if err <= 10 else (BLUE if err <= 25 else RED)
        body.append(f'<circle cx="{sx(a):.1f}" cy="{sy(p):.1f}" r="3.2" fill="{col}" fill-opacity="0.75"><title>actual {a:.4g}s, predicted {p:.4g}s ({err:.1f}% error)</title></circle>')
    return _frame(title, "actual runtime (s)", "predicted runtime (s)", "".join(body), _ticks(lo, hi, True), _ticks(lo, hi, True), sx, sy)


def scaling_chart(curve: list[dict], best_workers: int | None = None, title="Predicted runtime vs cores") -> str:
    pts = [c for c in curve if c["runtime"] > 0]
    if not pts:
        return ""
    xs = [c["workers"] for c in pts]
    lo = min(c["lower"] for c in pts) * 0.8
    hi = max(c["upper"] for c in pts) * 1.25
    xlo, xhi = min(xs), max(xs)
    if xlo == xhi:
        xlo, xhi = xlo / 1.5, xhi * 1.5
    sx = lambda v: L + (math.log2(v) - math.log2(xlo)) / (math.log2(xhi) - math.log2(xlo)) * (W - L - R - 20) + 10  # noqa: E731
    sy = lambda v: H - B - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (H - T - B)  # noqa: E731
    body = []
    base = pts[0]
    ideal = " ".join(f"{sx(c['workers']):.1f},{sy(base['runtime'] * base['workers'] / c['workers']):.1f}" for c in pts
                     if lo <= base['runtime'] * base['workers'] / c['workers'] <= hi)
    if ideal:
        body.append(f'<polyline points="{ideal}" fill="none" stroke="{GREY}" stroke-dasharray="4 3"/>')
    poly = " ".join(f"{sx(c['workers']):.1f},{sy(c['runtime']):.1f}" for c in pts)
    body.append(f'<polyline points="{poly}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    for c in pts:
        x = sx(c["workers"])
        col = RED if c.get("excluded") else (GREEN if c["workers"] == best_workers else BLUE)
        body.append(f'<line x1="{x:.1f}" y1="{sy(c["lower"]):.1f}" x2="{x:.1f}" y2="{sy(c["upper"]):.1f}" stroke="{col}" stroke-width="2"/>'
                    f'<circle cx="{x:.1f}" cy="{sy(c["runtime"]):.1f}" r="4" fill="{col}"><title>{c["workers"]} cores: {c["runtime"]:.4g}s '
                    f'(90% interval {c["lower"]:.3g}-{c["upper"]:.3g}s), efficiency {c.get("efficiency", 0):.0%}</title></circle>')
    return _frame(title, "cores (log scale; green = recommended, red = excluded; dashed = ideal speed-up)", "runtime (s)",
                  "".join(body), xs, _ticks(lo, hi, True), sx, sy)


def bars(items: list[tuple[str, float]], title: str, unit: str = "") -> str:
    items = [(k, v) for k, v in items if v is not None][:12]
    if not items:
        return ""
    mx = max(v for _, v in items) or 1.0
    h = 26 * len(items) + 36
    g = [f'<text x="280" y="16" font-size="13" font-weight="bold" text-anchor="middle" fill="#1c2733">{html.escape(title)}</text>']
    for i, (k, v) in enumerate(items):
        y = 28 + i * 26
        w = (v / mx) * 320
        g.append(f'<text x="150" y="{y + 14}" font-size="11" text-anchor="end" fill="#1c2733">{html.escape(k[:24])}</text>'
                 f'<rect x="156" y="{y}" width="{w:.1f}" height="18" fill="{BLUE}"/>'
                 f'<text x="{160 + w:.1f}" y="{y + 13}" font-size="11" fill="#5b6b7a">{v:,.1f}{unit}</text>')
    return f'<svg viewBox="0 0 560 {h}" width="100%" xmlns="http://www.w3.org/2000/svg">' + "".join(g) + "</svg>"


def columns(items: list[tuple[str, float]], title: str, unit: str = "", color: str = GREEN) -> str:
    """Vertical bars over time (e.g. carbon per day). Items are (label, value); at most the last 31 are drawn."""
    items = [(k, float(v)) for k, v in items if v is not None][-31:]
    if not items:
        return ""
    mx = max(v for _, v in items) or 1.0
    n = len(items)
    pw, ph = W - L - R, H - T - B
    bw = max(3.0, min(40.0, pw / n * 0.7))
    g = [f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="#fff" stroke="#dde3ea"/>']
    for frac in (0.0, 0.5, 1.0):
        y = H - B - frac * ph
        g.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#eef2f7"/>'
                 f'<text x="{L - 5}" y="{y + 3:.1f}" font-size="10" text-anchor="end" fill="#5b6b7a">{_fmt(mx * frac)}</text>')
    step = max(1, math.ceil(n / 8))
    for i, (k, v) in enumerate(items):
        x = L + (i + 0.5) * pw / n
        h = (v / mx) * ph
        g.append(f'<rect x="{x - bw / 2:.1f}" y="{H - B - h:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{color}">'
                 f'<title>{html.escape(k)}: {v:,.3g}{html.escape(unit)}</title></rect>')
        if i % step == 0:
            g.append(f'<text x="{x:.1f}" y="{H - B + 14}" font-size="9" text-anchor="middle" fill="#5b6b7a">{html.escape(k[-5:])}</text>')
    g.append(f'<text x="{W / 2}" y="16" font-size="13" font-weight="bold" text-anchor="middle" fill="#1c2733">{html.escape(title)}</text>')
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}" '
            f'xmlns="http://www.w3.org/2000/svg">' + "".join(g) + "</svg>")
