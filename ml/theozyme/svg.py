"""Tiny SVG chart helpers for the report (no plotting library: the page must stand alone).

Charts are drawn to scale with one scale per axis; every mark carries a `data-tip`
attribute that the page's script turns into a hover tooltip. Colours are CSS custom
properties so both themes work.
"""

import html
import math


def esc(s):
    return html.escape(str(s), quote=True)


class Scale:
    def __init__(self, lo, hi, a, b, log=False):
        self.lo, self.hi, self.a, self.b, self.log = lo, hi, a, b, log

    def __call__(self, v):
        if self.log:
            v = math.log10(max(v, 1e-300))
            lo, hi = math.log10(self.lo), math.log10(self.hi)
        else:
            lo, hi = self.lo, self.hi
        return self.a + (v - lo) / (hi - lo) * (self.b - self.a)


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9 * step:
        out.append(round(t, 10))
        t += step
    return out


def log_ticks(lo, hi):
    return [10.0**e for e in range(math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9) + 1)]


def fmt_tick(v, log=False):
    if log:
        e = round(math.log10(v))
        if -2 <= e <= 3:
            return f"{v:g}"
        sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"10{sup}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


class Chart:
    """A plot area with margins; collects SVG elements."""

    def __init__(self, width=640, height=360, left=56, right=16, top=16, bottom=44, label=""):
        self.w, self.h = width, height
        self.l, self.r, self.t, self.b = left, right, top, bottom
        self.parts = []
        self.label = label

    @property
    def x0(self):
        return self.l

    @property
    def x1(self):
        return self.w - self.r

    @property
    def y0(self):
        return self.h - self.b

    @property
    def y1(self):
        return self.t

    def xscale(self, lo, hi, log=False):
        return Scale(lo, hi, self.x0, self.x1, log)

    def yscale(self, lo, hi, log=False):
        return Scale(lo, hi, self.y0, self.y1, log)

    def add(self, s):
        self.parts.append(s)

    def grid_x(self, sx, ticks, log=False, title=None):
        for t in ticks:
            x = sx(t)
            self.add(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{self.y1}" y2="{self.y0}" class="grid"/>')
            self.add(f'<text x="{x:.1f}" y="{self.y0 + 16}" class="tick" text-anchor="middle">{esc(fmt_tick(t, log))}</text>')
        if title:
            self.add(f'<text x="{(self.x0 + self.x1) / 2:.1f}" y="{self.h - 6}" class="axis-title" '
                     f'text-anchor="middle">{esc(title)}</text>')

    def grid_y(self, sy, ticks, log=False, title=None):
        for t in ticks:
            y = sy(t)
            self.add(f'<line x1="{self.x0}" x2="{self.x1}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
            self.add(f'<text x="{self.x0 - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{esc(fmt_tick(t, log))}</text>')
        if title:
            self.add(f'<text transform="translate(14,{(self.y0 + self.y1) / 2:.1f}) rotate(-90)" '
                     f'class="axis-title" text-anchor="middle">{esc(title)}</text>')

    def baseline(self, y=None):
        y = self.y0 if y is None else y
        self.add(f'<line x1="{self.x0}" x2="{self.x1}" y1="{y:.1f}" y2="{y:.1f}" class="axis"/>')

    def dot(self, x, y, cls, tip, r=4.5):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="dot {cls}" data-tip="{esc(tip)}"/>')

    def line(self, pts, cls):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        self.add(f'<path d="{d}" class="ln {cls}"/>')

    def text(self, x, y, s, cls="label", anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>')

    def svg(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{esc(self.label)}" '
                f'preserveAspectRatio="xMidYMid meet">' + "".join(self.parts) + "</svg>")
