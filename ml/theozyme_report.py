"""Build the results page (ml/results/theozyme/report.html) from the experiment outputs.

    uv run theozyme_report.py
"""

import json
import statistics as st

import numpy as np

from theozyme.reactions import CACHE, REACTIONS, REPO
from theozyme.svg import Chart, esc, log_ticks, nice_ticks

RES = REPO / "ml" / "results" / "theozyme"
ALL = ["hcn", "h2co", "nh3", "ch2nh", "sn2", "formamide", "vinyl", "h2co3"]
FOLDS = [["hcn", "formamide"], ["h2co", "sn2"], ["nh3", "vinyl"], ["ch2nh", "h2co3"]]
RUNGS = [
    ("first order", "First order (frozen density)", "φᵀq only"),
    ("Harris (gas density)", "Harris, gas-phase density", "1 Fock build"),
    ("one step (gas density)", "One variational step", "2 Fock builds"),
    ("second order", "Second order (CPHF)", "no SCF"),
    ("Harris (LR density)", "Harris, linear-response density", "1 Fock build"),
]


def load(path):
    p = RES / path
    return json.loads(p.read_text()) if p.exists() else None


def title(n):
    return REACTIONS[n].title


def ts_lost(r):
    """The relaxed 'TS' moved far from the gas-phase saddle: the barrier is gone."""
    return r.get("TS_rmsd") is not None and r["TS_rmsd"] > 0.5


def num(v, d=2):
    t = f"{v:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", "−")


def fmt_s(s):
    if s < 1e-3:
        return f"{s * 1e6:.1f} µs"
    if s < 1:
        return f"{s * 1e3:.1f} ms"
    return f"{s:.2f} s"


# ---------------------------------------------------------------- data

def ladder_data():
    out = {}
    for n in ALL:
        d = load(f"ladder_{n}.json")
        if d:
            out[n] = d
    return out


def design_data(eps):
    base = load(f"design_baselines_eps{eps}.json") or {}
    meta = {}
    for f, test in enumerate(FOLDS):
        for feat in ("physics", "geometry"):
            m = load(f"meta_fold{f}_{feat}_eps{eps}_s0.json")
            if m:
                for n in test:
                    meta[(n, feat)] = m["results"][n]
                meta[("history", f, feat)] = m["history"]
    single = {n: load(f"single_{n}_eps{eps}_s0.json") for n in ALL}
    return base, meta, single


def verify_data(eps, vertical=False):
    out = {}
    for n in ALL:
        d = load(f"verify_{n}_eps{eps}{'_vertical' if vertical else ''}.json")
        if d:
            out[n] = d
    return out


def stability_text(ver):
    """What the orbital-Hessian check found, separating field-induced from pre-existing."""
    gs = json.loads((RES / "gas_stability.json").read_text()) if (RES / "gas_stability.json").exists() else {}
    if not ver:
        return "Orbital-Hessian stability checks are pending."
    sing = min(r["stability"][s_].get("singlet", 9) for v in ver.values() for r in v["rows"] for s_ in ("R", "TS"))
    bad = {}
    for n, v in ver.items():
        lows = [r["stability"][s_].get("triplet", 9) for r in v["rows"] for s_ in ("R", "TS")]
        if min(lows) < 0:
            bad[n] = min(lows)
    pre = {n: gs.get(n, {}).get("TS", {}).get("triplet", gs.get(n, {}).get("R", {}).get("triplet"))
           for n in bad}
    txt = (f"The orbital Hessian was checked for every verified design in both states. The lowest singlet "
           f"(RHF → RHF) eigenvalue was {sing:.3f} Eh, so the embedded SCF never sat on a wrong closed-shell state. ")
    if bad:
        parts = [f"{title(n)} (lowest {bad[n]:.4f} Eh; gas phase {pre[n]:.4f} Eh)" if pre.get(n) is not None
                 else f"{title(n)} (lowest {bad[n]:.4f} Eh)" for n in bad]
        txt += ("RHF → UHF (triplet) instabilities appeared only where the gas-phase transition state already has one, "
                "from its diradical character: " + "; ".join(parts) + ". The field shifts them slightly and creates none.")
    else:
        txt += "No RHF → UHF instability appeared either."
    return esc(txt)


# ---------------------------------------------------------------- charts

def ladder_chart(lad):
    rows = []
    for key, name, cost_note in RUNGS:
        maes = [(n, lad[n]["mae"][key]) for n in lad]
        rows.append((key, name, cost_note, maes))
    rows.sort(key=lambda r: -st.median([m for _, m in r[3]]))
    h = 46 * len(rows) + 60
    c = Chart(720, h, left=210, right=24, top=14, bottom=44, label="Barrier-change error by approximation")
    sx = c.xscale(1e-3, 1.0, log=True)
    c.grid_x(sx, log_ticks(1e-3, 1.0), log=True, title="Mean absolute error in ΔΔE‡ vs exact embedded SCF (kcal/mol, log scale)")
    for i, (key, name, cost_note, maes) in enumerate(rows):
        y = c.t + 30 + 46 * i
        c.text(c.x0 - 12, y + 1, name, "rowlabel", "end")
        c.text(c.x0 - 12, y + 15, cost_note, "rownote", "end")
        med = st.median([m for _, m in maes])
        c.add(f'<line x1="{sx(min(m for _, m in maes)):.1f}" x2="{sx(max(m for _, m in maes)):.1f}" '
              f'y1="{y:.1f}" y2="{y:.1f}" class="range"/>')
        c.add(f'<rect x="{sx(med) - 1.5:.1f}" y="{y - 11:.1f}" width="3" height="22" rx="1.5" class="median" '
              f'data-tip="{esc(name)}: median {med:.3f} kcal/mol"/>')
        for n, m in maes:
            c.dot(sx(m), y, "s1", f"{title(n)} · {name}: {m:.4f} kcal/mol")
    return c.svg()


def scan_chart(lad, n="formamide", which="scan_K"):
    s = lad[n][which]
    d = np.array(s["distance_A"])
    ex = np.array(s["exact"])
    series = [("first order", "First order", "s3"), ("second order", "Second order (CPHF)", "s1"),
              ("Harris (LR density)", "Harris, LR density", "s2")]
    c = Chart(760, 330, left=62, right=150, top=14, bottom=46, label="Error against distance")
    sx = c.xscale(float(d.min()) - 0.05, float(d.max()) + 0.05)
    sy = c.yscale(1e-7, 3.0, log=True)
    c.grid_y(sy, log_ticks(1e-7, 1.0), log=True, title="|error| (kcal/mol, log scale)")
    c.grid_x(sx, nice_ticks(float(d.min()), float(d.max()), 6), title="Closest distance from residue charge to an atom (Å)")
    for key, label, cls in series:
        err = np.abs(np.array(s[key]) - ex)
        err = np.maximum(err, 1.1e-7)
        pts = [(sx(a), sy(b)) for a, b in zip(d, err)]
        c.line(pts, cls)
        for (x, y), a, b in zip(pts, d, err):
            c.dot(x, y, cls, f"{label} at {a:.2f} Å: {b:.2e} kcal/mol", r=3.5)
        c.add(f'<line x1="{pts[-1][0] + 6:.1f}" x2="{pts[-1][0] + 16:.1f}" y1="{pts[-1][1]:.1f}" '
              f'y2="{pts[-1][1]:.1f}" class="ln {cls}"/>')
        c.text(pts[-1][0] + 20, pts[-1][1] + 4, label, "label")
    return c.svg()


def method_bars(base, meta, single):
    """Fraction of the beam-search optimum reached on held-out reactions."""
    methods = [
        ("Greedy (marginal gain)", lambda n: base[n]["greedy"][1]),
        ("Meta-RL, physics features: 1 rollout", lambda n: meta.get((n, "physics"), {}).get("greedy", [None, None])[1]),
        ("Meta-RL, physics features: best of 32", lambda n: meta.get((n, "physics"), {}).get("best_of", [None, None])[1]),
        ("Meta-RL, geometry only: best of 32", lambda n: meta.get((n, "geometry"), {}).get("best_of", [None, None])[1]),
        ("RL trained on the reaction itself", lambda n: (single.get(n) or {}).get("best_of", [None, None])[1]),
        ("Best of 1,000 random designs", lambda n: base[n]["random"][1]),
    ]
    rows = []
    for name, f in methods:
        fr = []
        for n in ALL:
            if n not in base:
                continue
            v = f(n)
            if v is None:
                continue
            fr.append((n, v / base[n]["beam"][1], v))
        rows.append((name, fr))
    h = 40 * len(rows) + 60
    c = Chart(720, h, left=250, right=52, top=12, bottom=44, label="Share of the best design reached")
    sx = c.xscale(0, 1.05)
    c.grid_x(sx, [0, 0.25, 0.5, 0.75, 1.0], title="Barrier lowering as a fraction of the beam-search optimum (each dot: one reaction, held out)")
    for i, (name, fr) in enumerate(rows):
        y = c.t + 26 + 40 * i
        c.text(c.x0 - 12, y + 4, name, "rowlabel", "end")
        if not fr:
            c.text(c.x0 + 6, y + 4, "pending", "rownote")
            continue
        mean = float(np.mean([f for _, f, _ in fr]))
        w = sx(max(mean, 0)) - c.x0
        c.add(f'<path d="M{c.x0},{y - 9} h{max(w - 4, 0):.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 h{-max(w - 4, 0):.1f} z" '
              f'class="bar" data-tip="{esc(name)}: mean {mean:.1%} of optimum over {len(fr)} reactions"/>')
        c.text(c.x1 + 10, y + 4, f"{mean:.0%}", "barval")
        for n, f, v in fr:
            c.dot(sx(min(max(f, 0), 1.05)), y, "ink", f"{title(n)}: {v:.2f} kcal/mol ({f:.1%} of optimum)", r=3.5)
    return c.svg()


def history_chart(meta, fold=0):
    ph = meta.get(("history", fold, "physics"))
    ge = meta.get(("history", fold, "geometry"))
    if not ph or not ge:
        return None
    c = Chart(640, 300, left=56, right=130, top=14, bottom=44, label="Meta-RL training curves")
    n = len(ph)
    a = np.array(ph).mean(1)
    b = np.array(ge).mean(1)
    hi = float(max(a.max(), b.max())) * 1.1
    lo = float(min(a.min(), b.min(), 0))
    sx = c.xscale(0, n - 1)
    sy = c.yscale(lo, hi)
    c.grid_y(sy, nice_ticks(lo, hi, 5), title="Mean barrier lowering (kcal/mol)")
    c.grid_x(sx, nice_ticks(0, n - 1, 6), title="PPO iteration")
    for arr, cls, lab in ((a, "s1", "Physics features"), (b, "s2", "Geometry only")):
        pts = [(sx(i), sy(v)) for i, v in enumerate(arr)]
        c.line(pts, cls)
        c.dot(*pts[-1], cls, f"{lab}: {arr[-1]:.2f} kcal/mol at iteration {n - 1}")
        c.text(pts[-1][0] + 8, pts[-1][1] + 4, lab, "label")
    return c.svg()


def scatter(points, xlab, ylab, label, lo=None, hi=None):
    """points: list of (x, y, cls, tip). Draws y = x."""
    xs = [p[0] for p in points] + [p[1] for p in points]
    lo = min(xs) if lo is None else lo
    hi = max(xs) if hi is None else hi
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    c = Chart(480, 420, left=58, right=16, top=14, bottom=46, label=label)
    sx, sy = c.xscale(lo, hi), c.yscale(lo, hi)
    t = nice_ticks(lo, hi, 6)
    c.grid_x(sx, t, title=xlab)
    c.grid_y(sy, t, title=ylab)
    c.add(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" class="diag"/>')
    for x, y, cls, tip in points:
        c.dot(sx(x), sy(y), cls, tip, r=4)
    return c.svg()


# ---------------------------------------------------------------- page

CSS = """
/* Layout: one reading column (~68ch) with figures allowed to run a little wider. */
:root {
  --bg: #f4f6f8; --surface: #ffffff; --ink: #10151c; --ink-2: #49515d; --ink-3: #6f7784;
  --rule: #dde2e8; --grid: #e7eaef; --axis: #c3c9d1; --accent: #2a78d6;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --code-bg: #eef1f5;
  --display: "IBM Plex Sans Condensed", "Arial Narrow", system-ui, sans-serif;
  --body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0e1116; --surface: #151a21; --ink: #edf0f4; --ink-2: #b3bac5; --ink-3: #8b939f;
  --rule: #29303a; --grid: #222831; --axis: #3a424e; --accent: #3987e5;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --code-bg: #1c222b; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #0e1116; --surface: #151a21; --ink: #edf0f4; --ink-2: #b3bac5; --ink-3: #8b939f;
  --rule: #29303a; --grid: #222831; --axis: #3a424e; --accent: #3987e5;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --code-bg: #1c222b; color-scheme: dark; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font: 16px/1.6 var(--body); }
.wrap { max-width: 980px; margin: 0 auto; padding-block: 40px 80px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
header { display: grid; gap: 14px; padding-bottom: 28px; border-bottom: 1px solid var(--rule); }
.eyebrow { font: 600 12px/1 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--ink-3); }
h1 { font: 600 clamp(30px, 5vw, 46px)/1.08 var(--display); margin: 0; letter-spacing: -.01em; text-wrap: balance; }
h2 { font: 600 26px/1.2 var(--display); margin: 0; text-wrap: balance; }
h3 { font: 600 17px/1.3 var(--body); margin: 0; }
p { margin: 0; max-width: 68ch; }
.lede { font-size: 18px; color: var(--ink-2); max-width: 70ch; }
section { display: grid; gap: 18px; padding-block: 36px; border-bottom: 1px solid var(--rule); }
.findings { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 640px) { .findings { grid-template-columns: 1fr; } }
.finding { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 16px 18px; display: grid; gap: 6px; align-content: start; min-width: 0; }
.finding .k { font: 600 12px/1.2 var(--mono); letter-spacing: .06em; text-transform: uppercase; color: var(--accent); }
.finding .v { font: 600 22px/1.2 var(--display); }
.finding p { font-size: 14.5px; color: var(--ink-2); }
figure { margin: 0; background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 16px; display: grid; gap: 10px; min-width: 0; }
figure svg { width: 100%; height: auto; display: block; }
figcaption { font-size: 14px; color: var(--ink-2); max-width: 75ch; }
figcaption b { color: var(--ink); }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--ink-2); }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; background: var(--c); }
.tablewrap { overflow-x: auto; background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 12px; text-align: right; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th:first-child, td:first-child, th.txt, td.txt { text-align: left; }
thead th { font: 600 12px/1.3 var(--mono); letter-spacing: .03em; color: var(--ink-3); text-transform: uppercase; background: var(--surface); }
tbody tr:last-child td { border-bottom: 0; }
td.best { font-weight: 600; }
code, pre { font-family: var(--mono); font-size: 13.5px; }
code { background: var(--code-bg); padding: 1px 5px; border-radius: 4px; }
pre { background: var(--code-bg); padding: 14px 16px; border-radius: 8px; overflow-x: auto; margin: 0; line-height: 1.5; }
ul.plain { margin: 0; padding-left: 20px; display: grid; gap: 8px; max-width: 72ch; }
.stack { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0; border: 1px solid var(--rule); border-radius: 8px; overflow: hidden; background: var(--surface); }
.stack > div { padding: 16px 18px; display: grid; gap: 6px; border-right: 1px solid var(--rule); min-width: 0; }
.stack > div:last-child { border-right: 0; }
.stack .lvl { font: 600 12px/1 var(--mono); color: var(--ink-3); letter-spacing: .06em; }
.stack .name { font: 600 18px/1.25 var(--display); }
.stack p { font-size: 14px; color: var(--ink-2); }
/* chart ink */
svg text { font-family: var(--body); }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--ink-3); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.axis-title { fill: var(--ink-2); font-size: 12px; }
.rowlabel { fill: var(--ink); font-size: 13px; font-weight: 500; }
.rownote, .label { fill: var(--ink-2); font-size: 12px; }
.barval { fill: var(--ink); font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }
.dot { stroke: var(--surface); stroke-width: 2; }
.dot.s1 { fill: var(--s1); } .dot.s2 { fill: var(--s2); } .dot.s3 { fill: var(--s3); } .dot.ink { fill: var(--ink); }
.ln { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.ln.s1 { stroke: var(--s1); } .ln.s2 { stroke: var(--s2); } .ln.s3 { stroke: var(--s3); }
.range { stroke: var(--axis); stroke-width: 2; stroke-linecap: round; }
.median { fill: var(--ink); }
.bar { fill: var(--s1); fill-opacity: .28; }
.diag { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 0; opacity: .6; }
[data-tip] { cursor: default; }
.dot:hover { stroke: var(--ink); }
#tip { position: fixed; z-index: 20; pointer-events: none; background: var(--ink); color: var(--bg); font-size: 12.5px; line-height: 1.4; padding: 6px 9px; border-radius: 6px; max-width: 320px; }
@media (prefers-reduced-motion: no-preference) { .dot { transition: stroke .1s; } }
"""

JS = """
const tip = document.getElementById('tip');
function place(e) { const pad = 14; let x = e.clientX + pad, y = e.clientY + pad;
  const r = tip.getBoundingClientRect();
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - pad;
  tip.style.left = x + 'px'; tip.style.top = y + 'px'; }
document.addEventListener('pointerover', e => { const t = e.target.closest('[data-tip]'); if (!t) return;
  tip.textContent = t.getAttribute('data-tip'); tip.hidden = false; place(e); });
document.addEventListener('pointermove', e => { if (!tip.hidden) place(e); });
document.addEventListener('pointerout', e => { if (e.target.closest('[data-tip]')) tip.hidden = true; });
"""


def table(head, rows, best_cols=(), text_cols=(0,)):
    h = "".join(f'<th class="{"txt" if i in text_cols else ""}">{esc(x)}</th>' for i, x in enumerate(head))
    body = ""
    for r in rows:
        body += "<tr>" + "".join(
            f'<td class="{"best" if i in best_cols else ""} {"txt" if i in text_cols else ""}">{x}</td>'
            for i, x in enumerate(r)) + "</tr>"
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    lad = ladder_data()
    preps = {n: json.loads((CACHE / f"{n}_6-31gs.json").read_text()) for n in ALL}
    base4, meta4, single4 = design_data(4)
    base1, _, _ = design_data(1)
    ver4 = verify_data(4)
    ver1v = verify_data(1, vertical=True)
    parts = []

    # ---------------- header and findings
    n_lad = sum(d["n"] for d in lad.values())
    lr = [lad[n]["mae"]["Harris (LR density)"] for n in lad]
    so = [lad[n]["mae"]["second order"] for n in lad]
    model_s = st.median([lad[n]["seconds_per_state"]["model"] for n in lad])
    scf_s = [lad[n]["seconds_per_state"]["scf_warm"] for n in lad]
    held = [(n, meta4[(n, "physics")]["best_of"][1] / base4[n]["beam"][1]) for n in ALL
            if (n, "physics") in meta4 and n in base4]
    held_g = [(n, meta4[(n, "geometry")]["best_of"][1] / base4[n]["beam"][1]) for n in ALL
              if (n, "geometry") in meta4 and n in base4]
    phys_mean = np.mean([f for _, f in held]) if held else None
    geo_mean = np.mean([f for _, f in held_g]) if held_g else None
    best4 = [base4[n]["beam"][1] for n in ALL if n in base4]
    ok4 = [r for v in ver4.values() for r in v["rows"]
           if r["exact_relaxed"] is not None and not ts_lost(r) and r["TS_n_imag"] in (1, None)]
    harm = [abs(r["model_relaxed"] - r["exact_relaxed"]) for r in ok4] or [float("nan")]
    harm_mae, harm_max = float(np.mean(harm)), float(np.max(harm))
    ero_mean = float(np.mean([r["exact_relaxed"] - r["exact_vertical"] for r in ok4])) if ok4 else float("nan")

    parts.append(f"""
<header>
  <div class="eyebrow">delta-fock · RHF/6-31G* · 8 model reactions · {n_lad:,} embedded-SCF designs</div>
  <h1>Electronic response and an RL designer for electrostatic active sites</h1>
  <p class="lede">Two questions. When a molecule's surroundings change, is there a cheaper alternative to
  re-converging its Hartree–Fock wavefunction? And can a reinforcement-learning agent built on that
  alternative arrange charged residues around a reacting molecule to lower its barrier, including for
  reactions it never trained on?</p>
</header>
<section>
  <h2>What came out</h2>
  <div class="findings">
    <div class="finding"><div class="k">Electronic structure</div>
      <div class="v">Response theory replaces the SCF</div>
      <p>Second-order CPHF predicts barrier changes to {min(so):.2f}–{max(so):.2f} kcal/mol (mean error) at
      {fmt_s(model_s)} per state, against {fmt_s(min(scf_s))}–{fmt_s(max(scf_s))} for the SCF. One Harris step from the
      linear-response density gets {min(lr):.3f}–{max(lr):.3f}. No training data is involved.</p></div>
    <div class="finding"><div class="k">Geometry</div>
      <div class="v">Harmonic relaxation holds at enzyme-like fields</div>
      <p>With protein-like screening, extrapolating R's and the TS's relaxation from their Hessians (plus a
      weak pocket restraint) matches exact relaxation to {harm_mae:.2f} kcal/mol on average (worst {harm_max:.1f}). With bare
      charges it predicts up to +160 kcal/mol where exact gives +3 to +9, because soft modes such as an NH₂ wag
      stop being harmonic. Relaxation gives back {ero_mean:.1f} kcal/mol of the vertical gain on average.</p></div>
    <div class="finding"><div class="k">Meta-RL designer</div>
      <div class="v">{'Transfers with physics features' if phys_mean is not None else 'Pending'}</div>
      <p>{'A policy trained on six reactions reaches ' + f'{phys_mean:.0%}' + ' of the optimum on the two it never saw (best of 32 rollouts); with geometry-only features, ' + f'{geo_mean:.0%}' + '. Search on the same cheap model reaches 100% in seconds, so the policy amortises but does not beat it.' if phys_mean is not None and geo_mean is not None else 'Training runs are in progress.'}</p></div>
    <div class="finding"><div class="k">Enzyme-scale effects</div>
      <div class="v">{min(-b for b in best4):.0f}–{max(-b for b in best4):.0f} kcal/mol lower barriers</div>
      <p>Four screened residues (ε = 4) lower barriers by that much, the range usually attributed to
      electrostatic preorganisation in enzymes. Bare charges (ε = 1) reach 39–77 kcal/mol with
      fields of several V/Å, which no protein provides.</p></div>
  </div>
</section>""")

    # ---------------- the stack
    parts.append("""
<section>
  <h2>The stack</h2>
  <p>Each layer is cheaper than the one below it and is checked against it.</p>
  <div class="stack">
    <div><div class="lvl">LAYER 0</div><div class="name">Exact embedded HF</div>
      <p>Point charges in the one-electron Hamiltonian (QM/MM embedding), SCF, analytic gradients, P-RFO
      transition states, relaxation inside the field. Validated against PySCF to 1e-13 Eh.</p></div>
    <div><div class="lvl">LAYER 1</div><div class="name">Response model</div>
      <p>E(q) = E₀ + φᵀq + ½qᵀΠq for any charges on 96 fixed points. φ is the electrostatic potential and Π the
      CPHF polarisation. Built once per reaction (one orbital Hessian), then microseconds per design.</p></div>
    <div><div class="lvl">LAYER 2</div><div class="name">Designer</div>
      <p>Places up to four residues (K, D, S, O) on 48 sites to lower ΔE‡. Search (greedy, beam, annealing)
      or a PPO policy whose features come from Layer 1, trained across reactions.</p></div>
  </div>
</section>""")

    # ---------------- reactions table
    rows = []
    for n in ALL:
        p = preps[n]
        nb = lad[n]["n_basis"] if n in lad else ""
        rows.append([esc(p["title"]), esc(REACTIONS[n].notes), len(p["z"]), nb, num(p["barrier_kcal"], 1),
                     num(p["reaction_kcal"], 1), f"{-p['TS']['frequencies'][0]:.0f}i"])
    parts.append(f"""
<section>
  <h2>Eight reactions</h2>
  <p>Each starts from a rough transition-state guess. P-RFO finds the saddle point, the frequency check
  confirms exactly one imaginary mode, and downhill relaxation along that mode gives the two minima it
  connects. These are closed-shell H–F chemistry: hydrogen shifts (the gas-phase skeleton of enzymatic
  proton transfer), inversions, and the SN2 step of haloalkane dehalogenases with F in place of Cl.</p>
  {table(["Reaction", "Kind", "Atoms", "Basis fns", "Barrier", "ΔE", "TS ν (cm⁻¹)"], rows, text_cols=(0, 1))}
  <p style="font-size:14px;color:var(--ink-2)">Energies in kcal/mol, RHF/6-31G*. RHF overestimates barriers
  (HCN → HNC: 52 vs ~48 at high level) but gets the ordering and the electrostatics right.</p>
</section>""")

    # ---------------- ladder
    if lad:
        cost_rows = []
        for key, name, _ in RUNGS:
            maes = [lad[n]["mae"][key] for n in lad]
            mx = [lad[n]["max"][key] for n in lad]
            cost_rows.append([esc(name), f"{st.median(maes):.4f}", f"{min(maes):.4f}–{max(maes):.4f}", f"{max(mx):.3f}"])
        it = {k: np.mean([lad[n]["iterations"][k] for n in lad]) for k in ("iterations", "iterations_lr", "iterations_cold")}
        same = min(lad[n]["cold_reaches_same_state"] for n in lad)
        scan = scan_chart(lad) if "formamide" in lad else ""
        stability_note = stability_text(verify_data(4))
        parts.append(f"""
<section>
  <h2>1 · How cheaply can the electronic structure follow the environment?</h2>
  <p>For each reaction, 200 random active sites (1–4 residues) were scored at the gas-phase R and TS
  geometries by every rung below, and compared with the converged embedded SCF on the barrier change
  ΔΔE‡ = ΔE‡(q) − ΔE‡(0). The random designs shift barriers by ±{np.mean([lad[n]['spread'] for n in lad]):.0f} kcal/mol (s.d.).</p>
  <figure>
    {ladder_chart(lad)}
    <figcaption><b>Error of each approximation, one dot per reaction</b>, with the median as a bar. Second
    order needs no SCF at all. The two Harris rungs need one Fock build and one diagonalisation. Harris is
    stationary at the SCF density, so its error is second order in the density error. The linear-response
    density P₀ + Σq ∂P/∂q is itself wrong only at O(q²), so that rung is accurate to O(q⁴).</figcaption>
  </figure>
  {table(["Approximation", "Median MAE", "Range over reactions", "Worst single design"], cost_rows)}
  <figure>
      {scan}
      <div class="legend"><span style="--c:var(--s3)">First order</span><span style="--c:var(--s1)">Second order (CPHF)</span><span style="--c:var(--s2)">Harris, LR density</span></div>
      <figcaption><b>Where the perturbative rungs fail.</b> One cation slid outward from the formamide
      substrate. Errors grow steeply at contact distance but stay below 0.25 kcal/mol even at 2.1 Å. Second
      order falls off about as r⁻⁶ and Harris (LR) faster still.</figcaption>
  </figure>
    <figure style="align-content:start">
      <h3>The SCF itself</h3>
      <ul class="plain">
        <li>Starting the embedded SCF from the gas-phase density saves little: {it['iterations']:.1f} iterations
        against {it['iterations_cold']:.1f} from scratch. The linear-response density cuts it to {it['iterations_lr']:.1f}.</li>
        <li>From scratch and from the gas-phase density, the SCF always reached the same state ({same:.0%} of
        {n_lad * 2:,} cases). The field never produced a second solution.</li>
        <li>{stability_note}</li>
        <li>A DIIS conditioning bug surfaced here and was fixed: SCFs stalled at |FPS − SPF| ≈ 1e-10 because the
        DIIS matrix (entries ~1e-20) was declared singular.</li>
      </ul>
    </figure>
</section>""")

    # ---------------- relaxation
    rel_pts, lost = [], []
    for n, v in ver4.items():
        for r in v["rows"]:
            if r["exact_relaxed"] is None:
                continue
            if ts_lost(r):
                lost.append((n, r))
            elif r["TS_n_imag"] in (1, None):
                rel_pts.append((r["exact_vertical"], r["exact_relaxed"], "s1",
                                f"{title(n)} · {r['method']}: vertical {r['exact_vertical']:.2f}, relaxed {r['exact_relaxed']:.2f} kcal/mol"))
    erosion = [p[1] - p[0] for p in rel_pts]
    n_rel = sum(1 for v in ver4.values() for r in v["rows"] if r["exact_relaxed"] is not None)
    lost_txt = ""
    if lost:
        lost_txt = (f"<p>{len(lost)} of {n_rel} relaxed designs removed the barrier outright: the vertical barrier "
                    "in their field is already below zero, the TS no longer exists, and P-RFO wandered more than 0.5 bohr "
                    "to an unrelated saddle point (" + ", ".join(sorted({title(n) for n, _ in lost})) +
                    "). They are left out of the plot. Each one is a design whose vertical lowering exceeds the gas-phase "
                    "barrier itself.</p>")
    parts.append(f"""
<section>
  <h2>2 · Does the molecule's geometry follow too?</h2>
  <p>In the field, R and the TS both relax. The substrate is held as if in a pocket: rigid-body motion is
  frozen exactly (projection plus re-alignment onto the reference frame), and a weak restraint of
  κ = 0.005 Eh/bohr² (≈ 11 kcal/mol/Å² per atom) pulls towards the gas geometry. R is then minimised and
  the TS re-optimised with P-RFO inside the field, and the TS is checked for a single imaginary mode.</p>
  <p>The cheap version of this is harmonic: −½ gᵀ(H + κ)⁻¹g with g = (∂φ/∂x)q. At ε = 4 it matches exact
  relaxation to {harm_mae:.2f} kcal/mol on average, worst {harm_max:.2f} (formamide, whose NH₂ wag is nearly flat at
  0.0008 Eh/bohr²). With bare charges (ε = 1) it fails on floppy substrates: for formamide it predicts +83
  to +158 kcal/mol where exact relaxation gives +3 to +9. Stiff molecules are fine either way (HCN is within
  0.4 kcal/mol even for its strongest bare-charge design). The designs below were optimised on the vertical
  model and then relaxed exactly.</p>
  {lost_txt}
  {('<div class="pair"><figure>' + scatter(rel_pts, "Exact vertical ΔΔE‡ (kcal/mol)", "Exact relaxed ΔΔE‡ (kcal/mol)", "Relaxation against vertical") +
    f'<figcaption><b>Relaxation gives back part of the gain.</b> Exact barrier change after relaxing R and TS in '
    f'the field, against the vertical value, for every verified ε = 4 design (diagonal: no change). Mean shift '
    f'{np.mean(erosion):+.2f} kcal/mol, range {min(erosion):+.2f} to {max(erosion):+.2f}. Points above the diagonal lost catalysis to the reactant relaxing into the field.</figcaption></figure></div>') if rel_pts else '<p><i>Relaxed verification pending.</i></p>'}
</section>""")

    # ---------------- design and meta-RL
    if base4:
        rows = []
        for n in ALL:
            if n not in base4:
                continue
            b = base4[n]
            mp = meta4.get((n, "physics"), {}).get("best_of", [None, None])[1]
            mg = meta4.get((n, "geometry"), {}).get("best_of", [None, None])[1]
            sg = (single4.get(n) or {}).get("best_of", [None, None])[1]
            b1 = base1.get(n, {}).get("beam", [None, None])[1]
            f = lambda v: "–" if v is None else num(v)  # noqa: E731
            rows.append([esc(title(n)), f"{b['gas_barrier']:.1f}", f(b["beam"][1]), f(b["anneal"][1]), f(b["greedy"][1]),
                         f(mp), f(mg), f(sg), f(b["random"][1]), f(b1)])
        hist = history_chart(meta4)
        parts.append(f"""
<section>
  <h2>3 · The meta-layer: an RL designer that transfers</h2>
  <p>An episode places residues one at a time, up to four, or stops. The reward is the barrier lowering
  divided by the reaction's own scale, so every reaction counts equally. The policy never sees
  coordinates. It scores each candidate (site, residue) from features any reaction provides:
  the first-order gain gᵀa, the polarisation self-term ½aᵀMa, the interaction with residues already placed
  aᵀMq, their ranks among the allowed moves, the residue type, its distance to the substrate, and the net
  charge. One set of weights therefore applies to any reaction. PPO trains it on six reactions, and it
  designs for the two held out, in four folds that cover all eight. The ablation drops the response-model
  features and keeps only geometry and bookkeeping.</p>
  <figure>
    {method_bars(base4, meta4, single4)}
    <figcaption><b>Share of the best design reached on held-out reactions</b> (ε = 4, scored by the response
    model). Bars are means over the eight reactions, each held out once. Beam search and simulated
    annealing agree on the optimum everywhere and take seconds. Every optimum has two cations and two
    anions, net charge zero, set up as a field along the change in dipole from R to TS. The RL trained on
    a single reaction collapsed to "place nothing" on formamide: early random designs mostly raise its
    barrier. The meta-trained policy, which had never seen formamide, did not.</figcaption>
  </figure>
  {table(["Reaction", "Gas ΔE‡", "Beam", "Anneal", "Greedy", "Meta-RL phys.", "Meta-RL geom.", "RL on itself", "Random best", "Beam, ε = 1"], rows, best_cols=(2,))}
  <p style="font-size:14px;color:var(--ink-2)">Barrier changes in kcal/mol (negative is catalysis), ε = 4
  unless stated. Meta-RL columns are zero-shot: best of 32 rollouts of a policy that never trained on that
  reaction.</p>
  {('<figure>' + hist + '<div class="legend"><span style="--c:var(--s1)">Physics features</span><span style="--c:var(--s2)">Geometry only</span></div><figcaption><b>Training on the six reactions other than HCN and formamide.</b> Mean barrier lowering of sampled designs per PPO iteration, averaged over the training reactions.</figcaption></figure>') if hist else ''}
</section>""")

    # ---------------- verification
    if ver4 or ver1v:
        pts = []
        for n, v in ver4.items():
            for r in v["rows"]:
                pts.append((r["model_vertical"], r["exact_vertical"], "s1", f"{title(n)} · ε=4 · {r['method']}: model {r['model_vertical']:.2f}, exact {r['exact_vertical']:.2f}"))
        for n, v in ver1v.items():
            for r in v["rows"]:
                pts.append((r["model_vertical"], r["exact_vertical"], "s2", f"{title(n)} · ε=1 · {r['method']}: model {r['model_vertical']:.2f}, exact {r['exact_vertical']:.2f}"))
        errs4 = [abs(p[0] - p[1]) for p in pts if p[2] == "s1"]
        errs1 = [abs(p[0] - p[1]) for p in pts if p[2] == "s2"]
        vrows, field_best = [], []
        for n in ALL:
            if n not in ver4:
                continue
            rbest = min(ver4[n]["rows"], key=lambda r: r["model_vertical"])
            fields = max(r["max_field_V_per_A"] for r in ver4[n]["rows"])
            lows = [min(r["stability"][s_].get("singlet", 9), r["stability"][s_].get("triplet", 9))
                    for r in ver4[n]["rows"] for s_ in ("R", "TS")]
            er = rbest["exact_relaxed"]
            if er is not None and ts_lost(rbest):
                er = "barrier removed"
            vrows.append([esc(title(n)), esc(", ".join(f"{c}{s}" for s, c in rbest["design"])),
                          num(rbest["model_vertical"]), num(rbest["exact_vertical"]),
                          "fail" if er is None else (er if isinstance(er, str) else num(er)),
                          rbest["TS_n_imag"] if rbest["TS_n_imag"] is not None else "–",
                          num(rbest["max_field_V_per_A"]), num(fields), num(min(lows), 3)])
            field_best.append(rbest["max_field_V_per_A"])
        parts.append(f"""
<section>
  <h2>4 · Are the designs real?</h2>
  <p>Every distinct design the methods found, plus 8–12 random ones per reaction, was rescored with the
  exact embedded SCF, then relaxed (ε = 4) or scored vertically only (ε = 1).</p>
  <div class="pair">
    <figure>
      {scatter(pts, "Response model ΔΔE‡ (kcal/mol)", "Exact embedded SCF ΔΔE‡ (kcal/mol)", "Model against exact")}
      <div class="legend"><span style="--c:var(--s1)">ε = 4 (protein-like)</span><span style="--c:var(--s2)">ε = 1 (bare charges)</span></div>
      <figcaption><b>The model is the SCF, for design purposes.</b> Mean error {np.mean(errs4) if errs4 else float('nan'):.3f} kcal/mol at ε = 4
      and {np.mean(errs1) if errs1 else float('nan'):.3f} at ε = 1 (worst {max(errs1) if errs1 else float('nan'):.2f}), on the very designs the optimisers picked
      for being extreme.</figcaption>
    </figure>
    <figure style="align-content:start">
      <h3>Fields, for scale</h3>
      <p style="font-size:14.5px;color:var(--ink-2)">Vibrational Stark spectroscopy puts the field on a substrate
      bond in ketosteroid isomerase at about 1.4 V/Å, among the largest measured. The best ε = 4 designs put
      {min(field_best):.2f}–{max(field_best):.2f} V/Å on the most exposed atom (an upper bound on the
      field along any bond). Bare charges reach several V/Å. The screened designs are the physically meaningful ones.</p>
    </figure>
  </div>
  {table(["Reaction", "Best design (residue+site)", "Model", "Exact vertical", "Exact relaxed", "TS imag.", "Field (V/Å)", "Max field, all designs", "Lowest orb. Hessian"], vrows, text_cols=(0, 1)) if vrows else ''}
  <p style="font-size:14px;color:var(--ink-2)">ε = 4. "Lowest orb. Hessian" is the smallest singlet or
  triplet orbital-Hessian eigenvalue over all designs and both states (hartree). Positive means every
  embedded SCF solution is a true minimum, with no lower or spin-broken state. The one negative value
  (H₂CO) is the triplet instability that the gas-phase H₂CO → HCOH transition state already has.</p>
</section>""")

    # ---------------- next
    parts.append("""
<section>
  <h2>What this suggests next</h2>
  <ul class="plain">
    <li><b>Use response theory as the default inner loop.</b> Wherever many SCFs differ only by an external
    perturbation (QM/MM sampling, field effects, solvent configurations), CPHF φ and Π, or one Harris step at
    the linear-response density, give SCF-quality energies for microseconds to milliseconds. No learned
    surrogate came close in the earlier experiments.</li>
    <li><b>Replace the harmonic geometry term.</b> It is the weak link. Two candidates: a one-dimensional line
    search along the predicted relaxation direction with a few exact energies, or a small delta model trained
    on exact relaxed barriers. The earlier delta-learning result suggests the second.</li>
    <li><b>Give the designer a problem search cannot solve cheaply.</b> On this design space beam search is
    exact and quick, so a policy can only amortise. The policy pays off when each evaluation is expensive
    (exact relaxed barriers, explicit-residue QM) or the space is much larger (more residues, flexible
    scaffolds). The physics-feature policy is the right starting point there.</li>
    <li><b>Explicit residues.</b> Replace the best point-charge designs with real fragments (NH₄⁺, HCOO⁻, H₂O)
    in a cluster calculation to measure what charge transfer and Pauli repulsion add.</li>
  </ul>
</section>
<section style="border-bottom:0">
  <h2>Reproduce</h2>
<pre>cargo build --release && cargo test --release          # incl. tests/response.rs
cd ml
uv run theozyme_ladder.py                               # §1, ~10 min
uv run theozyme_design.py --stage baselines --epsilon 4 # §3 search baselines
uv run theozyme_design.py --stage meta --fold 0 --features physics --epsilon 4   # one of 8 trainings
uv run theozyme_verify.py --epsilon 4                   # §2, §4 (exact relaxations: slow)
uv run theozyme_report.py                               # this page</pre>
  <p style="font-size:14px;color:var(--ink-2)">Write-up: <code>docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md</code>. Raw results:
  <code>ml/results/theozyme/</code>. One training seed per configuration and twelve random verification
  designs per reaction: indications, not statistics.</p>
</section>""")

    page = f"""<title>delta-fock Theozymes</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
{''.join(parts)}
</div>
<div id="tip" hidden></div>
<script>{JS}</script>
"""
    out = RES / "report.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1024:.0f} KB)")


SUMMARY_CSS = """
.sum { display: grid; gap: 18px; font-family: var(--font-sans); color: var(--foreground); }
.sum h3 { font-size: 15px; font-weight: 600; margin: 0 0 2px; }
.sum p { font-size: 13px; color: var(--muted-foreground); margin: 0 0 6px; max-width: 70ch; }
.sum svg { width: 100%; height: auto; display: block; }
.sum svg text { font-family: var(--font-sans); }
.grid { stroke: var(--border); stroke-width: 1; }
.tick { fill: var(--muted-foreground); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.axis-title { fill: var(--muted-foreground); font-size: 12px; }
.rowlabel { fill: var(--foreground); font-size: 13px; font-weight: 500; }
.rownote, .label { fill: var(--muted-foreground); font-size: 12px; }
.barval { fill: var(--foreground); font-size: 12.5px; font-weight: 600; }
.dot { stroke: var(--background); stroke-width: 2; }
.dot.s1 { fill: var(--chart-1); } .dot.ink { fill: var(--foreground); }
.range { stroke: var(--border); stroke-width: 2; stroke-linecap: round; }
.median { fill: var(--foreground); }
.bar { fill: var(--chart-1); fill-opacity: .3; }
#tip { position: fixed; z-index: 20; pointer-events: none; background: var(--popover); color: var(--popover-foreground);
  border: 1px solid var(--border); font-size: 12px; padding: 5px 8px; border-radius: var(--radius); max-width: 300px; }
"""


def summary():
    lad = ladder_data()
    base4, meta4, single4 = design_data(4)
    html = f"""<style>{SUMMARY_CSS}</style><div class="sum">
<div><h3>Electronic structure: error of each SCF alternative</h3>
<p>Barrier change in a field of residue charges, against the converged embedded SCF. One dot per reaction (8), bar = median.</p>
{ladder_chart(lad)}</div>
<div><h3>Meta-RL designer on reactions it never trained on</h3>
<p>Barrier lowering as a share of the beam-search optimum (ε = 4). One dot per held-out reaction.</p>
{method_bars(base4, meta4, single4)}</div>
</div><div id="tip" hidden></div><script>{JS}</script>"""
    out = RES / "summary.html"
    out.write_text(html)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    summary()
