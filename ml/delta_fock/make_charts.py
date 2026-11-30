"""Generate a theme-aware HTML summary visual for Experiment 1 & Experiment 2 results.

Run from repository root:
    uv run --with numpy python ml/delta_fock/make_charts.py
Writes ml/results/delta_fock/summary.html.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES_DIR = ROOT / "ml" / "results" / "delta_fock"


def build_html() -> str:
    exp2 = json.loads((RES_DIR / "exp2_pbe_def2svp.json").read_text())
    entries = exp2["entries"]
    ref_cyc = float(np.mean([e["ref_cycles"] for e in entries]))
    eq = [e for e in entries if e["geom_idx"] == 0]
    mol_order = [e["name"] for e in eq]

    show_methods = [
        ("baseline_minao", "Zero-ML minao (2 Fock)", "var(--muted-foreground)"),
        ("baseline_sto3g", "Zero-ML STO-3G proj (+STO-3G SCF)", "var(--chart-4)"),
        ("delta_minao_mse", "DeltaFock AO-MSE (intruder failure)", "var(--destructive)"),
        ("delta_minao_fullmo", "DeltaFock full-MO (oo+vo+vv, 2 Fock)", "var(--chart-1)"),
    ]

    def mae_of(subset, k, field="err_mid1_kcal"):
        return float(np.mean([abs(e["methods"][k][field]) for e in subset]))

    minao_all = mae_of(entries, "baseline_minao")
    sto3g_all = mae_of(entries, "baseline_sto3g")
    fullmo_all = mae_of(entries, "delta_minao_fullmo")
    fullmo_eq7 = mae_of([e for e in eq if e["name"] != "uracil"], "delta_minao_fullmo")
    brk_pct = 100.0 * float(np.mean([e["methods"]["delta_minao_fullmo"]["bracket_contains_ref"] for e in entries]))

    kpi_html = f"""
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Zero-ML minao (Mid MAE)</div>
        <div class="kpi-val">{minao_all:.1f} <span class="unit">kcal/mol</span></div>
        <div class="kpi-sub">V1=108.5 · H1=288.0 (48 geoms)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">DeltaFock full-MO (48 geoms)</div>
        <div class="kpi-val accent1">{fullmo_all:.2f} <span class="unit">kcal/mol</span></div>
        <div class="kpi-sub">10× better than minao · beats STO-3G ({sto3g_all:.1f})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">7 Unseen Equil. (excl. uracil)</div>
        <div class="kpi-val accent2">{fullmo_eq7:.2f} <span class="unit">kcal/mol</span></div>
        <div class="kpi-sub">2 Fock builds vs {ref_cyc:.1f} SCF cycles (9× fewer)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Exact DFT Energy Bracket</div>
        <div class="kpi-val">{brk_pct:.0f}<span class="unit">%</span></div>
        <div class="kpi-sub">E_Harris ≤ E_SCF ≤ E_var (ρ=0.981)</div>
      </div>
    </div>
    """

    # Chart 1: Equilibrium unseen molecules (Midpoint error, log scale 0.03 .. 3000 kcal/mol)
    w_svg = 700
    row_h = 40
    top_pad = 32
    left_pad = 104
    right_pad = 44
    plot_w = w_svg - left_pad - right_pad
    h_svg = top_pad + len(mol_order) * row_h + 26
    log_min, log_max = math.log10(0.03), math.log10(4000.0)

    def x_pos(val: float) -> float:
        lv = math.log10(max(val, 0.03))
        t = max(0.0, min(1.0, (lv - log_min) / (log_max - log_min)))
        return left_pad + t * plot_w

    grid_lines = []
    for tick in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        tx = x_pos(tick)
        dash = "4 3" if tick == 1.0 else "2 3"
        stroke = "var(--warning)" if tick == 1.0 else "var(--border)"
        sw = "1.4" if tick == 1.0 else "1"
        grid_lines.append(
            f'<line x1="{tx:.1f}" y1="{top_pad-6}" x2="{tx:.1f}" y2="{h_svg-20}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash}" opacity="0.85"/>'
            f'<text x="{tx:.1f}" y="{h_svg-5}" text-anchor="middle" class="axis-lbl">{tick:g}</text>'
        )
    grid_lines.append(
        f'<text x="{x_pos(1.0)+4:.1f}" y="{top_pad-9}" class="chem-lbl">1 kcal/mol</text>'
    )

    bars = []
    n_m = len(show_methods)
    bar_h = 7.0
    for mi, e in enumerate(eq):
        name = e["name"]
        y0 = top_pad + mi * row_h
        tag = " *" if name in ("benzene", "pyridine", "uracil") else ""
        label = name.replace("_", " ") + tag
        bars.append(
            f'<text x="{left_pad-8}" y="{y0 + (n_m*(bar_h+1))/2 + 3:.1f}" text-anchor="end" class="mol-lbl">{label}</text>'
        )
        for bi, (k, _, col) in enumerate(show_methods):
            val = abs(e["methods"][k]["err_mid1_kcal"])
            bx = x_pos(val)
            by = y0 + bi * (bar_h + 1)
            bars.append(
                f'<rect x="{left_pad}" y="{by:.1f}" width="{max(2.0, bx-left_pad):.1f}" '
                f'height="{bar_h:.1f}" rx="2" fill="{col}" opacity="0.92"/>'
                f'<text x="{bx+4:.1f}" y="{by+bar_h-0.5:.1f}" class="val-lbl">{val:.2f}</text>'
            )

    legend_items = "".join(
        f'<span class="leg-item"><span class="swatch" style="background:{col}"></span>{lbl}</span>'
        for _, lbl, col in show_methods
    )
    mol_rows_svg = f"""
    <div class="card">
      <div class="card-title">8 Strictly Unseen Larger Molecules — PBE/def2-SVP Midpoint Error (kcal/mol, log scale; * = aromatic ring absent from training)</div>
      <div class="legend">{legend_items}</div>
      <svg viewBox="0 0 {w_svg} {h_svg}" width="100%" style="display:block">
        {''.join(grid_lines)}
        {''.join(bars)}
      </svg>
    </div>
    """

    # Chart 2: Log-log scatter of exact bracket width W = E_var - E_H vs actual |E_var1 - E_SCF|
    sw, sh = 340, 224
    sp_l, sp_r, sp_t, sp_b = 46, 14, 16, 34
    pw, ph = sw - sp_l - sp_r, sh - sp_t - sp_b
    lo, hi = math.log10(1.0), math.log10(20000.0)

    def sx(v):
        return sp_l + max(0.0, min(1.0, (math.log10(max(v, 1.0)) - lo) / (hi - lo))) * pw

    def sy(v):
        return sp_t + (1.0 - max(0.0, min(1.0, (math.log10(max(v, 1.0)) - lo) / (hi - lo)))) * ph

    sc_elems = [
        f'<line x1="{sx(1):.1f}" y1="{sy(1):.1f}" x2="{sx(20000):.1f}" y2="{sy(20000):.1f}" stroke="var(--border)" stroke-dasharray="4 3"/>'
    ]
    for tk in [1, 10, 100, 1000, 10000]:
        lbl_t = f"{tk:g}" if tk < 10000 else "10k"
        sc_elems.append(
            f'<line x1="{sx(tk):.1f}" y1="{sp_t}" x2="{sx(tk):.1f}" y2="{sh-sp_b}" stroke="var(--border)" opacity="0.35"/>'
            f'<line x1="{sp_l}" y1="{sy(tk):.1f}" x2="{sw-sp_r}" y2="{sy(tk):.1f}" stroke="var(--border)" opacity="0.35"/>'
            f'<text x="{sx(tk):.1f}" y="{sh-sp_b+13}" text-anchor="middle" class="axis-lbl">{lbl_t}</text>'
            f'<text x="{sp_l-6}" y="{sy(tk)+3:.1f}" text-anchor="end" class="axis-lbl">{lbl_t}</text>'
        )
    for k, _, col in show_methods:
        for e in entries:
            m = e["methods"][k]
            px = sx(m["bracket_width_kcal"])
            py = sy(abs(m["err_var1_kcal"]))
            sc_elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.7" fill="{col}" opacity="0.72"/>')
    sc_elems.append(f'<text x="{sp_l + pw/2:.1f}" y="{sh-4}" text-anchor="middle" class="axis-lbl">Exact Bracket Width E_var − E_Harris (kcal/mol)</text>')
    sc_elems.append(f'<text x="12" y="{sp_t + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 12 {sp_t + ph/2:.1f})" class="axis-lbl">Actual |E_var1 − E_SCF|</text>')

    scatter_svg = f"""
    <div class="card">
      <div class="card-title">Self-Verifying Energy Bracket (Catches Intruders & OOD)</div>
      <svg viewBox="0 0 {sw} {sh}" width="100%" style="display:block">
        {''.join(sc_elems)}
      </svg>
    </div>
    """

    # Chart 3: Bracket-width gated Pareto frontier (Avg Fock builds vs Gated Midpoint MAE)
    taus = [1e9, 120.0, 80.0, 50.0, 35.0, 25.0, 18.0, 12.0, 0.0]
    p_elems = []
    px_max = ref_cyc + 2.0

    def px_fn(fb):
        return sp_l + max(0.0, min(1.0, fb / px_max)) * pw

    def py_fn(err):
        return sp_t + (1.0 - max(0.0, min(1.0, (math.log10(max(err, 0.1)) - math.log10(0.1)) / (math.log10(120.0) - math.log10(0.1))))) * ph

    for tk in [0.1, 1.0, 10.0, 100.0]:
        p_elems.append(
            f'<line x1="{sp_l}" y1="{py_fn(tk):.1f}" x2="{sw-sp_r}" y2="{py_fn(tk):.1f}" stroke="var(--border)" opacity="0.35"/>'
            f'<text x="{sp_l-6}" y="{py_fn(tk)+3:.1f}" text-anchor="end" class="axis-lbl">{tk:g}</text>'
        )
    for fb in [2, 6, 10, 14, 18]:
        p_elems.append(
            f'<line x1="{px_fn(fb):.1f}" y1="{sp_t}" x2="{px_fn(fb):.1f}" y2="{sh-sp_b}" stroke="var(--border)" opacity="0.35"/>'
            f'<text x="{px_fn(fb):.1f}" y="{sh-sp_b+13}" text-anchor="middle" class="axis-lbl">{fb}</text>'
        )
    for k, _, col in [
        ("baseline_minao", "minao", "var(--muted-foreground)"),
        ("baseline_sto3g", "sto3g", "var(--chart-4)"),
        ("delta_minao_fullmo", "fullmo", "var(--chart-1)"),
    ]:
        pts = []
        for tau in taus:
            errs, fbs = [], []
            for e in entries:
                m = e["methods"][k]
                if m["bracket_width_kcal"] > tau:
                    errs.append(0.0)
                    wcyc = m["warm_cycles"] if m["warm_cycles"] > 0 else e["ref_cycles"]
                    fbs.append(m["base_fock_builds"] + wcyc)
                else:
                    errs.append(abs(m["err_mid1_kcal"]))
                    fbs.append(m["total_fock_builds_harris"])
            pts.append((px_fn(float(np.mean(fbs))), py_fn(float(np.mean(errs)))))
        path_d = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        p_elems.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for x, y in pts:
            p_elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="{col}"/>')
    p_elems.append(f'<text x="{sp_l + pw/2:.1f}" y="{sh-4}" text-anchor="middle" class="axis-lbl">Mean Target Fock Builds (Full SCF = {ref_cyc:.1f})</text>')
    p_elems.append(f'<text x="12" y="{sp_t + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 12 {sp_t + ph/2:.1f})" class="axis-lbl">Gated Midpoint MAE (kcal/mol)</text>')

    pareto_svg = f"""
    <div class="card">
      <div class="card-title">Bracket-Gated Pareto Frontier (48 Unseen Geoms)</div>
      <svg viewBox="0 0 {sw} {sh}" width="100%" style="display:block">
        {''.join(p_elems)}
      </svg>
    </div>
    """

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ margin: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 8px); padding: 12px; }}
  .kpi-label {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; line-height: 1.2; }}
  .kpi-val.accent1 {{ color: var(--chart-1); }}
  .kpi-val.accent2 {{ color: var(--chart-2); }}
  .unit {{ font-size: 11px; font-weight: 500; color: var(--muted-foreground); }}
  .kpi-sub {{ font-size: 10.5px; color: var(--muted-foreground); margin-top: 3px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 8px); padding: 14px; margin-bottom: 12px; }}
  .card-title {{ font-size: 12.5px; font-weight: 600; margin-bottom: 8px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .mol-lbl {{ font-size: 11px; fill: var(--foreground); }}
  .axis-lbl {{ font-size: 10px; fill: var(--muted-foreground); }}
  .val-lbl {{ font-size: 8.5px; fill: var(--muted-foreground); font-family: var(--font-mono, monospace); }}
  .chem-lbl {{ font-size: 10px; fill: var(--warning); font-weight: 600; }}
</style>
</head>
<body>
  {kpi_html}
  {mol_rows_svg}
  <div class="two-col">
    {scatter_svg}
    {pareto_svg}
  </div>
</body>
</html>
"""


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out = RES_DIR / "summary.html"
    out.write_text(build_html())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
