#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the delta-fock paper."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parents[2]

# Publication styling
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
})

C_GRAY = "#64748b"
C_PURPLE = "#7c3aed"
C_AMBER = "#d97706"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_GREEN = "#16a34a"
C_ROSE = "#e11d48"
C_DARK = "#1e293b"


def fig1_wallclock_breakdown():
    with open(REPO / "ml/results/delta_fock/exp3_wallclock_large_b3lyp.json") as f:
        wc = json.load(f)["molecules"]

    # Latest 4-thread batched Rust inference times (ms -> s) from
    # docs/research/2026-11-30-batched-radial-message-projections.md
    rust_ms = {
        "paracetamol": 1.175,
        "alanine_dipeptide": 1.198,
        "aspirin": 1.146,
        "caffeine": 1.458,
    }
    labels = [
        "Paracetamol*\n(20 at, 199 AO)",
        "Ala-dipeptide\n(22 at, 200 AO)",
        "Aspirin\n(21 at, 222 AO)",
        "Caffeine\n(24 at, 246 AO)",
    ]
    order = ["paracetamol", "alanine_dipeptide", "aspirin", "caffeine"]
    by_name = {m["name"]: m for m in wc}

    full = [by_name[k]["full_scf_s"] for k in order]
    sto3g = [by_name[k]["sto3g_proj"]["total_s"] for k in order]
    minao = [by_name[k]["minao"]["total_s"] for k in order]
    df_rust = [
        by_name[k]["dfjxc0"]["anchor_s"]
        + by_name[k]["dfjxc0"]["eval_1fock_s"]
        + rust_ms[k] * 1e-3
        for k in order
    ]
    speedups = [f / d for f, d in zip(full, df_rust)]

    fig = plt.figure(figsize=(7.2, 4.55))
    top, bottom = fig.add_gridspec(2, 1, height_ratios=[2.75, 1.6])
    top = top.subgridspec(1, 2, width_ratios=[1.55, 1.0])
    ax1, ax2 = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    ax3 = fig.add_subplot(bottom)

    y = np.arange(len(order))
    h = 0.19
    ax1.barh(y - 1.5 * h, full, h, color=C_GRAY, label="Full SCF (20–25 cyc)")
    ax1.barh(y - 0.5 * h, sto3g, h, color=C_PURPLE, label="STO-3G proj (2 Fock)")
    ax1.barh(y + 0.5 * h, minao, h, color=C_AMBER, label="DeltaFock minao (2 Fock)")
    ax1.barh(y + 1.5 * h, df_rust, h, color=C_BLUE, label="DeltaFock DF-JXC0 (1 Fock + Rust)")

    for i, (f_val, d_val, sp) in enumerate(zip(full, df_rust, speedups)):
        ax1.text(f_val + 2.5, i - 1.5 * h, f"{f_val:.1f}s", va="center", fontsize=7.3, color=C_DARK)
        ax1.text(
            d_val + 2.5,
            i + 1.5 * h,
            f"{d_val:.1f}s ({sp:.1f}×)",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=C_BLUE,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Cold-start wall-clock time (s, 4 threads)")
    ax1.set_xlim(0, 202)
    ax1.set_title("(a) Cold-Start B3LYP/def2-SVP Wall Clock")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
    ax1.grid(axis="y", visible=False)

    # Panel (b): Caffeine time breakdown comparison
    caff = by_name["caffeine"]
    caff_anchor = caff["dfjxc0"]["anchor_s"]
    caff_1fock = caff["dfjxc0"]["eval_1fock_s"]
    caff_rust = rust_ms["caffeine"] * 1e-3
    caff_total = caff_anchor + caff_1fock + caff_rust

    cats = ["Full SCF\n(25 cyc)", "1-Fock DF-JXC0\n+ Rust ML"]
    ax2.bar([0], [caff["full_scf_s"]], width=0.46, color=C_GRAY)
    ax2.bar([1], [caff_1fock], width=0.46, color=C_BLUE, label="1 exact Fock + diag (9.84 s)")
    ax2.bar([1], [caff_anchor], bottom=[caff_1fock], width=0.46, color=C_TEAL, label="DF-JXC0 anchor (1.53 s)")
    ax2.bar([1], [0.5], bottom=[caff_1fock + caff_anchor], width=0.46, color=C_ROSE, label="Rust ML (1.46 ms, 0.01%)")

    ax2.text(0, caff["full_scf_s"] + 4, "163.6 s", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_DARK)
    ax2.text(1, caff_total + 4, "11.4 s\n(14.4×)", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_BLUE)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Wall-clock time (s)")
    ax2.set_ylim(0, 195)
    ax2.set_xlim(-0.48, 1.55)
    ax2.set_title("(b) 24-Atom Caffeine Breakdown")
    ax2.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=True, framealpha=0.95, fontsize=6.5)
    ax2.grid(axis="x", visible=False)

    # Panel (c): native RHF energy + gradient before/after the integral-engine rewrite
    def native_seconds(tag):
        with open(REPO / f"ml/results/performance/integral_engine_{tag}.json") as f:
            return {
                (r["molecule"], r["basis"]): (r["n_basis"], r["energy_and_gradient"]["best_ms"] * 1e-3)
                for r in json.load(f)
                if r["threads"] == 8
            }

    before, after = native_seconds("before"), native_seconds("after")
    systems = sorted(before, key=lambda k: before[k][0])
    old = [before[k][1] for k in systems]
    new = [after[k][1] for k in systems]
    x = np.arange(len(systems))
    w = 0.38
    ax3.bar(x - w / 2, old, w, color=C_GRAY, alpha=0.55, label="Previous integral engine")
    ax3.bar(x + w / 2, new, w, color=C_GREEN, label="With optimizations")
    for i, (o, n) in enumerate(zip(old, new)):
        ax3.text(i - w / 2, o * 1.15, f"{o:.3g}s", ha="center", va="bottom", fontsize=6.8, color=C_DARK)
        ax3.text(i + 0.03, n * 1.15, f"{n:.3g}s\n({o / n:.0f}×)", ha="left", va="bottom",
                 fontsize=7.3, fontweight="bold", color=C_GREEN)
    names = {"h2o": "Water"}
    bases = {"6-31g": "6-31G", "6-31g*": "6-31G*", "cc-pvdz": "cc-pVDZ"}
    ax3.set_xticks(x)
    ax3.set_xticklabels(
        [f"{names.get(m, m.capitalize())}\n{bases[b]} ({before[(m, b)][0]})" for m, b in systems],
        fontsize=7.3,
    )
    ax3.set_yscale("log")
    ax3.set_ylim(0.005, 900)
    ax3.set_ylabel("Time (s, log)")
    ax3.set_title("(c) Native Rust RHF Energy + Gradient (8 threads)")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.8, ncol=2)
    ax3.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    fig.savefig(OUT_DIR / "fig1_wallclock_breakdown.pdf")
    plt.close(fig)


def fig2_accuracy_pareto_conformers():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel (a): Pareto frontier on 36 unseen B3LYP/def2-SVP geometries (32-motif models)
    ax1.axhspan(0, 1.0, color=C_GREEN, alpha=0.10, zorder=0)
    ax1.axhline(1.0, color=C_GREEN, linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.text(18.2, 1.12, "1 kcal/mol (chem. acc.)", ha="right", va="bottom", fontsize=7.0, color=C_GREEN)

    df_x = [3.39, 4.35, 17.06]
    df_y = [1.86, 2.04, 5.57]
    mn_x = [2.60, 6.59, 8.53]
    mn_y = [1.20, 2.31, 3.46]

    ax1.plot(df_x, df_y, "-o", color=C_BLUE, lw=1.6, ms=5.2, label="1-Fock DF-JXC0")
    ax1.plot(mn_x, mn_y, "-s", color=C_AMBER, lw=1.6, ms=4.8, label="2-Fock minao")
    ax1.scatter([8.53], [5.92], marker="D", s=34, color=C_PURPLE, zorder=5, label="STO-3G proj (2 Fock)")
    ax1.scatter([17.06], [0.34], marker="*", s=75, color=C_GREEN, zorder=6, label="Ala-dipep Rel Conf (1-Fock)")

    # Annotations carefully placed with zero overlap
    ax1.annotate("W>40", (3.39, 1.86), xytext=(-14, 7), textcoords="offset points", ha="center", fontsize=7.0, color=C_BLUE)
    ax1.annotate("W>100", (4.35, 2.04), xytext=(-2, 14), textcoords="offset points", ha="center", fontsize=7.0, color=C_BLUE)
    ax1.annotate("Ungated (5.57)", (17.06, 5.57), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=7.1, fontweight="bold", color=C_BLUE)

    ax1.annotate("W>40 (1.20)", (2.60, 1.20), xytext=(5, -11), textcoords="offset points", ha="left", fontsize=7.0, color=C_AMBER)
    ax1.annotate("W>100", (6.59, 2.31), xytext=(7, -8), textcoords="offset points", ha="left", fontsize=7.0, color=C_AMBER)
    ax1.annotate("Ungated (3.46)", (8.53, 3.46), xytext=(8, -11), textcoords="offset points", ha="left", fontsize=7.0, color=C_AMBER)

    ax1.annotate("STO-3G (5.92)", (8.53, 5.92), xytext=(0, -13), textcoords="offset points", ha="center", va="top", fontsize=6.8, color=C_PURPLE)
    ax1.annotate("0.34 kcal/mol", (17.06, 0.34), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.2, fontweight="bold", color=C_GREEN)

    ax1.set_xlim(0.5, 18.8)
    ax1.set_ylim(0, 7.6)
    ax1.set_xlabel("Exact B3LYP Fock-build reduction (× fewer)")
    ax1.set_ylabel("Midpoint Energy MAE (kcal/mol)")
    ax1.set_title("(a) Accuracy–Speedup Frontier (36 Geoms)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): Conformer relative MAE (Ala-dipeptide vs Aspirin)
    methods = ["minao\n(2F)", "STO-3G\n(2F)", "$\\Delta$-minao\n(2F)", "$\\Delta$-DF-JXC0\n(1F)"]
    ala_mae = [6.64, 0.51, 0.38, 0.34]
    asp_mae = [5.13, 0.25, 1.91, 2.50]

    x = np.arange(len(methods))
    w = 0.34
    ax2.bar(x - w / 2, ala_mae, w, color=C_BLUE, label="Ala-dipeptide (8 conf, W=35.5)")
    ax2.bar(x + w / 2, asp_mae, w, color=C_ROSE, alpha=0.82, label="Aspirin rotamers (6 conf, W=75.4)")
    ax2.axhline(1.0, color=C_GREEN, linestyle="--", linewidth=0.9, alpha=0.8)

    for i, (a, s) in enumerate(zip(ala_mae, asp_mae)):
        ax2.text(i - w / 2, a + 0.14, f"{a:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i >= 2 else "normal", color=C_BLUE)
        ax2.text(i + w / 2, s + 0.14, f"{s:.2f}", ha="center", va="bottom", fontsize=7.0, color=C_ROSE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=7.4)
    ax2.set_ylabel("Relative Conformer MAE (kcal/mol)")
    ax2.set_ylim(0, 7.6)
    ax2.set_title("(b) Conformer Accuracy & OOD Flag")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig2_accuracy_pareto_conformers.pdf")
    plt.close(fig)


def fig3_rust_inference_progression():
    mols = ["DME\n(72)", "Benz.\n(114)", "Uracil\n(132)", "Parac.\n(199)", "Ala\n(200)", "Asp.\n(222)", "Caff.\n(246)"]
    pytorch = [140.03, 227.61, 250.61, 507.64, 570.96, 590.16, 694.25]
    rust_init = [2.95, 4.12, 4.91, 5.95, 8.93, 8.02, 9.74]
    rust_pack = [0.505, 1.050, 1.005, 1.484, 1.459, 1.396, 1.701]
    rust_batch = [0.421, 0.942, 0.856, 1.175, 1.198, 1.146, 1.458]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    x = np.arange(len(mols))
    ax1.plot(x, pytorch, "-o", color=C_GRAY, lw=1.6, ms=4.5, label="PyTorch CPU")
    ax1.plot(x, rust_init, "-s", color=C_AMBER, lw=1.5, ms=4.3, label="Initial Rust (8T)")
    ax1.plot(x, rust_pack, "-^", color=C_TEAL, lw=1.5, ms=4.5, label="Packed Tiles Rust (4T)")
    ax1.plot(x, rust_batch, "-D", color=C_BLUE, lw=1.8, ms=4.5, label="Batched PaiNN Rust (4T)")

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mols, fontsize=7.4)
    ax1.set_ylabel("Inference latency (ms, log scale)")
    ax1.set_ylim(0.25, 1200)
    ax1.set_title("(a) Pure-Rust DeltaFockModel Optimization")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.92, fontsize=6.9)
    ax1.annotate("476× faster\n(1.46 ms)", (6, 1.458), xytext=(-46, -24), textcoords="offset points",
                 fontsize=7.3, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))

    # Panel (b): Caffeine 4-thread phase profile (packed baseline vs PaiNN reduction)
    phases = ["PaiNN\n(batched)", "Off-site\nblocks", "Graph &\nfeatures", "Other\n(on-site)", "AO\nassembly"]
    # From 2026-11-30-delta-fock-inference-phase-profile.md (caffeine 4T: 51, 17, 14, 14, 4)
    # and batched PaiNN reduction on caffeine 4T: 0.863 -> 0.573 ms (33.6% drop)
    shares_packed = [51, 17, 14, 14, 4]
    colors_p = [C_BLUE, C_TEAL, C_AMBER, C_PURPLE, C_GRAY]
    y_p = np.arange(len(phases))
    ax2.barh(y_p, shares_packed, height=0.55, color=colors_p, alpha=0.88)
    for i, val in enumerate(shares_packed):
        extra = " (-34% w/ batch)" if i == 0 else ""
        ax2.text(val + 1.2, i, f"{val}%{extra}", va="center", fontsize=7.2, color=C_DARK, fontweight="bold" if i == 0 else "normal")
    ax2.set_yticks(y_p)
    ax2.set_yticklabels(phases, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Share of 4-thread latency (%)")
    ax2.set_title("(b) Caffeine Inference Phase Profile")
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig3_rust_inference_progression.pdf")
    plt.close(fig)


def fig4_scaling_and_negative_results():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel (a): Scaling with N_AO
    ao_spd = [72, 114, 199, 200, 222, 246]
    spd = [3.73, 3.13, 4.49, 12.07, 13.48, 14.38]
    ao_ms = [72, 114, 132, 199, 200, 222, 246]
    ms = [0.421, 0.942, 0.856, 1.175, 1.198, 1.146, 1.458]

    ax1.axvspan(200, 260, color=C_BLUE, alpha=0.07)
    ax1.axvline(200, color=C_BLUE, linestyle="--", lw=0.9, alpha=0.7)
    ax1.text(203, 1.0, "Direct SCF\n($N_{\\mathrm{AO}} \\geq 200$)", fontsize=6.9, color=C_BLUE, va="bottom")

    l1, = ax1.plot(ao_spd, spd, "-o", color=C_BLUE, lw=1.8, ms=4.8, label="1-Fock speedup (×)")
    ax1.set_xlabel("Basis functions ($N_{\\mathrm{AO}}$, def2-SVP)")
    ax1.set_ylabel("End-to-end speedup (×)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_xlim(60, 260)
    ax1.set_ylim(0, 16.5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2, = ax1_r.plot(ao_ms, ms, "--s", color=C_ROSE, lw=1.5, ms=4.0, label="Rust ML latency (ms)")
    ax1_r.set_ylabel("Rust ML latency (ms)", color=C_ROSE)
    ax1_r.tick_params(axis="y", labelcolor=C_ROSE)
    ax1_r.set_ylim(0, 2.0)
    ax1_r.grid(False)

    ax1.annotate("14.4×", (246, 14.38), xytext=(-26, 6), textcoords="offset points", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax1.annotate("4.5× (incore)", (199, 4.49), xytext=(-54, 4), textcoords="offset points", fontsize=7.0, color=C_BLUE)
    ax1.legend([l1, l2], ["End-to-end speedup (×)", "Rust ML latency (ms)"], loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax1.set_title("(a) Scaling with Molecule Size")

    # Panel (b): Why physics anchoring & full_mo loss matter (log-scale V1 MAE)
    abl_labels = [
        "Direct $F_{\\mathrm{SCF}}$\n(no anchor)",
        "AO-MSE loss\n(intruders)",
        "DF-J0 anchor\n(no $V_{\\mathrm{xc}}$)",
        "oo+vo only\n(intruders)",
        "minao guess\n(zero-ML)",
        "DeltaFock\nDF-JXC0 (1F)",
        "DeltaFock\nminao (2F)",
    ]
    abl_vals = [15662, 3175, 1583, 1349, 108.8, 16.15, 14.02]
    abl_cols = [C_ROSE, C_ROSE, C_ROSE, C_ROSE, C_GRAY, C_BLUE, C_TEAL]

    y2 = np.arange(len(abl_labels))
    ax2.barh(y2, abl_vals, height=0.6, color=abl_cols, alpha=0.88)
    ax2.set_xscale("log")
    ax2.set_xlim(5, 65000)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(abl_labels, fontsize=7.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Unseen V1 Error MAE (kcal/mol, log)")
    ax2.set_title("(b) Physics Design Ablations")
    ax2.grid(axis="y", visible=False)

    for i, val in enumerate(abl_vals):
        txt = f"{val:,.0f}" if val >= 100 else f"{val:.1f}"
        ax2.text(val * 1.18, i, txt, va="center", fontsize=7.0, fontweight="bold" if i >= 5 else "normal", color=C_DARK)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig4_scaling_and_negative_results.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig1_wallclock_breakdown()
    fig2_accuracy_pareto_conformers()
    fig3_rust_inference_progression()
    fig4_scaling_and_negative_results()
    print("Generated all 4 figures in", OUT_DIR)
