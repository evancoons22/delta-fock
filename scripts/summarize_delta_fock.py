"""Summarize Experiment 1 (zero-ML baselines) and Experiment 2 (DeltaFockNet) results.

Run from repository root:
    uv run --isolated --python 3.12 --with scipy --with numpy python scripts/summarize_delta_fock.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "ml" / "results" / "delta_fock"


def summarize_exp1():
    p = RES_DIR / "exp1_baselines.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    print("=" * 80)
    print("EXPERIMENT 1: Zero-ML baselines & commutator-to-error correlation")
    print("=" * 80)
    for level, mols in data.items():
        print(f"\n--- {level} ({len(mols)} molecules) ---")
        print(
            f"{'guess':12s} | {'V1 MAE':>8s} | {'H1 MAE':>8s} | {'Mid MAE':>8s} | {'Bracket%':>8s} | "
            f"{'dip1':>6s} | {'gap1 eV':>7s} | {'warm cyc':>9s} | {'rho(comm,V1)':>12s} | {'rho(pt2,V1)':>11s}"
        )
        ref_cyc = np.mean([m["ref_cycles"] for m in mols.values()])
        for gname in ["hcore", "gwh", "minao", "atom", "sto3g_proj"]:
            gs = [m["guesses"][gname] for m in mols.values()]
            v1 = [abs(g["err_var1_kcal"]) for g in gs]
            h1 = [abs(g["err_harris1_kcal"]) for g in gs]
            mid1 = [abs(0.5 * (g["err_var1_kcal"] + g["err_harris1_kcal"])) for g in gs]
            brk = [100.0 * (g["err_harris1_kcal"] <= 1e-6 and g["err_var1_kcal"] >= -1e-6) for g in gs]
            dip1 = [g["dip1_err_au"] for g in gs]
            gap1 = [g["gap1_err_ev"] for g in gs]
            wcyc = [g["warm_cycles"] for g in gs]
            comm = [g["comm1_frob"] for g in gs]
            pt2 = [g["pt2_est1_kcal"] for g in gs]
            rho_c = spearmanr(comm, v1).statistic
            rho_p = spearmanr(pt2, v1).statistic
            print(
                f"{gname:12s} | {np.mean(v1):8.2f} | {np.mean(h1):8.2f} | {np.mean(mid1):8.2f} | {np.mean(brk):7.1f}% | "
                f"{np.mean(dip1):6.3f} | {np.mean(gap1):7.3f} | "
                f"{np.mean(wcyc):4.1f}/{ref_cyc:4.1f} | {rho_c:12.4f} | {rho_p:11.4f}"
            )
        # Pool ALL guesses together to test correlation across orders of magnitude
        all_v1, all_h1, all_comm, all_pt2 = [], [], [], []
        for m in mols.values():
            for g in m["guesses"].values():
                all_v1.append(abs(g["err_var1_kcal"]))
                all_h1.append(abs(g["err_harris1_kcal"]))
                all_comm.append(g["comm1_frob"])
                all_pt2.append(g["pt2_est1_kcal"])
        print(
            f"  Pooled ({len(all_v1)} pts): "
            f"Spearman(comm_frob, |E_var1-E*|) = {spearmanr(all_comm, all_v1).statistic:.4f}, "
            f"Spearman(pt2_est, |E_var1-E*|) = {spearmanr(all_pt2, all_v1).statistic:.4f}, "
            f"Spearman(pt2_est, |E_H1-E*|) = {spearmanr(all_pt2, all_h1).statistic:.4f}"
        )


def summarize_exp2(fname: str):
    p = RES_DIR / fname
    if not p.exists():
        return
    data = json.loads(p.read_text())
    entries = data["entries"]
    mnames = list(entries[0]["methods"].keys())
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 2: {data['method'].upper()}/{data['basis']} on {len(entries)} unseen geometries ({fname})")
    print("=" * 80)
    ref_cyc = np.mean([e["ref_cycles"] for e in entries])
    print(
        f"{'method':20s} | {'Fock#':>5s} | {'V1 MAE':>7s} | {'H1 MAE':>7s} | {'Mid MAE':>7s} | "
        f"{'V1 max':>7s} | {'Brk%':>5s} | {'dip1':>6s} | {'gap1 eV':>7s} | {'warm cyc':>9s} | {'rho(pt2,V1)':>11s}"
    )
    for k in mnames:
        ms = [e["methods"][k] for e in entries]
        fb = ms[0]["total_fock_builds_harris"]
        v1 = [abs(m["err_var1_kcal"]) for m in ms]
        h1 = [abs(m["err_harris1_kcal"]) for m in ms]
        mid1 = [abs(m["err_mid1_kcal"]) for m in ms]
        brk = [100.0 * m["bracket_contains_ref"] for m in ms]
        dip1 = [m["dip1_err_au"] for m in ms]
        gap1 = [m["gap1_err_ev"] for m in ms]
        wcyc = [m["warm_cycles"] for m in ms]
        pt2 = [m["pt2_est1_kcal"] for m in ms]
        rho_p = spearmanr(pt2, v1).statistic
        print(
            f"{k:20s} | {fb:5d} | {np.mean(v1):7.3f} | {np.mean(h1):7.3f} | {np.mean(mid1):7.3f} | "
            f"{np.max(v1):7.3f} | {np.mean(brk):4.0f}% | {np.mean(dip1):6.4f} | {np.mean(gap1):7.4f} | "
            f"{np.mean(wcyc):4.1f}/{ref_cyc:4.1f} | {rho_p:11.4f}"
        )

    # Per-molecule breakdown (mean across geoms)
    mol_order = []
    for e in entries:
        if e["name"] not in mol_order:
            mol_order.append(e["name"])
    print("\nPer-molecule V1 MAE (kcal/mol) on unseen molecules:")
    hdr = f"{'molecule':15s} | " + " | ".join(f"{k[:14]:>14s}" for k in mnames)
    print(hdr)
    for name in mol_order:
        sub = [e for e in entries if e["name"] == name]
        vals = [np.mean([abs(e["methods"][k]["err_var1_kcal"]) for e in sub]) for k in mnames]
        print(f"{name:15s} | " + " | ".join(f"{v:14.3f}" for v in vals))

    print("\nPer-molecule Midpoint (0.5*(V1+H1)) MAE (kcal/mol) on unseen molecules:")
    print(hdr)
    for name in mol_order:
        sub = [e for e in entries if e["name"] == name]
        vals = [np.mean([abs(e["methods"][k]["err_mid1_kcal"]) for e in sub]) for k in mnames]
        print(f"{name:15s} | " + " | ".join(f"{v:14.3f}" for v in vals))

    # Self-verifying gating using exact bracket width W = E_var1 - E_H1 (0 ensembles, 0 extra Fock builds)
    gate_models = [
        k for k in mnames
        if k.startswith("delta_") and np.mean([abs(e["methods"][k]["err_var1_kcal"]) for e in entries]) < 100.0
    ]
    for gm in gate_models:
        print(f"\nSelf-verifying bracket-width gating on {gm} (fallback to warm SCF when W > tau):")
        pairs = [(e["methods"][gm], e["ref_cycles"]) for e in entries]
        for tau in [1e9, 100.0, 60.0, 40.0, 30.0, 20.0, 15.0]:
            errs_v, errs_m, fbs = [], [], []
            n_fb = 0
            for m, rcyc in pairs:
                w = m["bracket_width_kcal"]
                if w > tau:
                    errs_v.append(0.0)
                    errs_m.append(0.0)
                    wcyc = m["warm_cycles"] if m["warm_cycles"] > 0 else rcyc
                    fbs.append(m["base_fock_builds"] + wcyc)
                    n_fb += 1
                else:
                    errs_v.append(abs(m["err_var1_kcal"]))
                    errs_m.append(abs(m["err_mid1_kcal"]))
                    fbs.append(m["total_fock_builds_harris"])
            lbl = "none" if tau > 1e6 else f"{tau:4.0f}"
            print(
                f"  W > {lbl:>4s} kcal -> fallback={n_fb:2d}/{len(pairs)} "
                f"| V1 MAE={np.mean(errs_v):5.2f} (max={np.max(errs_v):5.2f}) "
                f"| Mid MAE={np.mean(errs_m):5.2f} (max={np.max(errs_m):5.2f}) kcal "
                f"| avg Fock#={np.mean(fbs):4.2f} vs {ref_cyc:.1f} ({ref_cyc/np.mean(fbs):.2f}x fewer)"
            )

    # Stratify medium vs large if large molecules (n_atoms >= 18) are present
    large = [e for e in entries if e["n_atoms"] >= 18]
    med = [e for e in entries if e["n_atoms"] < 18]
    if large:
        print(f"\nMedium unseen ({len(med)} geoms) vs Large unseen ({len(large)} eq mols, 20-24 atoms):")
        for k in mnames:
            ms_m = [e["methods"][k] for e in med]
            ms_l = [e["methods"][k] for e in large]
            print(
                f"  {k:24s} | med: V1={np.mean([abs(m['err_var1_kcal']) for m in ms_m]):6.2f}, "
                f"Mid={np.mean([abs(m['err_mid1_kcal']) for m in ms_m]):5.2f} | "
                f"large(4): V1={np.mean([abs(m['err_var1_kcal']) for m in ms_l]):6.2f}, "
                f"H1={np.mean([abs(m['err_harris1_kcal']) for m in ms_l]):6.2f}, "
                f"Mid={np.mean([abs(m['err_mid1_kcal']) for m in ms_l]):5.2f}, "
                f"Brk={np.mean([100.0 * m['bracket_contains_ref'] for m in ms_l]):3.0f}%"
            )

    # Equilibrium-only (geom_idx == 0) summary
    eq_med = [e for e in med if e["geom_idx"] == 0]
    print(f"\nEquilibrium-only ({len(eq_med)} medium unseen molecules) summary:")
    for k in mnames:
        if k in ("baseline_gwh", "direct_phys"):
            continue
        ms = [e["methods"][k] for e in eq_med]
        ms7 = [e["methods"][k] for e in eq_med if e["name"] != "uracil"]
        print(
            f"  {k:24s} | all-8: V1={np.mean([abs(m['err_var1_kcal']) for m in ms]):7.2f}, "
            f"Mid={np.mean([abs(m['err_mid1_kcal']) for m in ms]):6.2f} | "
            f"excl-uracil(7): V1={np.mean([abs(m['err_var1_kcal']) for m in ms7]):7.2f}, "
            f"Mid={np.mean([abs(m['err_mid1_kcal']) for m in ms7]):5.2f} kcal"
        )


if __name__ == "__main__":
    summarize_exp1()
    for p in sorted(list(RES_DIR.glob("exp2_*.json")) + list(RES_DIR.glob("exp3_*.json"))):
        if "wallclock" in p.name:
            continue
        summarize_exp2(p.name)
