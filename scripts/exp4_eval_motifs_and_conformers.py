"""Evaluate motif-trained B3LYP/def2-SVP models on:
  (1) All 8 medium unseen equilibrium + 4 large unseen drug/peptide molecules (testing bracket-width reduction on uracil & caffeine)
  (2) All 14 unseen conformers (8 alanine_dipeptide + 6 aspirin), reporting BOTH absolute Midpoint MAE
      AND relative conformational energy MAE (dE_conf = E_i - E_min) & Spearman rank correlation!

Run from repository root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 --with scipy \
        python scripts/exp4_eval_motifs_and_conformers.py \
        --data data/ml/delta_fock_b3lyp_motifs_def2svp.npz \
        --preds ml/runs/pred_b3lyp_motifs_minao.npz ml/runs/pred_b3lyp_motifs_dfjxc0.npz \
        --labels delta_b3lyp_motifs_minao delta_b3lyp_motifs_dfjxc0 \
        --workers 4 \
        --out ml/results/delta_fock/exp4_b3lyp_motifs_conformers.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto
from pyscf.scf import addons
from scipy.stats import spearmanr

KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O"}


def sym_orth(s: np.ndarray, thresh: float = 1e-8) -> np.ndarray:
    w, v = np.linalg.eigh(s)
    keep = w > thresh
    return (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T


def diag_fock(f: np.ndarray, x: np.ndarray, n_occ: int):
    fp = x.T @ f @ x
    eps, cp = np.linalg.eigh(fp)
    c = x @ cp
    p = 2.0 * (c[:, :n_occ] @ c[:, :n_occ].T)
    return eps, c, p


def make_mol(z: np.ndarray, pos_bohr: np.ndarray, basis: str) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = [(Z_TO_SYM[int(zi)], c * BOHR_TO_ANG) for zi, c in zip(z, pos_bohr)]
    mol.basis = basis
    mol.cart = False
    mol.verbose = 0
    mol.build()
    return mol


def eval_one_fock(mol, mf, s, h1e, x, e_nuc, e_ref, f_pred, base_fb: int):
    n_occ = mol.nelectron // 2
    eps1, c1, dm1 = diag_fock(f_pred, x, n_occ)
    vhf1 = mf.get_veff(mol, dm1)
    f1 = h1e + vhf1
    e_var1 = float(mf.energy_elec(dm=dm1, h1e=h1e, vhf=vhf1)[0] + e_nuc)
    _, _, dm2 = diag_fock(f1, x, n_occ)
    e_h1 = e_var1 + float(np.einsum("ij,ji->", dm2 - dm1, f1))
    e_mid1 = 0.5 * (e_var1 + e_h1)
    fps = f1 @ dm1 @ s
    comm_frob = float(np.linalg.norm(x.T @ (fps - fps.T) @ x))
    return {
        "total_fock_builds": base_fb + 1,
        "e_var1_eh": e_var1,
        "e_harris1_eh": e_h1,
        "e_mid1_eh": e_mid1,
        "err_var1_kcal": (e_var1 - e_ref) * KCAL,
        "err_harris1_kcal": (e_h1 - e_ref) * KCAL,
        "err_mid1_kcal": (e_mid1 - e_ref) * KCAL,
        "bracket_width_kcal": (e_var1 - e_h1) * KCAL,
        "bracket_contains_ref": bool(e_h1 - 1e-9 <= e_ref <= e_var1 + 1e-9),
        "comm1_frob": comm_frob,
    }


def _worker(task):
    e, basis, z, pos, preds_for_i = task
    mol = make_mol(z, pos, basis)
    mf = dft.RKS(mol)
    mf.xc = "B3LYP"
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 100
    # Use stored e_ref directly if we only need mf.get_veff — wait, mf.grids needs to build once;
    # calling mf.get_veff(mol, dm_minao) builds grids & ERIs without running 25 SCF cycles!
    e_ref = float(e["e_ref"])
    s = mf.get_ovlp()
    h1e = mf.get_hcore()
    x = sym_orth(s)
    e_nuc = float(mol.energy_nuc())

    dm_minao = mf.init_guess_by_minao(mol)
    f_minao = h1e + mf.get_veff(mol, dm_minao)

    mol_lo = make_mol(z, pos, "sto-3g")
    mf_lo = dft.RKS(mol_lo)
    mf_lo.xc = "B3LYP"
    mf_lo.conv_tol = 1e-7
    mf_lo.kernel()
    dm_sto3g = addons.project_dm_nr2nr(mol_lo, mf_lo.make_rdm1(), mol)
    f_sto3g = h1e + mf.get_veff(mol, dm_sto3g)

    out = {
        "baseline_minao": eval_one_fock(mol, mf, s, h1e, x, e_nuc, e_ref, f_minao, base_fb=1),
        "baseline_sto3g": eval_one_fock(mol, mf, s, h1e, x, e_nuc, e_ref, f_sto3g, base_fb=1),
    }
    for lbl, f_pred, base_kind in preds_for_i:
        base_fb = 1 if base_kind == "minao" else 0
        out[lbl] = eval_one_fock(mol, mf, s, h1e, x, e_nuc, e_ref, f_pred, base_fb=base_fb)

    return {
        "idx": e["idx"],
        "name": e["name"],
        "geom_idx": e["geom_idx"],
        "tag": e.get("tag", ""),
        "n_atoms": int(mol.natm),
        "n_ao": int(mol.nao),
        "e_ref_eh": e_ref,
        "ref_cycles": int(e["ref_cycles"]),
        "methods": out,
    }


def summarize_conformers(entries: list[dict], group_name: str, mnames: list[str]) -> dict:
    sub = [e for e in entries if e["name"] == group_name]
    if not sub:
        return {}
    e_refs = np.array([e["e_ref_eh"] for e in sub])
    rel_ref = (e_refs - e_refs.min()) * KCAL
    print(f"\n=== Relative Conformational Energies: {group_name} ({len(sub)} conformers, span={rel_ref.max():.2f} kcal/mol) ===")
    print(f"{'method':26s} | {'Fock#':>5s} | {'Abs Mid MAE':>11s} | {'Rel V1 MAE':>10s} | {'Rel Mid MAE':>11s} | {'Rel Mid max':>11s} | {'Spearman':>8s} | {'Mean W':>7s} | {'Brk%':>4s}")
    summary = {}
    for k in mnames:
        e_v = np.array([e["methods"][k]["e_var1_eh"] for e in sub])
        e_m = np.array([e["methods"][k]["e_mid1_eh"] for e in sub])
        rel_v = (e_v - e_v[np.argmin(e_refs)]) * KCAL
        rel_m = (e_m - e_m[np.argmin(e_refs)]) * KCAL
        # Pairwise relative error (reference-independent: mean |dE_pred - dE_ref| over all i < j, and vs lowest-energy conformer)
        err_rel_v = np.abs(rel_v - rel_ref)
        err_rel_m = np.abs(rel_m - rel_ref)
        # Centered relative error (removing constant offset: (E_pred - mean(E_pred)) - (E_ref - mean(E_ref)))
        c_rel_m = np.abs((e_m - e_m.mean()) * KCAL - (e_refs - e_refs.mean()) * KCAL)
        c_rel_v = np.abs((e_v - e_v.mean()) * KCAL - (e_refs - e_refs.mean()) * KCAL)
        rho = float(spearmanr(e_m, e_refs).statistic)
        abs_mid = float(np.mean([abs(e["methods"][k]["err_mid1_kcal"]) for e in sub]))
        mean_w = float(np.mean([e["methods"][k]["bracket_width_kcal"] for e in sub]))
        brk = float(np.mean([100.0 * e["methods"][k]["bracket_contains_ref"] for e in sub]))
        fb = sub[0]["methods"][k]["total_fock_builds"]
        print(
            f"{k:26s} | {fb:5d} | {abs_mid:11.2f} | {np.mean(c_rel_v):10.2f} | {np.mean(c_rel_m):11.2f} | {np.max(c_rel_m):11.2f} | {rho:8.4f} | {mean_w:7.1f} | {brk:3.0f}%"
        )
        summary[k] = {
            "fock_builds": fb,
            "abs_mid_mae_kcal": abs_mid,
            "rel_v1_centered_mae_kcal": float(np.mean(c_rel_v)),
            "rel_mid_centered_mae_kcal": float(np.mean(c_rel_m)),
            "rel_mid_centered_max_kcal": float(np.max(c_rel_m)),
            "rel_mid_vs_min_mae_kcal": float(np.mean(err_rel_m)),
            "spearman_rho": rho,
            "mean_bracket_width_kcal": mean_w,
            "bracket_pct": brk,
        }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--preds", type=Path, nargs="+", required=True)
    p.add_argument("--labels", type=str, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    basis = meta["basis"]

    pred_files = []
    for pf, lbl in zip(args.preds, args.labels):
        d = np.load(pf, allow_pickle=False)
        pmeta = json.loads(str(d["meta_json"]))
        pred_files.append((lbl, d, pmeta["ckpt_config"]))

    test_entries = [e for e in meta["entries"] if e["split"] == "test"]
    tasks = []
    for e in test_entries:
        i = e["idx"]
        p_i = [(lbl, d[f"f_pred_{i}"], cfg["base"]) for lbl, d, cfg in pred_files]
        tasks.append((e, basis, raw[f"z_{i}"], raw[f"pos_{i}"], p_i))

    t0 = time.perf_counter()
    results_entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(_worker, tasks):
            results_entries.append(rec)
            if rec["geom_idx"] == 0 or rec["geom_idx"] >= 100:
                mo = rec["methods"]
                parts = [f"{rec['name']:22s} {rec['tag']:10s}"]
                for k in ["baseline_sto3g"] + list(args.labels):
                    m = mo[k]
                    parts.append(f"{k[-10:]}: M={abs(m['err_mid1_kcal']):5.2f} W={m['bracket_width_kcal']:5.1f}")
                print(" | ".join(parts), flush=True)

    mnames = ["baseline_minao", "baseline_sto3g"] + list(args.labels)
    conf_summary = {
        "alanine_dipeptide_conf": summarize_conformers(results_entries, "alanine_dipeptide_conf", mnames),
        "aspirin_conf": summarize_conformers(results_entries, "aspirin_conf", mnames),
    }

    # Also summarize the 36 non-conformer test geometries (32 med + 4 large)
    std = [e for e in results_entries if e["geom_idx"] < 100]
    large = [e for e in std if e["n_atoms"] >= 18]
    print(f"\n=== Standard Unseen Test Split (32 medium + 4 large, B3LYP/{basis}) ===")
    for k in mnames:
        v_all = np.mean([abs(e["methods"][k]["err_var1_kcal"]) for e in std])
        m_all = np.mean([abs(e["methods"][k]["err_mid1_kcal"]) for e in std])
        m_lg = np.mean([abs(e["methods"][k]["err_mid1_kcal"]) for e in large])
        w_ur = [e["methods"][k]["bracket_width_kcal"] for e in std if e["name"] == "uracil" and e["geom_idx"] == 0][0]
        w_caf = [e["methods"][k]["bracket_width_kcal"] for e in large if e["name"] == "caffeine"][0]
        print(f"  {k:26s} | all-36: V1={v_all:5.2f}, Mid={m_all:5.2f} | large-4 Mid={m_lg:5.2f} | W(uracil)={w_ur:5.1f}, W(caffeine)={w_caf:5.1f}")

    out_obj = {
        "method": "b3lyp",
        "basis": basis,
        "conformer_summary": conf_summary,
        "entries": results_entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
