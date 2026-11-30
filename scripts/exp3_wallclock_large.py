"""Cold-start single-molecule wall-clock benchmark on large unseen molecules (20-24 atoms).

Unlike exp2_eval_pyscf.py (which evaluates in parallel workers and reuses the reference mf object's
cached integrals/grids), this script runs sequentially with fresh PySCF RKS objects per method so
all cold-start overhead (grid setup, integral setup, DF-J0 build, ML inference, diagonalization,
and exact B3LYP Fock builds) is included honestly.

Run from repository root on an idle machine:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/exp3_wallclock_large.py \
        --data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
        --pred-dfj0 ml/runs/pred_b3lyp_rings_dfj0.npz \
        --pred-minao ml/runs/pred_b3lyp_rings_minao.npz \
        --out ml/results/delta_fock/exp3_wallclock_large_b3lyp.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto, scf
from pyscf.scf import addons

KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
LARGE_NAMES = {"paracetamol", "aspirin", "alanine_dipeptide", "caffeine"}


def sym_orth(s: np.ndarray, thresh: float = 1e-8) -> np.ndarray:
    w, v = np.linalg.eigh(s)
    keep = w > thresh
    return (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T


def diag_fock(f: np.ndarray, x: np.ndarray, n_occ: int):
    fp = x.T @ f @ x
    eps, cp = np.linalg.eigh(fp)
    c = x @ cp
    c_occ = c[:, :n_occ]
    p = 2.0 * (c_occ @ c_occ.T)
    return eps, c, p


def make_mol(z: np.ndarray, pos_bohr: np.ndarray, basis: str) -> gto.Mole:
    xyz_ang = pos_bohr * BOHR_TO_ANG
    mol = gto.Mole()
    mol.atom = [(Z_TO_SYM[int(zi)], c) for zi, c in zip(z, xyz_ang)]
    mol.basis = basis
    mol.cart = False
    mol.verbose = 0
    mol.build()
    return mol


def make_mf(mol: gto.Mole, method: str):
    if method == "rhf":
        mf = scf.RHF(mol)
    elif method == "pbe":
        mf = dft.RKS(mol)
        mf.xc = "PBE"
    elif method == "b3lyp":
        mf = dft.RKS(mol)
        mf.xc = "B3LYP"
    else:
        raise ValueError(method)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 100
    return mf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pred-dfjxc0", type=Path, required=True)
    p.add_argument("--pred-minao", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    method, basis = meta["method"], meta["basis"]

    d_dfjxc0 = np.load(args.pred_dfjxc0, allow_pickle=False)
    t_inf_dfjxc0 = json.loads(str(d_dfjxc0["infer_times_json"]))
    d_minao = np.load(args.pred_minao, allow_pickle=False)
    t_inf_minao = json.loads(str(d_minao["infer_times_json"]))

    entries = [e for e in meta["entries"] if e["split"] == "test" and e["name"] in LARGE_NAMES]
    out_rows = []
    print(f"Cold-start wall-clock benchmark ({method.upper()}/{basis}) on {len(entries)} large molecules\n", flush=True)

    for e in entries:
        i = e["idx"]
        name = e["name"]
        z = raw[f"z_{i}"]
        pos = raw[f"pos_{i}"]
        f_pred_dfjxc0 = d_dfjxc0[f"f_pred_{i}"]
        f_pred_minao = d_minao[f"f_pred_{i}"]
        inf_dfjxc0_s = float(t_inf_dfjxc0[str(i)])
        inf_minao_s = float(t_inf_minao[str(i)])

        # 1. Cold-start full SCF reference
        t0 = time.perf_counter()
        mol_ref = make_mol(z, pos, basis)
        mf_ref = make_mf(mol_ref, method)
        e_ref = float(mf_ref.kernel())
        t_full_scf = time.perf_counter() - t0
        ref_cycles = int(mf_ref.cycles)
        n_occ = mol_ref.nelectron // 2
        n_ao = int(mol_ref.nao)
        n_atoms = int(mol_ref.natm)

        # 2. Cold-start delta_dfjxc0 (0 target Fock builds for anchor + 1 target Fock build for E_var/E_H)
        t0 = time.perf_counter()
        mol_j = make_mol(z, pos, basis)
        mf_j = make_mf(mol_j, method)
        s_j = mf_j.get_ovlp()
        h1e_j = mf_j.get_hcore()
        e_nuc_j = float(mol_j.energy_nuc())
        x_j = sym_orth(s_j)
        dm0_j = mf_j.init_guess_by_minao(mol_j)
        aux = df.make_auxbasis(mol_j, mp2fit=False)
        vj_df = df.DF(mol_j, auxbasis=aux).get_jk(dm0_j, with_j=True, with_k=False)[0]
        mf0_j = dft.RKS(mol_j)
        mf0_j.xc = "PBE"
        mf0_j.grids.level = 0
        vxc0_j = mf0_j._numint.nr_rks(mol_j, mf0_j.grids, "PBE", dm0_j)[2]
        _ = h1e_j + vj_df + vxc0_j
        t_anchor_dfjxc0 = time.perf_counter() - t0
        t_d0 = time.perf_counter()
        _, _, dm1_j = diag_fock(f_pred_dfjxc0, x_j, n_occ)
        vhf1_j = mf_j.get_veff(mol_j, dm1_j)
        f1_j = h1e_j + vhf1_j
        e_var1_j = float(mf_j.energy_elec(dm=dm1_j, h1e=h1e_j, vhf=vhf1_j)[0] + e_nuc_j)
        _, _, dm2_j = diag_fock(f1_j, x_j, n_occ)
        e_h1_j = e_var1_j + float(np.einsum("ij,ji->", dm2_j - dm1_j, f1_j))
        t_eval_dfjxc0 = time.perf_counter() - t_d0
        t_dfjxc0_total = t_anchor_dfjxc0 + inf_dfjxc0_s + t_eval_dfjxc0

        # 3. Cold-start delta_minao (1 target Fock build for anchor + 1 target Fock build for E_var/E_H)
        t0 = time.perf_counter()
        mol_m = make_mol(z, pos, basis)
        mf_m = make_mf(mol_m, method)
        s_m = mf_m.get_ovlp()
        h1e_m = mf_m.get_hcore()
        e_nuc_m = float(mol_m.energy_nuc())
        x_m = sym_orth(s_m)
        dm0_m = mf_m.init_guess_by_minao(mol_m)
        _ = h1e_m + mf_m.get_veff(mol_m, dm0_m)
        t_anchor_minao = time.perf_counter() - t0
        t_d0 = time.perf_counter()
        _, _, dm1_m = diag_fock(f_pred_minao, x_m, n_occ)
        vhf1_m = mf_m.get_veff(mol_m, dm1_m)
        f1_m = h1e_m + vhf1_m
        e_var1_m = float(mf_m.energy_elec(dm=dm1_m, h1e=h1e_m, vhf=vhf1_m)[0] + e_nuc_m)
        _, _, dm2_m = diag_fock(f1_m, x_m, n_occ)
        e_h1_m = e_var1_m + float(np.einsum("ij,ji->", dm2_m - dm1_m, f1_m))
        t_eval_minao = time.perf_counter() - t_d0
        t_minao_total = t_anchor_minao + inf_minao_s + t_eval_minao

        # 4. Cold-start baseline sto3g_proj (STO-3G SCF + 1 target Fock build for F_sto3g + 1 target Fock build for E_var/E_H)
        t0 = time.perf_counter()
        mol_s = make_mol(z, pos, basis)
        mf_s = make_mf(mol_s, method)
        s_s = mf_s.get_ovlp()
        h1e_s = mf_s.get_hcore()
        e_nuc_s = float(mol_s.energy_nuc())
        x_s = sym_orth(s_s)
        mol_lo = make_mol(z, pos, "sto-3g")
        mf_lo = make_mf(mol_lo, method)
        mf_lo.conv_tol = 1e-7
        mf_lo.kernel()
        dm_lo = addons.project_dm_nr2nr(mol_lo, mf_lo.make_rdm1(), mol_s)
        f0_s = h1e_s + mf_s.get_veff(mol_s, dm_lo)
        _, _, dm1_s = diag_fock(f0_s, x_s, n_occ)
        vhf1_s = mf_s.get_veff(mol_s, dm1_s)
        f1_s = h1e_s + vhf1_s
        e_var1_s = float(mf_s.energy_elec(dm=dm1_s, h1e=h1e_s, vhf=vhf1_s)[0] + e_nuc_s)
        _, _, dm2_s = diag_fock(f1_s, x_s, n_occ)
        e_h1_s = e_var1_s + float(np.einsum("ij,ji->", dm2_s - dm1_s, f1_s))
        t_sto3g_total = time.perf_counter() - t0

        row = {
            "name": name,
            "n_atoms": n_atoms,
            "n_ao": n_ao,
            "ref_cycles": ref_cycles,
            "full_scf_s": t_full_scf,
            "dfjxc0": {
                "anchor_s": t_anchor_dfjxc0,
                "infer_s": inf_dfjxc0_s,
                "eval_1fock_s": t_eval_dfjxc0,
                "total_s": t_dfjxc0_total,
                "speedup": t_full_scf / t_dfjxc0_total,
                "err_var1_kcal": (e_var1_j - e_ref) * KCAL,
                "err_harris1_kcal": (e_h1_j - e_ref) * KCAL,
                "err_mid1_kcal": (0.5 * (e_var1_j + e_h1_j) - e_ref) * KCAL,
                "bracket_width_kcal": (e_var1_j - e_h1_j) * KCAL,
                "bracket_contains_ref": bool(e_h1_j - 1e-9 <= e_ref <= e_var1_j + 1e-9),
            },
            "minao": {
                "anchor_s": t_anchor_minao,
                "infer_s": inf_minao_s,
                "eval_1fock_s": t_eval_minao,
                "total_s": t_minao_total,
                "speedup": t_full_scf / t_minao_total,
                "err_var1_kcal": (e_var1_m - e_ref) * KCAL,
                "err_harris1_kcal": (e_h1_m - e_ref) * KCAL,
                "err_mid1_kcal": (0.5 * (e_var1_m + e_h1_m) - e_ref) * KCAL,
                "bracket_width_kcal": (e_var1_m - e_h1_m) * KCAL,
                "bracket_contains_ref": bool(e_h1_m - 1e-9 <= e_ref <= e_var1_m + 1e-9),
            },
            "sto3g_proj": {
                "total_s": t_sto3g_total,
                "speedup": t_full_scf / t_sto3g_total,
                "err_var1_kcal": (e_var1_s - e_ref) * KCAL,
                "err_harris1_kcal": (e_h1_s - e_ref) * KCAL,
                "err_mid1_kcal": (0.5 * (e_var1_s + e_h1_s) - e_ref) * KCAL,
                "bracket_width_kcal": (e_var1_s - e_h1_s) * KCAL,
                "bracket_contains_ref": bool(e_h1_s - 1e-9 <= e_ref <= e_var1_s + 1e-9),
            },
        }
        out_rows.append(row)
        print(
            f"{name:18s} ({n_atoms:2d} at, {n_ao:3d} AO, {ref_cycles:2d} cyc) | "
            f"SCF={t_full_scf:5.2f}s | "
            f"DF-JXC0={t_dfjxc0_total:4.2f}s ({row['dfjxc0']['speedup']:4.2f}x, Mid={abs(row['dfjxc0']['err_mid1_kcal']):5.2f} kcal, W={row['dfjxc0']['bracket_width_kcal']:5.1f}) | "
            f"minao={t_minao_total:4.2f}s ({row['minao']['speedup']:4.2f}x, Mid={abs(row['minao']['err_mid1_kcal']):5.2f} kcal, W={row['minao']['bracket_width_kcal']:5.1f}) | "
            f"sto3g={t_sto3g_total:4.2f}s ({row['sto3g_proj']['speedup']:4.2f}x, Mid={abs(row['sto3g_proj']['err_mid1_kcal']):5.2f} kcal)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"method": method, "basis": basis, "molecules": out_rows}, indent=2))
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
