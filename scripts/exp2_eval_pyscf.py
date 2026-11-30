"""Exact PySCF evaluation of predicted Fock/KS matrices on unseen larger molecules.

Run from repository root:
    OMP_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/exp2_eval_pyscf.py \
        --data data/ml/delta_fock_pbe_def2svp.npz \
        --preds ml/runs/pred_pbe_gwh_phys.npz ml/runs/pred_pbe_minao_phys.npz \
        --labels delta_gwh_phys delta_minao_phys \
        --out ml/results/delta_fock/exp2_pbe_def2svp.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import df, dft, gto, scf
from pyscf.scf import addons

KCAL = 627.5094740631
EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}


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


def dipole_vec(mol: gto.Mole, dm: np.ndarray) -> np.ndarray:
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    el_dip = np.einsum("xij,ji->x", ao_dip, dm)
    nuc_dip = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    return nuc_dip - el_dip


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


def eval_fock_prediction(
    mol: gto.Mole, mf, method: str, s: np.ndarray, h1e: np.ndarray, x: np.ndarray,
    e_nuc: float, e_ref: float, dm_ref: np.ndarray, dip_ref: np.ndarray, gap_ref: float,
    f_pred: np.ndarray, base_fock_builds: int, prep_s: float,
) -> dict:
    """Evaluate a predicted Fock matrix F_pred:
    - 0 extra Fock builds: diagonalize F_pred -> P1 (orbitals, dipole, HOMO-LUMO gap, density error)
    - 1 extra Fock build:  build F1 = F(P1) -> exact E_var[P1], exact E_H[P1], exact commutator & PT2 error bound
    - Warm SCF:            full SCF starting from P1
    """
    n_occ = mol.nelectron // 2
    t_d0 = time.perf_counter()
    eps1, c1, dm1 = diag_fock(f_pred, x, n_occ)
    t_diag = time.perf_counter() - t_d0

    dip1 = dipole_vec(mol, dm1)
    gap1 = float(eps1[n_occ] - eps1[n_occ - 1])
    dm1_err = float(np.linalg.norm(dm1 - dm_ref))

    # 1 Fock build on P1
    t_f0 = time.perf_counter()
    vhf1 = mf.get_veff(mol, dm1)
    f1 = h1e + vhf1
    e_var1 = float(mf.energy_elec(dm=dm1, h1e=h1e, vhf=vhf1)[0] + e_nuc)
    eps2, c2, dm2 = diag_fock(f1, x, n_occ)
    e_harris1 = e_var1 + float(np.einsum("ij,ji->", dm2 - dm1, f1))
    t_fock1 = time.perf_counter() - t_f0

    dip2 = dipole_vec(mol, dm2)
    gap2 = float(eps2[n_occ] - eps2[n_occ - 1])

    # Exact commutator & analytic PT2 error bound at P1 (free from F1)
    fps = f1 @ dm1 @ s
    comm_orth = x.T @ (fps - fps.T) @ x
    comm_frob = float(np.linalg.norm(comm_orth))
    comm_max = float(np.max(np.abs(comm_orth)))

    c_occ = c1[:, :n_occ]
    c_vir = c1[:, n_occ:]
    f_vo = c_vir.T @ f1 @ c_occ
    denom = np.maximum(eps1[n_occ:, None] - eps1[None, :n_occ], 0.02)
    pt2_est = float(2.0 * np.sum((f_vo ** 2) / denom)) * KCAL

    # Warm-started SCF from P1 (reusing integrals/grid); skip full warm SCF if guess is catastrophic (>500 kcal)
    if abs(e_var1 - e_ref) * KCAL > 500.0:
        warm_cycles = 0
        t_warm = 0.0
    else:
        mf_w = make_mf(mol, method)
        mf_w.max_cycle = 40
        if getattr(mf, "_eri", None) is not None:
            mf_w._eri = mf._eri
        if hasattr(mf, "grids") and getattr(mf.grids, "weights", None) is not None:
            mf_w.grids = mf.grids
        t_w0 = time.perf_counter()
        mf_w.kernel(dm0=dm1)
        t_warm = time.perf_counter() - t_w0
        warm_cycles = int(mf_w.cycles)

    return {
        "base_fock_builds": base_fock_builds,
        "total_fock_builds_harris": base_fock_builds + 1,
        "prep_s": prep_s,
        "diag_s": t_diag,
        "fock1_s": t_fock1,
        "warm_cycles": warm_cycles,
        "warm_scf_s": t_warm,
        "dm1_frob_err": dm1_err,
        "dip1_err_au": float(np.linalg.norm(dip1 - dip_ref)),
        "gap1_err_ev": abs(gap1 - gap_ref) * EV,
        "dip2_err_au": float(np.linalg.norm(dip2 - dip_ref)),
        "gap2_err_ev": abs(gap2 - gap_ref) * EV,
        "err_var1_kcal": (e_var1 - e_ref) * KCAL,
        "err_harris1_kcal": (e_harris1 - e_ref) * KCAL,
        "err_mid1_kcal": (0.5 * (e_var1 + e_harris1) - e_ref) * KCAL,
        "bracket_width_kcal": (e_var1 - e_harris1) * KCAL,
        "bracket_contains_ref": bool(e_harris1 - 1e-9 <= e_ref <= e_var1 + 1e-9),
        "comm1_frob": comm_frob,
        "comm1_max": comm_max,
        "pt2_est1_kcal": pt2_est,
    }


def _eval_one_entry(task):
    e, method, basis, z, pos, f_gwh, preds_for_i = task
    mol = make_mol(z, pos, basis)
    mf = make_mf(mol, method)
    t0 = time.perf_counter()
    e_ref = float(mf.kernel())
    t_ref = time.perf_counter() - t0
    s = mf.get_ovlp()
    h1e = mf.get_hcore()
    x = sym_orth(s)
    e_nuc = float(mol.energy_nuc())
    n_occ = mol.nelectron // 2
    dm_ref = mf.make_rdm1()
    dip_ref = dipole_vec(mol, dm_ref)
    gap_ref = float(mf.mo_energy[n_occ] - mf.mo_energy[n_occ - 1])

    t_m0 = time.perf_counter()
    dm_minao = mf.init_guess_by_minao(mol)
    f_minao = h1e + mf.get_veff(mol, dm_minao)
    t_minao_f = time.perf_counter() - t_m0

    t_s0 = time.perf_counter()
    mol_lo = make_mol(z, pos, "sto-3g")
    mf_lo = make_mf(mol_lo, method)
    mf_lo.conv_tol = 1e-7
    mf_lo.kernel()
    dm_sto3g = addons.project_dm_nr2nr(mol_lo, mf_lo.make_rdm1(), mol)
    f_sto3g = h1e + mf.get_veff(mol, dm_sto3g)
    t_sto3g_f = time.perf_counter() - t_s0

    t_j0 = time.perf_counter()
    aux = df.make_auxbasis(mol, mp2fit=False)
    vj_df = df.DF(mol, auxbasis=aux).get_jk(dm_minao, with_j=True, with_k=False)[0]
    _ = h1e + vj_df
    t_dfj0_f = time.perf_counter() - t_j0

    t_xc0 = time.perf_counter()
    mf0 = dft.RKS(mol)
    mf0.xc = "PBE"
    mf0.grids.level = 0
    _ = h1e + vj_df + mf0._numint.nr_rks(mol, mf0.grids, "PBE", dm_minao)[2]
    t_dfjxc0_f = t_dfj0_f + (time.perf_counter() - t_xc0)

    methods_out = {
        "baseline_gwh": eval_fock_prediction(
            mol, mf, method, s, h1e, x, e_nuc, e_ref, dm_ref, dip_ref, gap_ref,
            f_gwh, base_fock_builds=0, prep_s=0.0,
        ),
        "baseline_minao": eval_fock_prediction(
            mol, mf, method, s, h1e, x, e_nuc, e_ref, dm_ref, dip_ref, gap_ref,
            f_minao, base_fock_builds=1, prep_s=t_minao_f,
        ),
        "baseline_sto3g": eval_fock_prediction(
            mol, mf, method, s, h1e, x, e_nuc, e_ref, dm_ref, dip_ref, gap_ref,
            f_sto3g, base_fock_builds=1, prep_s=t_sto3g_f,
        ),
    }

    for lbl, f_pred, base_kind, t_inf in preds_for_i:
        base_fb = 1 if base_kind == "minao" else 0
        extra_t = (
            t_minao_f if base_kind == "minao"
            else (t_dfj0_f if base_kind == "df_j0" else (t_dfjxc0_f if base_kind == "df_jxc0" else 0.0))
        )
        prep = t_inf + extra_t
        methods_out[lbl] = eval_fock_prediction(
            mol, mf, method, s, h1e, x, e_nuc, e_ref, dm_ref, dip_ref, gap_ref,
            f_pred, base_fock_builds=base_fb, prep_s=prep,
        )

    return {
        "idx": e["idx"],
        "name": e["name"],
        "geom_idx": e["geom_idx"],
        "n_atoms": int(mol.natm),
        "n_basis": int(mol.nao),
        "ref_cycles": int(mf.cycles),
        "ref_s": t_ref,
        "methods": methods_out,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--preds", type=Path, nargs="+", required=True)
    p.add_argument("--labels", type=str, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert len(args.preds) == len(args.labels)

    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    method, basis = meta["method"], meta["basis"]
    pred_files = []
    for pf, lbl in zip(args.preds, args.labels):
        d = np.load(pf, allow_pickle=False)
        pmeta = json.loads(str(d["meta_json"]))
        ptimes = json.loads(str(d["infer_times_json"]))
        pred_files.append((lbl, d, pmeta["ckpt_config"], ptimes))

    test_entries = [e for e in meta["entries"] if e["split"] == "test"]
    tasks = []
    for e in test_entries:
        i = e["idx"]
        preds_for_i = []
        for lbl, d, cfg, ptimes in pred_files:
            preds_for_i.append((lbl, d[f"f_pred_{i}"], cfg["base"], float(ptimes[str(i)])))
        tasks.append((e, method, basis, raw[f"z_{i}"], raw[f"pos_{i}"], raw[f"f_gwh_{i}"], preds_for_i))

    t0 = time.perf_counter()
    results = {"method": method, "basis": basis, "entries": []}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(_eval_one_entry, tasks):
            results["entries"].append(rec)
            if rec["geom_idx"] == 0:
                mo = rec["methods"]
                parts = [f"{rec['name']:14s} (nao={rec['n_basis']:3d}, cyc={rec['ref_cycles']:2d}, {time.perf_counter()-t0:4.0f}s)"]
                for k in ["baseline_minao", "baseline_sto3g"] + list(args.labels):
                    m = mo[k]
                    parts.append(f"{k}: V={abs(m['err_var1_kcal']):5.2f} H={abs(m['err_harris1_kcal']):5.2f} M={abs(m['err_mid1_kcal']):5.2f}")
                print(" | ".join(parts), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
