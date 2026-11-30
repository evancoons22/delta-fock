"""Benchmark second-order Newton-Raphson (PySCF mf.newton() / CIAH-SOSCF) vs DIIS
on bracket-gated fallback geometries in B3LYP/def2-SVP.

Measures:
  - Cold-start DIIS (from minao)
  - Warm-start DIIS from DeltaFockNet P1 (and P2 from Harris step)
  - Warm-start CIAH-SOSCF / mf.newton() from P1 (and P2)
Records macro-iterations, exact get_veff calls, inner response (vind) calls, and wall-clock seconds.

Run from repository root:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/exp4_newton_fallback.py \
        --data data/ml/delta_fock_b3lyp_rings_def2svp.npz \
        --pred ml/runs/pred_b3lyp_rings_dfjxc0.npz \
        --out ml/results/delta_fock/exp4_newton_fallback_b3lyp.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O"}
TARGET_MOLS = ["glycine", "pyridine", "uracil", "paracetamol", "aspirin", "alanine_dipeptide", "caffeine"]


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


def make_rks(mol: gto.Mole, xc: str = "B3LYP"):
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 80
    return mf


def run_counted_diis(mol: gto.Mole, xc: str, dm0: np.ndarray | None, reuse_from=None) -> dict:
    mf = make_rks(mol, xc)
    if reuse_from is not None:
        if getattr(reuse_from, "_eri", None) is not None:
            mf._eri = reuse_from._eri
        if hasattr(reuse_from, "grids") and getattr(reuse_from.grids, "weights", None) is not None:
            mf.grids = reuse_from.grids
    veff_calls = [0]
    orig_veff = mf.get_veff

    def counted_veff(*a, **kw):
        veff_calls[0] += 1
        return orig_veff(*a, **kw)

    mf.get_veff = counted_veff
    t0 = time.perf_counter()
    e = float(mf.kernel(dm0=dm0)) if dm0 is not None else float(mf.kernel())
    dt = time.perf_counter() - t0
    return {
        "converged": bool(mf.converged),
        "energy": e,
        "cycles": int(mf.cycles),
        "veff_calls": veff_calls[0],
        "resp_calls": 0,
        "seconds": dt,
        "mf": mf,
    }


def run_counted_newton(
    mol: gto.Mole, xc: str, dm0: np.ndarray, reuse_from=None,
    ah_conv_tol: float = 1e-12, max_cycle_micro: int = 8,
) -> dict:
    mf_base = make_rks(mol, xc)
    if reuse_from is not None:
        if getattr(reuse_from, "_eri", None) is not None:
            mf_base._eri = reuse_from._eri
        if hasattr(reuse_from, "grids") and getattr(reuse_from.grids, "weights", None) is not None:
            mf_base.grids = reuse_from.grids
    veff_calls = [0]
    resp_calls = [0]
    orig_veff = mf_base.get_veff
    orig_gen_resp = mf_base.gen_response

    def counted_veff(*a, **kw):
        veff_calls[0] += 1
        return orig_veff(*a, **kw)

    def counted_gen_resp(*a, **kw):
        vind = orig_gen_resp(*a, **kw)

        def wrapped_vind(dm1):
            if isinstance(dm1, np.ndarray) and dm1.ndim == 3:
                resp_calls[0] += dm1.shape[0]
            elif isinstance(dm1, (list, tuple)):
                resp_calls[0] += len(dm1)
            else:
                resp_calls[0] += 1
            return vind(dm1)

        return wrapped_vind

    mf_base.get_veff = counted_veff
    mf_base.gen_response = counted_gen_resp

    mf_soscf = mf_base.newton()
    mf_soscf.conv_tol = 1e-9
    mf_soscf.conv_tol_grad = 1e-5
    mf_soscf.max_cycle = 12
    mf_soscf.max_cycle_micro = max_cycle_micro
    mf_soscf.ah_conv_tol = ah_conv_tol

    macro_iters = [0]

    def cb(envs):
        macro_iters[0] += 1

    mf_soscf.callback = cb

    t0 = time.perf_counter()
    e = float(mf_soscf.kernel(dm0=dm0))
    dt = time.perf_counter() - t0
    return {
        "converged": bool(mf_soscf.converged),
        "energy": e,
        "macro_iters": macro_iters[0],
        "veff_calls": veff_calls[0],
        "resp_calls": resp_calls[0],
        "total_fock_like": veff_calls[0] + resp_calls[0],
        "seconds": dt,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    pred = np.load(args.pred, allow_pickle=False)
    basis = meta["basis"]

    by_name = {}
    for e in meta["entries"]:
        if e["split"] == "test" and e["geom_idx"] == 0 and e["name"] in TARGET_MOLS:
            by_name[e["name"]] = e

    rows = []
    print(f"Second-order Newton (CIAH-SOSCF) vs DIIS fallback benchmark (B3LYP/{basis})\n", flush=True)
    for name in TARGET_MOLS:
        if name not in by_name:
            continue
        e = by_name[name]
        i = e["idx"]
        mol = make_mol(raw[f"z_{i}"], raw[f"pos_{i}"], basis)
        n_occ = mol.nelectron // 2
        f_pred = pred[f"f_pred_{i}"]

        # 1. Cold-start DIIS (from minao)
        r_cold = run_counted_diis(mol, "B3LYP", dm0=None)
        mf_ref = r_cold.pop("mf")
        e_ref = r_cold["energy"]

        # Build P1 and P2 (the 1-Fock bracket check already done before fallback)
        s = mf_ref.get_ovlp()
        h1e = mf_ref.get_hcore()
        x = sym_orth(s)
        _, _, dm1 = diag_fock(f_pred, x, n_occ)
        vhf1 = mf_ref.get_veff(mol, dm1)
        f1 = h1e + vhf1
        e_var1 = float(mf_ref.energy_elec(dm=dm1, h1e=h1e, vhf=vhf1)[0] + mol.energy_nuc())
        _, _, dm2 = diag_fock(f1, x, n_occ)
        e_h1 = e_var1 + float(np.einsum("ij,ji->", dm2 - dm1, f1))
        w_kcal = (e_var1 - e_h1) * KCAL

        # 2. Warm-start DIIS from P1 and P2 (reusing cached grids/ERIs from the bracket check)
        r_diis_p1 = run_counted_diis(mol, "B3LYP", dm0=dm1, reuse_from=mf_ref)
        r_diis_p1.pop("mf")
        r_diis_p2 = run_counted_diis(mol, "B3LYP", dm0=dm2, reuse_from=mf_ref)
        r_diis_p2.pop("mf")

        # 3. Warm-start Newton/SOSCF (PySCF default CIAH) from P1
        r_newt_p1 = run_counted_newton(mol, "B3LYP", dm0=dm1, reuse_from=mf_ref, ah_conv_tol=1e-12, max_cycle_micro=8)

        for rec in (r_diis_p1, r_diis_p2, r_newt_p1):
            rec["err_eh"] = float(abs(rec["energy"] - e_ref))

        row = {
            "name": name,
            "n_atoms": int(mol.natm),
            "n_ao": int(mol.nao),
            "bracket_width_kcal": w_kcal,
            "cold_diis": r_cold,
            "warm_diis_p1": r_diis_p1,
            "warm_diis_p2": r_diis_p2,
            "warm_newton_p1": r_newt_p1,
            "newton_p1_vs_warm_diis_speedup": r_diis_p1["seconds"] / r_newt_p1["seconds"],
            "newton_p1_vs_cold_diis_speedup": r_cold["seconds"] / r_newt_p1["seconds"],
            "warm_diis_p1_vs_cold_speedup": r_cold["seconds"] / r_diis_p1["seconds"],
        }
        rows.append(row)
        print(
            f"{name:17s} ({mol.nao:3d} AO, W={w_kcal:5.1f}) | "
            f"cold DIIS: {r_cold['cycles']:2d}c {r_cold['seconds']:6.2f}s | "
            f"warm DIIS(P1/P2): {r_diis_p1['cycles']:2d}/{r_diis_p2['cycles']:2d}c {r_diis_p1['seconds']:6.2f}/{r_diis_p2['seconds']:6.2f}s | "
            f"Newt(P1): {r_newt_p1['macro_iters']:2d}m({r_newt_p1['veff_calls']}v+{r_newt_p1['resp_calls']}r) {r_newt_p1['seconds']:6.2f}s "
            f"(vs warm DIIS={row['newton_p1_vs_warm_diis_speedup']:.2f}x, vs cold={row['newton_p1_vs_cold_diis_speedup']:.2f}x)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"method": "b3lyp", "basis": basis, "molecules": rows}, indent=2))
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
