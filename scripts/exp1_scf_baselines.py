"""Experiment 1: Zero-ML electronic baselines, Harris-Foulkes accuracy, and commutator error bounds.

Run from repository root:
    OMP_NUM_THREADS=4 uv run --isolated --python 3.12 --with pyscf==2.11.0 python scripts/exp1_scf_baselines.py

Writes raw results to ml/results/delta_fock/exp1_baselines.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.scf import addons

KCAL = 627.5094740631
ROOT = Path(__file__).resolve().parent.parent
MOL_DIR = ROOT / "data" / "molecules"
OUT_PATH = ROOT / "ml" / "results" / "delta_fock" / "exp1_baselines.json"

# Standard neutral closed-shell organics from data/molecules/ (H, C, N, O, F)
REPO_MOLECULES = [
    "h2o", "nh3", "ch4", "hf", "hcn", "co", "co2", "c2h2", "formaldehyde",
    "ch2nh", "ch3f", "ethylene", "h2o2", "ch3oh", "n2h4", "c2h6", "ch3nh2",
    "formic_acid", "formamide", "acetonitrile", "acetaldehyde", "ethanol",
    "dimethyl_ether", "acetic_acid", "acetamide", "acetone", "propane", "benzene",
]

# Extra larger closed-shell organics to measure scaling where SCF wall time matters.
EXTRA_MOLECULES = {
    "glycine": """
        N -1.3519  0.0721  0.0000
        C -0.0566 -0.5917  0.0000
        C  1.1066  0.3718  0.0000
        O  1.0061  1.5844  0.0000
        O  2.2663 -0.2966  0.0000
        H -1.4480  0.6800  0.8065
        H -1.4480  0.6800 -0.8065
        H  0.0252 -1.2392  0.8810
        H  0.0252 -1.2392 -0.8810
        H  2.9570  0.3788  0.0000
    """,
    "pyridine": """
        N  0.0000  1.4160  0.0000
        C  1.1422  0.7204  0.0000
        C  1.1965 -0.6725  0.0000
        C  0.0000 -1.3849  0.0000
        C -1.1965 -0.6725  0.0000
        C -1.1422  0.7204  0.0000
        H  2.0604  1.2981  0.0000
        H  2.1558 -1.1802  0.0000
        H  0.0000 -2.4701  0.0000
        H -2.1558 -1.1802  0.0000
        H -2.0604  1.2981  0.0000
    """,
    "uracil": """
        N -1.2194 -0.6845  0.0000
        C -1.2587  0.6929  0.0000
        N -0.0258  1.3095  0.0000
        C  1.2367  0.6997  0.0000
        C  1.1489 -0.7510  0.0000
        C -0.0566 -1.3666  0.0000
        O -2.3093  1.3098  0.0000
        O  2.2662  1.3511  0.0000
        H -2.1038 -1.1753  0.0000
        H -0.0445  2.3227  0.0000
        H  2.0757 -1.3128  0.0000
        H -0.1570 -2.4460  0.0000
    """,
}


def load_xyz(path: Path) -> str:
    lines = path.read_text().strip().splitlines()
    return "\n".join(lines[2:])


def make_mol(name: str, basis: str) -> gto.Mole:
    atom = EXTRA_MOLECULES[name] if name in EXTRA_MOLECULES else load_xyz(MOL_DIR / f"{name}.xyz")
    mol = gto.Mole()
    mol.atom = atom
    mol.basis = basis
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


def dipole_norm(mol: gto.Mole, dm: np.ndarray) -> np.ndarray:
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    el_dip = np.einsum("xij,ji->x", ao_dip, dm)
    nuc_dip = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    return nuc_dip - el_dip  # atomic units


def eval_guess(mol: gto.Mole, mf, method: str, s: np.ndarray, h1e: np.ndarray,
               x: np.ndarray, e_nuc: float, e_ref: float, dip_ref: np.ndarray,
               gap_ref: float, dm0: np.ndarray, is_idempotent: bool,
               prep_sec: float = 0.0) -> dict:
    n_occ = mol.nelectron // 2
    t0 = time.perf_counter()
    vhf0 = mf.get_veff(mol, dm0)
    f0 = h1e + vhf0
    e_var0 = float(mf.energy_elec(dm=dm0, h1e=h1e, vhf=vhf0)[0] + e_nuc)
    eps1, c1, dm1 = diag_fock(f0, x, n_occ)
    # Exact Harris-Foulkes functional (valid for both RHF and pure/hybrid KS-DFT):
    # E_H[P0] = E_tot[P0] + Tr[(P1 - P0) F(P0)]
    e_harris0 = e_var0 + float(np.einsum("ij,ji->", dm1 - dm0, f0))
    t_one_step = time.perf_counter() - t0

    # Commutator and PT2 error estimator at P0 (when idempotent) or P1 (using F0 as proxy, and exact F1)
    # Compute exact F1 = F(P1) so we can evaluate exact variational E[P1], Harris E_H[P1],
    # and the exact self-verifying commutator/PT2 error bound for an idempotent density P1.
    vhf1 = mf.get_veff(mol, dm1)
    f1 = h1e + vhf1
    e_var1 = float(mf.energy_elec(dm=dm1, h1e=h1e, vhf=vhf1)[0] + e_nuc)
    eps2, c2, dm2 = diag_fock(f1, x, n_occ)
    e_harris1 = e_var1 + float(np.einsum("ij,ji->", dm2 - dm1, f1))

    # Exact commutator & uncoupled PT2 error estimator at idempotent P1 (cost: 1 Fock build on P1)
    fps = f1 @ dm1 @ s
    comm_orth = x.T @ (fps - fps.T) @ x
    comm_max = float(np.max(np.abs(comm_orth)))
    comm_frob = float(np.linalg.norm(comm_orth))

    c_occ = c1[:, :n_occ]
    c_vir = c1[:, n_occ:]
    f_vo = c_vir.T @ f1 @ c_occ  # (n_vir, n_occ)
    denom = eps1[n_occ:, None] - eps1[None, :n_occ]
    # Uncoupled 2nd-order energy lowering estimate: 2 * sum_{ai} |F_ai|^2 / (eps_a - eps_i)
    # Wait: E(k) = E(0) + 4 sum F_ai k_ai + 2 sum (eps_a - eps_i) k_ai^2 => min at k_ai = -F_ai/(eps_a - eps_i),
    # delta E = -2 sum |F_ai|^2 / (eps_a - eps_i)
    safe_denom = np.maximum(denom, 1e-3)
    pt2_est = float(2.0 * np.sum((f_vo ** 2) / safe_denom))

    # Also compute exact commutator at P0 if P0 is idempotent (e.g. from a Fock guess or projection)
    comm0_frob = None
    pt2_est0 = None
    if is_idempotent:
        fps0 = f0 @ dm0 @ s
        comm0_orth = x.T @ (fps0 - fps0.T) @ x
        comm0_frob = float(np.linalg.norm(comm0_orth))
        # Need orbitals of P0? Compute via projecting F0 onto P0/Q0 or diagonalizing P0
        # Simpler: use eps1 gap proxy or skip; P1 already has exact orbitals.

    # Warm-started full SCF from dm0 (reuse mf._eri to avoid rebuilding 4-center integrals)
    mf_warm = make_mf(mol, method)
    if getattr(mf, "_eri", None) is not None:
        mf_warm._eri = mf._eri
    if hasattr(mf, "grids") and getattr(mf.grids, "weights", None) is not None:
        mf_warm.grids = mf.grids
    t_w0 = time.perf_counter()
    mf_warm.kernel(dm0=dm0)
    t_warm = time.perf_counter() - t_w0

    dip1 = dipole_norm(mol, dm1)
    gap1 = float(eps1[n_occ] - eps1[n_occ - 1]) if n_occ < len(eps1) else 0.0

    return {
        "prep_s": prep_sec,
        "one_step_s": t_one_step,
        "warm_scf_s": t_warm,
        "warm_cycles": int(mf_warm.cycles),
        "err_var0_kcal": (e_var0 - e_ref) * KCAL,
        "err_harris0_kcal": (e_harris0 - e_ref) * KCAL,
        "err_var1_kcal": (e_var1 - e_ref) * KCAL,
        "err_harris1_kcal": (e_harris1 - e_ref) * KCAL,
        "comm1_max": comm_max,
        "comm1_frob": comm_frob,
        "comm0_frob": comm0_frob,
        "pt2_est1_kcal": pt2_est * KCAL,
        "dip1_err_au": float(np.linalg.norm(dip1 - dip_ref)),
        "gap1_err_ev": abs(gap1 - gap_ref) * 27.211386245988,
    }


def make_sto3g_projected_dm(name: str, mol_target: gto.Mole, method: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    mol_lo = make_mol(name, "sto-3g")
    mf_lo = make_mf(mol_lo, method)
    mf_lo.conv_tol = 1e-7
    mf_lo.kernel()
    dm_proj = addons.project_dm_nr2nr(mol_lo, mf_lo.make_rdm1(), mol_target)
    return dm_proj, time.perf_counter() - t0


def run_level(method: str, basis: str, names: list[str]) -> dict:
    rows = {}
    for name in names:
        mol = make_mol(name, basis)
        mf = make_mf(mol, method)
        t0 = time.perf_counter()
        e_ref = float(mf.kernel())
        t_ref = time.perf_counter() - t0
        assert mf.converged, f"{name} {method}/{basis} failed to converge"

        s = mf.get_ovlp()
        h1e = mf.get_hcore()
        x = sym_orth(s)
        e_nuc = float(mol.energy_nuc())
        n_occ = mol.nelectron // 2
        dm_ref = mf.make_rdm1()
        dip_ref = dipole_norm(mol, dm_ref)
        gap_ref = float(mf.mo_energy[n_occ] - mf.mo_energy[n_occ - 1])

        # Build guesses
        # 1. hcore
        _, _, dm_hcore = diag_fock(h1e, x, n_occ)
        # 2. gwh
        diag_h = np.diag(h1e)
        f_gwh = 0.875 * (diag_h[:, None] + diag_h[None, :]) * s
        np.fill_diagonal(f_gwh, diag_h)
        _, _, dm_gwh = diag_fock(f_gwh, x, n_occ)
        # 3. minao (PySCF default)
        t_m0 = time.perf_counter()
        dm_minao = mf.init_guess_by_minao(mol)
        t_minao = time.perf_counter() - t_m0
        # 4. atom (SAD)
        t_a0 = time.perf_counter()
        dm_atom = mf.init_guess_by_atom(mol)
        t_atom = time.perf_counter() - t_a0
        # 5. sto-3g projected
        dm_sto3g, t_sto3g = make_sto3g_projected_dm(name, mol, method)

        guesses = {}
        for gname, dm0, idem, prep in [
            ("hcore", dm_hcore, True, 0.0),
            ("gwh", dm_gwh, True, 0.0),
            ("minao", dm_minao, False, t_minao),
            ("atom", dm_atom, False, t_atom),
            ("sto3g_proj", dm_sto3g, False, t_sto3g),
        ]:
            guesses[gname] = eval_guess(
                mol, mf, method, s, h1e, x, e_nuc, e_ref, dip_ref, gap_ref, dm0, idem, prep
            )

        rows[name] = {
            "n_atoms": int(mol.natm),
            "n_basis": int(mol.nao),
            "n_occ": int(n_occ),
            "e_ref_eh": e_ref,
            "ref_cycles": int(mf.cycles),
            "ref_s": t_ref,
            "guesses": guesses,
        }
        g_m = guesses["minao"]
        g_s = guesses["sto3g_proj"]
        print(
            f"[{method}/{basis}] {name:15s} nao={mol.nao:3d} cyc={mf.cycles:2d} "
            f"t={t_ref*1e3:6.1f}ms (1step={g_m['one_step_s']*1e3:5.1f}ms) | "
            f"minao H0={abs(g_m['err_harris0_kcal']):6.2f} H1={abs(g_m['err_harris1_kcal']):6.3f} | "
            f"sto3g H0={abs(g_s['err_harris0_kcal']):6.2f} H1={abs(g_s['err_harris1_kcal']):6.3f} kcal"
        )
    return rows


def main():
    names = REPO_MOLECULES + list(EXTRA_MOLECULES.keys())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for method, basis in [("rhf", "6-31g*"), ("pbe", "def2-svp"), ("b3lyp", "def2-svp")]:
        print(f"\n=== {method.upper()} / {basis} ===")
        out[f"{method}_{basis}"] = run_level(method, basis, names)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
