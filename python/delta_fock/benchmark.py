"""CLI benchmark comparing `delta_fock.RKS` against standard `pyscf.dft.RKS`."""

from __future__ import annotations

import argparse
import time
from typing import Sequence

from pyscf import dft, gto

import delta_fock
from delta_fock.molecules import BUILTIN_MOLECULES, resolve_molecule
from delta_fock.pyscf import KCAL_PER_HARTREE


def _build_mol(atoms, charge: int, basis: str) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = atoms
    mol.charge = charge
    mol.basis = basis
    mol.cart = False
    mol.verbose = 0
    mol.build()
    return mol


def benchmark_molecule(
    spec: str,
    *,
    basis: str = "def2-svp",
    xc: str = "b3lyp",
    fallback_threshold_kcal: float | None = 100.0,
    conv_tol: float = 1e-10,
) -> dict:
    """Run cold-start `pyscf.dft.RKS` and `delta_fock.RKS` on one molecule and print results."""
    name, atoms, charge = resolve_molecule(spec)

    # Pre-warm default model load once (mirrors normal session usage; ~2 ms).
    model = delta_fock.default_model()

    # 1. Cold-start standard PySCF
    t0 = time.perf_counter()
    mol_ref = _build_mol(atoms, charge, basis)
    mf_ref = dft.RKS(mol_ref, xc=xc)
    mf_ref.conv_tol = conv_tol
    mf_ref.verbose = 0
    e_ref = float(mf_ref.kernel())
    t_pyscf = time.perf_counter() - t0

    # 2. Cold-start delta-fock drop-in replacement
    t0 = time.perf_counter()
    mol_df = _build_mol(atoms, charge, basis)
    mf_df = delta_fock.RKS(
        mol_df,
        xc=xc,
        model=model,
        fallback_threshold_kcal=fallback_threshold_kcal,
    )
    mf_df.conv_tol = conv_tol
    mf_df.verbose = 0
    e_df = float(mf_df.kernel())
    t_df = time.perf_counter() - t0

    info = mf_df.delta_fock_info
    err_kcal = (e_df - e_ref) * KCAL_PER_HARTREE
    speedup = t_pyscf / t_df if t_df > 0 else float("inf")

    print(f"\n=== {name} ({mol_ref.natm} atoms, {mol_ref.nao} AOs, {xc.upper()}/{basis}) ===")
    print(
        f"  PySCF      : E = {e_ref:14.8f} Eh | {mf_ref.cycles:2d} SCF cycles | {t_pyscf:7.3f} s"
    )
    status = "FALLBACK" if info.fell_back else "1-FOCK"
    print(
        f"  delta-fock : E = {e_df:14.8f} Eh | {info.fock_builds:2d} Fock build(s) "
        f"| {t_df:7.3f} s  ({speedup:.2f}x speedup, {status})"
    )
    t_anc = info.timings.get("anchor_s", 0.0)
    t_ml_ms = info.timings.get("ml_s", 0.0) * 1e3
    t_fck = info.timings.get("fock_s", 0.0)
    print(
        f"  Error      : {err_kcal:+.3f} kcal/mol (|err| = {abs(err_kcal):.3f} kcal/mol) "
        f"| W = {info.bracket_width_kcal:.2f} kcal/mol "
        f"| ||[F,P]|| = {info.commutator_norm:.4f}"
    )
    print(
        f"  Breakdown  : anchor={t_anc:.3f} s, rust_ml={t_ml_ms:.2f} ms, exact_fock={t_fck:.3f} s"
    )

    return {
        "name": name,
        "n_atoms": int(mol_ref.natm),
        "n_ao": int(mol_ref.nao),
        "e_pyscf_eh": e_ref,
        "e_delta_fock_eh": e_df,
        "err_kcal": err_kcal,
        "bracket_width_kcal": info.bracket_width_kcal,
        "pyscf_cycles": int(mf_ref.cycles),
        "delta_fock_builds": int(info.fock_builds),
        "fell_back": bool(info.fell_back),
        "t_pyscf_s": t_pyscf,
        "t_delta_fock_s": t_df,
        "speedup": speedup,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="delta-fock-bench",
        description=(
            "Compare cold-start PySCF B3LYP/def2-SVP against delta-fock on one or more molecules."
        ),
    )
    parser.add_argument(
        "molecules",
        nargs="*",
        default=["alanine_dipeptide"],
        help=(
            "Molecule name(s) or .xyz file path(s) (default: alanine_dipeptide). "
            f"Built-ins: {', '.join(BUILTIN_MOLECULES.keys())}."
        ),
    )
    parser.add_argument("--basis", default="def2-svp", help="AO basis set (default: def2-svp)")
    parser.add_argument("--xc", default="b3lyp", help="DFT functional (default: b3lyp)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=100.0,
        help="Bracket-width fallback threshold W in kcal/mol (default: 100.0; <=0 disables fallback)",
    )
    args = parser.parse_args(argv)
    thresh = args.threshold if args.threshold > 0 else None

    for spec in args.molecules:
        benchmark_molecule(
            spec,
            basis=args.basis,
            xc=args.xc,
            fallback_threshold_kcal=thresh,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
