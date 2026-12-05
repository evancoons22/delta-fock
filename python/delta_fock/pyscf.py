"""Drop-in PySCF RKS accelerator backed by the pure-Rust `DeltaFockModel`."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Literal
import time
import warnings

import numpy as np
from pyscf import df, dft, gto

from delta_fock._native import DeltaFockModel

KCAL_PER_HARTREE = 627.5094740631
DEFAULT_WEIGHTS_FILENAME = "b3lyp_def2svp_dfjxc0.dfnet"

EnergyMode = Literal["mid", "var", "harris"]


@dataclass
class DeltaFockResult:
    """Diagnostics from an accelerated `delta_fock` SCF evaluation."""

    e_tot: float
    e_var: float
    e_harris: float
    e_mid: float
    bracket_width_kcal: float
    commutator_norm: float
    fell_back: bool
    fock_builds: int
    energy_mode: str
    fallback_reason: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


@lru_cache(maxsize=4)
def _load_bundled_model(filename: str = DEFAULT_WEIGHTS_FILENAME) -> DeltaFockModel:
    data = resources.files("delta_fock.weights").joinpath(filename).read_bytes()
    return DeltaFockModel.from_bytes(data)


def default_model() -> DeltaFockModel:
    """Return the cached default bundled `B3LYP/def2-SVP` (`DF-JXC0`) Rust model."""
    return _load_bundled_model(DEFAULT_WEIGHTS_FILENAME)


def load_model(path: str | Path) -> DeltaFockModel:
    """Load a custom `.dfnet` checkpoint from disk into the Rust inference engine."""
    return DeltaFockModel.load(str(Path(path)))


def _sym_orth(s: np.ndarray, thresh: float = 1e-8) -> np.ndarray:
    w, v = np.linalg.eigh(s)
    keep = w > thresh
    return (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T


def _diag_fock(f: np.ndarray, x: np.ndarray, n_occ: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fp = x.T @ f @ x
    eps, cp = np.linalg.eigh(fp)
    c = x @ cp
    c_occ = c[:, :n_occ]
    dm = 2.0 * (c_occ @ c_occ.T)
    return eps, c, dm


def _normalize_xc(xc: str) -> str:
    return xc.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def _check_compatibility(
    mf: dft.rks.RKS,
    model: DeltaFockModel,
    allow_xc_mismatch: bool = False,
) -> str | None:
    """Return a human-readable incompatibility reason, or `None` if compatible."""
    if not isinstance(mf, dft.rks.RKS):
        return f"expected a PySCF dft.RKS object, got {type(mf).__name__}"

    mol = mf.mol
    if not getattr(mol, "_built", False):
        return "mol.build() has not been called"
    if mol.spin != 0 or (mol.nelectron % 2) != 0:
        return f"only closed-shell singlet systems are supported (spin={mol.spin}, nelectron={mol.nelectron})"
    if mol.cart:
        return "Cartesian GTOs (mol.cart=True) are not supported; use spherical harmonics (mol.cart=False)"

    if not allow_xc_mismatch and model.method:
        xc_norm = _normalize_xc(str(mf.xc))
        model_xc = _normalize_xc(model.method)
        # Accept PySCF's b3lyp / b3lypg aliases for B3LYP checkpoints.
        valid_xcs = {model_xc}
        if model_xc == "b3lyp":
            valid_xcs.add("b3lypg")
        if xc_norm not in valid_xcs:
            return (
                f"model was trained for xc='{model.method}', but mf.xc='{mf.xc}' "
                "(pass allow_xc_mismatch=True to override)"
            )

    shells_by_z = model.element_shells
    charges = mol.atom_charges()
    per_atom_l: list[list[int]] = [[] for _ in range(mol.natm)]
    for b in range(mol.nbas):
        per_atom_l[mol.bas_atom(b)].append(int(mol.bas_angular(b)))

    for ia in range(mol.natm):
        z = int(charges[ia])
        if z not in shells_by_z:
            sym = mol.atom_pure_symbol(ia)
            supported = sorted(shells_by_z.keys())
            return f"element {sym} (Z={z}) is not supported by this checkpoint (supported Z={supported})"
        expected_l = shells_by_z[z]
        if per_atom_l[ia] != expected_l:
            sym = mol.atom_pure_symbol(ia)
            return (
                f"basis shell layout on atom {ia} ({sym}) is {per_atom_l[ia]}, "
                f"expected {expected_l} for {model.basis or 'model basis'}"
            )

    return None


def _build_anchor_fock(
    mol: gto.Mole,
    mf: dft.rks.RKS,
    h1e: np.ndarray,
    base: str,
) -> np.ndarray:
    """Compute the cheap screened anchor Fock matrix matching training."""
    dm_minao = mf.init_guess_by_minao(mol)
    if base == "df_jxc0":
        aux = df.make_auxbasis(mol, mp2fit=False)
        vj_df = df.DF(mol, auxbasis=aux).get_jk(dm_minao, with_j=True, with_k=False)[0]
        mf0 = dft.RKS(mol)
        mf0.xc = "PBE"
        mf0.grids.level = 0
        mf0.verbose = 0
        vxc0 = mf0._numint.nr_rks(mol, mf0.grids, "PBE", dm_minao)[2]
        f_base = h1e + vj_df + vxc0
    elif base == "minao":
        f_base = h1e + mf.get_veff(mol, dm_minao)
    else:
        raise ValueError(f"unsupported model anchor base '{base}' (expected 'df_jxc0' or 'minao')")
    return np.ascontiguousarray(0.5 * (f_base + f_base.T), dtype=np.float64)


def accelerate(
    mf: dft.rks.RKS,
    *,
    model: DeltaFockModel | None = None,
    model_path: str | Path | None = None,
    fallback_threshold_kcal: float | None = 100.0,
    energy_mode: EnergyMode = "mid",
    strict: bool = False,
    allow_xc_mismatch: bool = False,
) -> dft.rks.RKS:
    """Wrap a PySCF `dft.RKS` object for 1-Fock `DeltaFockNet` SCF acceleration.

    Parameters
    ----------
    mf : pyscf.dft.rks.RKS
        A PySCF restricted Kohn-Sham object (e.g. `dft.RKS(mol, xc="b3lyp")`).
    model : DeltaFockModel, optional
        Pre-loaded Rust `DeltaFockModel`. Defaults to the bundled `B3LYP/def2-SVP`
        (`DF-JXC0`) checkpoint.
    model_path : str or Path, optional
        Path to a custom `.dfnet` checkpoint. Ignored if `model` is provided.
    fallback_threshold_kcal : float or None, default 100.0
        Variational-Harris bracket width `W = (E_var - E_harris) * 627.51` (kcal/mol)
        above which `kernel()` automatically falls back to warm-started exact PySCF SCF
        from the predicted density `dm1`. Set to `None` to disable fallback (pure 1-Fock).
    energy_mode : {"mid", "var", "harris"}, default "mid"
        Energy estimator assigned to `mf.e_tot` when accepted at 1 Fock build.
        `"mid"` = `0.5 * (E_var + E_harris)` is 5-7x more accurate than either bound in DFT.
    strict : bool, default False
        If `True`, raise `ValueError` when the molecule/basis/XC is incompatible with the
        checkpoint. If `False`, emit a `UserWarning` and fall back to standard PySCF SCF.
    allow_xc_mismatch : bool, default False
        Allow running even if `mf.xc` differs from the checkpoint's training functional.

    Returns
    -------
    pyscf.dft.rks.RKS
        The same `mf` instance with `kernel()` / `scf()` accelerated and diagnostics
        attached to `mf.delta_fock_info` after execution.
    """
    if energy_mode not in ("mid", "var", "harris"):
        raise ValueError(f"energy_mode must be 'mid', 'var', or 'harris', got {energy_mode!r}")

    if model is None:
        model = load_model(model_path) if model_path is not None else default_model()

    # Preserve the unwrapped PySCF SCF driver even if accelerate() is called more than once.
    orig_scf = getattr(mf, "_delta_fock_orig_scf", mf.scf)
    mf._delta_fock_orig_scf = orig_scf
    mf._delta_fock_model = model

    def accelerated_kernel(dm0=None, **kwargs):
        t_start = time.perf_counter()
        mol = mf.mol

        reason = _check_compatibility(mf, model, allow_xc_mismatch=allow_xc_mismatch)
        if reason is not None:
            if strict:
                raise ValueError(f"delta_fock incompatible with calculation: {reason}")
            warnings.warn(
                f"delta_fock falling back to standard PySCF SCF ({reason})",
                UserWarning,
                stacklevel=2,
            )
            e_tot = float(orig_scf(dm0=dm0, **kwargs))
            t_total = time.perf_counter() - t_start
            mf.delta_fock_info = DeltaFockResult(
                e_tot=e_tot,
                e_var=e_tot,
                e_harris=e_tot,
                e_mid=e_tot,
                bracket_width_kcal=0.0,
                commutator_norm=0.0,
                fell_back=True,
                fock_builds=int(getattr(mf, "cycles", 0)),
                energy_mode=energy_mode,
                fallback_reason=reason,
                timings={"total_s": t_total, "fallback_s": t_total},
            )
            return e_tot

        # 1. Core integrals & screened anchor Fock matrix
        t0 = time.perf_counter()
        s = mf.get_ovlp()
        s = np.ascontiguousarray(0.5 * (s + s.T), dtype=np.float64)
        h1e = mf.get_hcore()
        e_nuc = float(mol.energy_nuc())
        x = _sym_orth(s)
        f_base = _build_anchor_fock(mol, mf, h1e, model.base or "df_jxc0")
        t_anchor = time.perf_counter() - t0

        # 2. Pure-Rust O(3)-equivariant DeltaFockNet inference (~0.4-1.5 ms)
        t0 = time.perf_counter()
        z = np.ascontiguousarray(mol.atom_charges(), dtype=np.uint8)
        pos_bohr = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        df_pred = model.predict(z, pos_bohr, f_base, s)
        f_pred = 0.5 * ((f_base + df_pred) + (f_base + df_pred).T)
        t_ml = time.perf_counter() - t0

        # 3. Single exact target Fock build + variational/Harris bracket
        t0 = time.perf_counter()
        n_occ = mol.nelectron // 2
        _, _, dm1 = _diag_fock(f_pred, x, n_occ)
        vhf1 = mf.get_veff(mol, dm1)
        f1 = h1e + vhf1
        e_elec, e_coul = mf.energy_elec(dm=dm1, h1e=h1e, vhf=vhf1)
        e_var = float(e_elec + e_nuc)

        eps2, c2, dm2 = _diag_fock(f1, x, n_occ)
        e_harris = e_var + float(np.einsum("ij,ji->", dm2 - dm1, f1))
        e_mid = 0.5 * (e_var + e_harris)
        bracket_width_kcal = (e_var - e_harris) * KCAL_PER_HARTREE

        fps = f1 @ dm1 @ s
        commutator_norm = float(np.linalg.norm(x.T @ (fps - fps.T) @ x))
        t_fock = time.perf_counter() - t0

        base_builds = 1 if model.base == "minao" else 0

        # 4. Self-verifying bracket gate -> optional warm-start DIIS fallback
        if fallback_threshold_kcal is not None and bracket_width_kcal > fallback_threshold_kcal:
            t0 = time.perf_counter()
            e_tot = float(orig_scf(dm0=dm1, **kwargs))
            t_fallback = time.perf_counter() - t0
            t_total = time.perf_counter() - t_start
            mf.delta_fock_info = DeltaFockResult(
                e_tot=e_tot,
                e_var=e_var,
                e_harris=e_harris,
                e_mid=e_mid,
                bracket_width_kcal=bracket_width_kcal,
                commutator_norm=commutator_norm,
                fell_back=True,
                fock_builds=base_builds + 1 + int(getattr(mf, "cycles", 0)),
                energy_mode=energy_mode,
                fallback_reason=(
                    f"bracket width W={bracket_width_kcal:.2f} kcal/mol "
                    f"> threshold {fallback_threshold_kcal:.2f} kcal/mol"
                ),
                timings={
                    "anchor_s": t_anchor,
                    "ml_s": t_ml,
                    "fock_s": t_fock,
                    "fallback_s": t_fallback,
                    "total_s": t_total,
                },
            )
            return e_tot

        # Accepted at 1 exact Fock build: populate standard PySCF attributes.
        e_selected = {"mid": e_mid, "var": e_var, "harris": e_harris}[energy_mode]
        mo_occ = np.zeros(mol.nao, dtype=np.float64)
        mo_occ[:n_occ] = 2.0

        mf.e_tot = e_selected
        mf.mo_energy = eps2
        mf.mo_coeff = c2
        mf.mo_occ = mo_occ
        mf.converged = True
        mf.cycles = 1
        mf.scf_summary = {
            "e1": float(np.einsum("ij,ji->", h1e, dm1)),
            "coul": float(e_coul),
            "exc": float(getattr(vhf1, "exc", 0.0)),
            "nuc": e_nuc,
        }

        t_total = time.perf_counter() - t_start
        mf.delta_fock_info = DeltaFockResult(
            e_tot=e_selected,
            e_var=e_var,
            e_harris=e_harris,
            e_mid=e_mid,
            bracket_width_kcal=bracket_width_kcal,
            commutator_norm=commutator_norm,
            fell_back=False,
            fock_builds=base_builds + 1,
            energy_mode=energy_mode,
            fallback_reason=None,
            timings={
                "anchor_s": t_anchor,
                "ml_s": t_ml,
                "fock_s": t_fock,
                "fallback_s": 0.0,
                "total_s": t_total,
            },
        )
        return e_selected

    mf.kernel = accelerated_kernel
    mf.scf = accelerated_kernel
    return mf


def RKS(
    mol: gto.Mole,
    xc: str = "b3lyp",
    *,
    model: DeltaFockModel | None = None,
    model_path: str | Path | None = None,
    fallback_threshold_kcal: float | None = 100.0,
    energy_mode: EnergyMode = "mid",
    strict: bool = False,
    allow_xc_mismatch: bool = False,
) -> dft.rks.RKS:
    """Drop-in replacement for `pyscf.dft.RKS(mol, xc=...)` with `delta_fock` acceleration."""
    mf = dft.RKS(mol, xc=xc)
    return accelerate(
        mf,
        model=model,
        model_path=model_path,
        fallback_threshold_kcal=fallback_threshold_kcal,
        energy_mode=energy_mode,
        strict=strict,
        allow_xc_mismatch=allow_xc_mismatch,
    )
