"""Integration tests for the `delta_fock` PyO3 + PySCF drop-in package."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pyscf import dft, gto

import delta_fock
from delta_fock.molecules import BUILTIN_MOLECULES
from delta_fock.pyscf import KCAL_PER_HARTREE


def _make_mol(name: str, basis: str = "def2-svp", cart: bool = False) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = BUILTIN_MOLECULES[name]
    mol.basis = basis
    mol.cart = cart
    mol.verbose = 0
    mol.build()
    return mol


def test_default_model_metadata():
    model = delta_fock.default_model()
    assert model.method.lower() == "b3lyp"
    assert model.basis.lower() == "def2-svp"
    assert model.base == "df_jxc0"
    assert model.use_phys_in is True
    assert set(model.element_shells.keys()) == {1, 6, 7, 8}


def test_drop_in_rks_ethanol_accuracy_and_pyscf_compat():
    mol_ref = _make_mol("ethanol")
    mf_ref = dft.RKS(mol_ref, xc="b3lyp")
    mf_ref.conv_tol = 1e-10
    mf_ref.verbose = 0
    e_ref = mf_ref.kernel()

    mol_df = _make_mol("ethanol")
    mf_df = delta_fock.RKS(mol_df, xc="b3lyp")
    mf_df.verbose = 0
    assert isinstance(mf_df, dft.rks.RKS)
    e_df = mf_df.kernel()

    info = mf_df.delta_fock_info
    assert mf_df.converged is True
    assert info.fell_back is False
    assert info.fock_builds == 1
    assert info.e_harris <= e_ref <= info.e_var
    assert abs(e_df - e_ref) * KCAL_PER_HARTREE < 3.0
    assert info.timings["ml_s"] < 0.05  # Rust inference should be sub-millisecond to few ms

    # Downstream PySCF APIs work cleanly on the accelerated mf object
    dm = mf_df.make_rdm1()
    assert dm.shape == (mol_df.nao, mol_df.nao)
    dip = mf_df.dip_moment(verbose=0)
    assert dip.shape == (3,)
    assert np.all(np.isfinite(dip))


def test_accelerate_existing_rks_and_bracket_fallback():
    mol = _make_mol("water")
    mf = delta_fock.accelerate(
        dft.RKS(mol, xc="b3lyp"),
        fallback_threshold_kcal=1e-6,  # force fallback
    )
    mf.verbose = 0
    e_fallback = mf.kernel()

    mf_ref = dft.RKS(_make_mol("water"), xc="b3lyp")
    mf_ref.verbose = 0
    e_ref = mf_ref.kernel()

    assert mf.delta_fock_info.fell_back is True
    assert abs(e_fallback - e_ref) < 1e-8


def test_incompatible_basis_warns_and_falls_back_or_raises_strict():
    mol = _make_mol("water", basis="sto-3g")

    mf_strict = delta_fock.RKS(mol, xc="b3lyp", strict=True)
    with pytest.raises(ValueError, match="basis shell layout"):
        mf_strict.kernel()

    mf_warn = delta_fock.RKS(mol, xc="b3lyp", strict=False)
    mf_warn.verbose = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e = mf_warn.kernel()
    assert any("falling back to standard PySCF" in str(w.message) for w in caught)
    assert mf_warn.delta_fock_info.fell_back is True
    assert np.isfinite(e)
