"""PySCF references for embedding (QM/MM point charges) and harmonic frequencies.

    uv run --isolated --python 3.12 --with pyscf==2.11.0 --with numpy --with scipy \
        python scripts/gen_refs_response.py

Writes tests/reference/embedding.json. Basis sets come from the same BSE files
delta-fock embeds (see gen_refs.py).
"""

import json
import pathlib
import sys

import numpy as np
from pyscf import qmmm, scf
from pyscf.hessian import thermo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_refs import OUT_DIR, build, run_rhf  # noqa: E402

# Point charges (charge, position in bohr), chosen asymmetric so nothing vanishes.
CHARGES = [
    (0.8, [3.1, 0.4, -1.2]),
    (-0.6, [-2.4, 2.9, 0.7]),
    (0.35, [0.3, -3.6, 2.2]),
]


def embedded_case(mol_name, basis_name):
    mol = build(mol_name, basis_name, cart=False)
    q = np.array([c for c, _ in CHARGES])
    r = np.array([p for _, p in CHARGES])
    mf = qmmm.mm_charge(scf.RHF(mol), r, q, unit="Bohr")
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    g = mf.nuc_grad_method()
    g_qm = g.kernel()
    dm = mf.make_rdm1()
    g_mm = g.grad_hcore_mm(dm) + g.grad_nuc_mm()
    return {
        "molecule": mol_name,
        "basis": basis_name,
        "cartesian": False,
        "charges": [[c, p] for c, p in CHARGES],
        "energy": float(mf.e_tot),
        "gradient": g_qm.tolist(),
        "charge_gradient": np.asarray(g_mm).tolist(),
    }


# Most abundant isotopes, as in delta_fock::hessian::atomic_mass. PySCF's default for
# harmonic_analysis is the integer mass number, which shifts frequencies by ~0.01%.
MASSES = {1: 1.00782503223, 6: 12.0, 7: 14.00307400443, 8: 15.99491461957, 9: 18.99840316273}


def frequency_case(mol_name, basis_name):
    mol = build(mol_name, basis_name, cart=False)
    mf = run_rhf(mol)
    hess = mf.Hessian().kernel()
    masses = np.array([MASSES[z] for z in mol.atom_charges()])
    res = thermo.harmonic_analysis(mol, hess, mass=masses)
    freqs = np.asarray(res["freq_wavenumber"])
    return {
        "molecule": mol_name,
        "basis": basis_name,
        "cartesian": False,
        "frequencies": [float(f.real) if abs(f.imag) < 1e-9 else -float(f.imag) for f in freqs],
        "hessian": hess.transpose(0, 2, 1, 3).reshape(3 * mol.natm, 3 * mol.natm).tolist(),
    }


def main():
    out = {
        "embedded": [embedded_case(m, b) for m, b in [("h2o", "6-31g"), ("hcn", "cc-pvdz"), ("nh3", "sto-3g")]],
        "frequencies": [frequency_case(m, b) for m, b in [("h2o", "6-31g"), ("hcn", "sto-3g")]],
    }
    path = OUT_DIR / "embedding.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")
    for case in out["embedded"]:
        print(case["molecule"], case["basis"], case["energy"])
    for case in out["frequencies"]:
        print(case["molecule"], case["basis"], [round(f, 2) for f in case["frequencies"]])


if __name__ == "__main__":
    main()
