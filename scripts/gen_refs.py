"""Generate PySCF reference data for delta-fock tests.

Usage (from the repo root, with PySCF installed):

    python scripts/gen_refs.py

Writes JSON files into tests/reference/. The basis sets are read from the
same BSE JSON files that delta-fock embeds (data/basis/*.json), so both codes
use bit-identical exponents and contraction coefficients.
"""

import json
import pathlib
import sys

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.lib import param
from scipy.special import hyp1f1

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASIS_DIR = ROOT / "data" / "basis"
MOL_DIR = ROOT / "data" / "molecules"
OUT_DIR = ROOT / "tests" / "reference"

SYMBOLS = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"]


def load_bse_basis(name):
    """Convert a BSE JSON basis into PySCF's internal format."""
    data = json.loads((BASIS_DIR / f"{name}.json").read_text())
    basis = {}
    for z, el in data["elements"].items():
        shells = []
        for sh in el["electron_shells"]:
            exps = [float(x) for x in sh["exponents"]]
            coefs = [[float(c) for c in row] for row in sh["coefficients"]]
            ams = sh["angular_momentum"]
            if len(ams) == 1:
                # possibly a general contraction: one shell, several columns
                shells.append([ams[0]] + [[e] + [row[i] for row in coefs] for i, e in enumerate(exps)])
            else:
                # SP-type shells: row k belongs to angular momentum ams[k]
                for l, row in zip(ams, coefs):
                    shells.append([l] + [[e, c] for e, c in zip(exps, row)])
        basis[SYMBOLS[int(z)]] = shells
    return basis


def load_xyz(name):
    lines = (MOL_DIR / f"{name}.xyz").read_text().splitlines()
    n = int(lines[0])
    charge = int(lines[1].split("=")[1]) if lines[1].startswith("charge=") else 0
    atoms = [ln.split() for ln in lines[2 : 2 + n]]
    return [(a[0], tuple(float(x) for x in a[1:4])) for a in atoms], charge


def build(mol_name, basis_name, cart):
    atoms, charge = load_xyz(mol_name)
    mol = gto.M(
        atom=atoms,
        basis=load_bse_basis(basis_name),
        charge=charge,
        cart=cart,
        unit="Angstrom",
        verbose=0,
    )
    return mol


def run_rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged, "PySCF RHF did not converge"
    return mf


ENERGY_CASES = [
    # (molecule, basis, cartesian?)
    ("h2", "sto-3g", False),
    ("h2o_crawford", "sto-3g", False),
    ("heh+", "sto-3g", False),
    ("lih", "sto-3g", False),
    ("h2o", "sto-3g", False),
    ("nh3", "sto-3g", False),
    ("ch4", "sto-3g", False),
    ("hf", "sto-3g", False),
    ("n2", "sto-3g", False),
    ("co", "sto-3g", False),
    ("formaldehyde", "sto-3g", False),
    ("ethylene", "sto-3g", False),
    ("h2o", "6-31g", False),
    ("nh3", "6-31g", False),
    ("ch4", "6-31g", False),
    ("h2o", "6-31g_st", True),
    ("hf", "6-31g_st", True),
    ("co", "6-31g_st", True),
    ("h2o", "6-31g_st", False),
    ("h2", "cc-pvdz", False),
    ("h2o", "cc-pvdz", False),
    ("n2", "cc-pvdz", False),
    ("formaldehyde", "cc-pvdz", False),
]

INTEGRAL_CASES = [
    ("h2o", "sto-3g", False),
    ("h2o", "6-31g_st", True),
    ("h2o", "cc-pvdz", False),
]


def energies():
    out = []
    for mol_name, basis_name, cart in ENERGY_CASES:
        mol = build(mol_name, basis_name, cart)
        mf = run_rhf(mol)
        print(f"  {mol_name:14s} {basis_name:9s} cart={cart!s:5s} nao={mol.nao:3d}  E={mf.e_tot:.12f}")
        out.append(
            {
                "molecule": mol_name,
                "basis": basis_name,
                "cartesian": cart,
                "nao": mol.nao,
                "n_electrons": mol.nelectron,
                "e_nuc": mol.energy_nuc(),
                "e_tot": mf.e_tot,
                "mo_energy": mf.mo_energy.tolist(),
            }
        )
    return out


def integrals(mol_name, basis_name, cart, rng):
    mol = build(mol_name, basis_name, cart)
    eri = mol.intor("int2e", aosym="s1")
    n = mol.nao
    if n <= 10:
        idx = [(i, j, k, l) for i in range(n) for j in range(n) for k in range(n) for l in range(n)]
    else:
        idx = [tuple(int(x) for x in rng.integers(0, n, size=4)) for _ in range(400)]
        # make sure some large (on-diagonal) integrals are included too
        idx += [(i, i, j, j) for i in range(0, n, 3) for j in range(0, n, 4)]
    return {
        "molecule": mol_name,
        "basis": basis_name,
        "cartesian": cart,
        "nao": n,
        "overlap": mol.intor("int1e_ovlp").tolist(),
        "kinetic": mol.intor("int1e_kin").tolist(),
        "nuclear": mol.intor("int1e_nuc").tolist(),
        "eri_samples": [[i, j, k, l, float(eri[i, j, k, l])] for (i, j, k, l) in idx],
    }


GRADIENT_CASES = [
    ("h2o", "sto-3g", False),
    ("h2o", "6-31g_st", True),
    ("h2o", "cc-pvdz", False),
    ("nh3", "6-31g", False),
    ("hf", "6-31g_st", False),
    ("co", "cc-pvdz", False),
    ("formaldehyde", "cc-pvdz", False),
    ("ethylene", "6-31g", False),
]

OPTIMIZATION_CASES = [
    ("h2o", "sto-3g", False),
    ("h2o", "cc-pvdz", False),
    ("nh3", "6-31g", False),
    ("formaldehyde", "sto-3g", False),
]


def gradients():
    out = []
    for mol_name, basis_name, cart in GRADIENT_CASES:
        mol = build(mol_name, basis_name, cart)
        mf = run_rhf(mol)
        g = mf.nuc_grad_method().kernel()
        print(f"  {mol_name:14s} {basis_name:9s} cart={cart!s:5s} max|g|={abs(g).max():.6f}")
        out.append(
            {
                "molecule": mol_name,
                "basis": basis_name,
                "cartesian": cart,
                "e_tot": mf.e_tot,
                "gradient": g.tolist(),
            }
        )
    return out


def optimize(mol_name, basis_name, cart):
    """Tightly converged minimum: SciPy BFGS on Cartesian coordinates with PySCF gradients."""
    from scipy.optimize import minimize

    mol = build(mol_name, basis_name, cart)
    state = {"dm": None}

    def energy_and_gradient(x):
        mol.set_geom_(x.reshape(-1, 3), unit="Bohr")
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.verbose = 0
        mf.kernel(dm0=state["dm"])
        state["dm"] = mf.make_rdm1()
        return mf.e_tot, mf.nuc_grad_method().kernel().ravel()

    res = minimize(energy_and_gradient, mol.atom_coords().ravel(), jac=True, method="BFGS", options={"gtol": 1e-7})
    e, g = energy_and_gradient(res.x)
    print(f"  {mol_name:14s} {basis_name:9s} E={e:.12f} max|g|={abs(g).max():.1e}")
    return {
        "molecule": mol_name,
        "basis": basis_name,
        "cartesian": cart,
        "e_tot": e,
        "coordinates_bohr": res.x.reshape(-1, 3).tolist(),
    }


def boys():
    # F_m(T) = 1F1(m + 1/2; m + 3/2; -T) / (2m + 1)
    ts = [0.0, 1e-8, 1e-3, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 17.3, 25.0, 29.9, 30.1, 35.0, 50.0, 100.0, 500.0]
    rows = []
    for t in ts:
        for m in range(0, 17):
            rows.append([m, t, float(hyp1f1(m + 0.5, m + 1.5, -t) / (2 * m + 1))])
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    meta = {"pyscf_version": pyscf.__version__, "bohr_angstrom": param.BOHR}
    print(f"PySCF {pyscf.__version__}, BOHR = {param.BOHR}")

    print("RHF energies:")
    (OUT_DIR / "rhf_energies.json").write_text(json.dumps({"meta": meta, "cases": energies()}, indent=1))

    print("Integrals:")
    ints = [integrals(*case, rng) for case in INTEGRAL_CASES]
    (OUT_DIR / "integrals.json").write_text(json.dumps({"meta": meta, "cases": ints}))

    print("RHF gradients:")
    (OUT_DIR / "rhf_gradients.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "gradients": gradients(),
                "optimized": [optimize(*case) for case in OPTIMIZATION_CASES],
            },
            indent=1,
        )
    )

    print("Boys function:")
    (OUT_DIR / "boys.json").write_text(json.dumps({"meta": meta, "values": boys()}))
    print("done")


if __name__ == "__main__":
    sys.exit(main())
