"""Compare cold energy + gradient calls on a symmetry-reduced ammonia inversion scan.

Run from the repository root with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0
python scripts/inversion_scan.py. Writes CSV to stdout, timings to stderr.
"""
import csv
import importlib.metadata
import platform
import sys
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf
from tblite.interface import Calculator

ANGSTROM_PER_BOHR = 0.529177210903
ATOM_NUMBERS = np.array([7, 1, 1, 1])


def geometry(height, radius):
    angles = np.arange(3) * (2 * np.pi / 3)
    plane = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(3)])
    return np.vstack([[0., 0., height], plane]) / ANGSTROM_PER_BOHR


def evaluate(method, pos):
    if method == "GFN2-xTB":
        calc = Calculator(method, ATOM_NUMBERS, pos)
        calc.set("verbosity", 0)
        result = calc.singlepoint()
        return float(result.get("energy")), result.get("gradient")
    mol = gto.M(atom=list(zip(ATOM_NUMBERS.tolist(), pos)), basis=method, unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    if not mf.converged:
        raise RuntimeError("SCF failed")
    return mf.e_tot, mf.nuc_grad_method().kernel()


def main():
    lib.num_threads(1)
    print(platform.machine(), *(f"{p}={importlib.metadata.version(p)}" for p in
                                 ["pyscf", "tblite", "numpy"]), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["method", "height_A", "radius_A", "energy_Eh", "N_grad_z_Eh_per_bohr", "seconds"])
    for method in ["GFN2-xTB", "sto-3g", "cc-pvdz"]:
        evaluate(method, geometry(0.35, 0.94))  # exclude one-time library initialization
        times = []
        for height in np.linspace(-0.5, 0.5, 21):
            for radius in np.linspace(0.88, 1.04, 9):
                pos = geometry(height, radius)
                start = perf_counter()
                energy, grad = evaluate(method, pos)
                times.append(perf_counter() - start)
                writer.writerow([method, round(height, 2), round(radius, 2), energy, grad[0, 2], times[-1]])
        print(method, "total seconds", sum(times), file=sys.stderr)


if __name__ == "__main__":
    main()
