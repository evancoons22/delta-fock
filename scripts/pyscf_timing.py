"""Time PySCF RHF energies and gradients on benzene, for comparison with
`cargo run --release --example 05_performance` and `09_integral_engine_bench`.

    python scripts/pyscf_timing.py [out.json]
"""

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_refs import build  # noqa: E402

from pyscf import lib, scf  # noqa: E402

PASSES = 2
rows = []
for threads in [4, 8]:
    lib.num_threads(threads)
    for basis in ["6-31g_st", "cc-pvdz"]:
        mol = build("benzene", basis, cart=False)
        energy_s, gradient_s = [], []
        for _ in range(PASSES):
            t0 = time.perf_counter()
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-10
            mf.verbose = 0
            e = mf.kernel()
            t1 = time.perf_counter()
            grad = mf.nuc_grad_method()
            grad.verbose = 0
            grad.kernel()
            energy_s.append(t1 - t0)
            gradient_s.append(time.perf_counter() - t1)
        rows.append(
            {
                "basis": basis,
                "n_basis": int(mol.nao),
                "threads": threads,
                "energy": float(e),
                "best_energy_s": min(energy_s),
                "best_gradient_s": min(gradient_s),
            }
        )
        print(
            f"{threads} threads  {basis:10s} N={mol.nao:4d}  E={e:.10f}  "
            f"energy {min(energy_s):7.3f} s  gradient {min(gradient_s):7.3f} s"
        )
if len(sys.argv) > 1:
    pathlib.Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
