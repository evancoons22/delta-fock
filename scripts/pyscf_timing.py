"""Time PySCF RHF on benzene for comparison with `cargo run --release --example 05_performance`.

    python scripts/pyscf_timing.py
"""

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_refs import build  # noqa: E402

from pyscf import lib, scf  # noqa: E402

print(f"PySCF with {lib.num_threads()} threads")
for basis in ["sto-3g", "6-31g", "6-31g_st", "cc-pvdz"]:
    mol = build("benzene", basis, cart=False)
    t = time.perf_counter()
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.verbose = 0
    e = mf.kernel()
    print(f"{basis:10s} N={mol.nao:4d}  E={e:.10f}  total {time.perf_counter() - t:7.3f} s")
