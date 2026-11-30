"""Augment an existing delta_fock_*.npz dataset with the screened DF-J0 + coarse local XC anchor:
    F_dfjxc0 = H_core + J_DF(P_minao) + V_xc^PBE(P_minao; grids.level=0)

Zero exact 4-center ERIs, zero exact HF exchange K, tiny level-0 grid (~10x fewer grid points).
No SCF is re-run; only V_xc^PBE(level=0) is added to existing f_dfj0.

Run from repository root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 \
        python scripts/add_dfjxc0_anchor.py --data data/ml/delta_fock_b3lyp_rings_def2svp.npz --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import dft, gto

BOHR_TO_ANG = 0.529177210903
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}


def _worker(task):
    i, z, pos_bohr, basis, f_dfj0 = task
    mol = gto.Mole()
    mol.atom = [(Z_TO_SYM[int(zi)], c * BOHR_TO_ANG) for zi, c in zip(z, pos_bohr)]
    mol.basis = basis
    mol.cart = False
    mol.verbose = 0
    mol.build()
    mf0 = dft.RKS(mol)
    mf0.xc = "PBE"
    mf0.grids.level = 0
    dm0 = mf0.init_guess_by_minao(mol)
    vxc0 = mf0._numint.nr_rks(mol, mf0.grids, "PBE", dm0)[2]
    f_dfjxc0 = f_dfj0 + vxc0
    return i, (0.5 * (f_dfjxc0 + f_dfjxc0.T)).astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    t0 = time.perf_counter()
    raw = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(raw["meta_json"]))
    basis = meta["basis"]
    save_dict = {k: raw[k] for k in raw.files}

    tasks = [(e["idx"], raw[f"z_{e['idx']}"], raw[f"pos_{e['idx']}"], basis, raw[f"f_dfj0_{e['idx']}"])
             for e in meta["entries"]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, mat in ex.map(_worker, tasks, chunksize=4):
            save_dict[f"f_dfjxc0_{i}"] = mat

    tmp = args.data.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save_dict)
    tmp.replace(args.data)
    print(f"Added f_dfjxc0 to {len(tasks)} entries in {args.data} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
