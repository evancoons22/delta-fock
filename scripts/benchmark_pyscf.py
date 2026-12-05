#!/usr/bin/env python3
"""Compare `delta_fock` (Rust-backed PySCF drop-in) vs standard `pyscf.dft.RKS`.

Usage
-----
    python scripts/benchmark_pyscf.py caffeine
    python scripts/benchmark_pyscf.py data/molecules/benzene.xyz
    python scripts/benchmark_pyscf.py benzene paracetamol aspirin caffeine
"""

from __future__ import annotations

from delta_fock.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
