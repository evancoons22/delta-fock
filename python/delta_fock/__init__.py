"""delta-fock: Physics-anchored Delta-Hamiltonian SCF acceleration for PySCF.

Powered by a pure-Rust O(3)-equivariant neural network (`DeltaFockModel`).

Quickstart
----------
>>> from pyscf import dft, gto
>>> import delta_fock
>>> mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
>>> mf = delta_fock.accelerate(dft.RKS(mol, xc="b3lyp"))
>>> e_tot = mf.kernel()
"""

from __future__ import annotations

from delta_fock._native import DeltaFockModel, __version__
from delta_fock.pyscf import (
    DeltaFockResult,
    RKS,
    accelerate,
    default_model,
    load_model,
)

__all__ = [
    "DeltaFockModel",
    "DeltaFockResult",
    "RKS",
    "__version__",
    "accelerate",
    "default_model",
    "load_model",
]
