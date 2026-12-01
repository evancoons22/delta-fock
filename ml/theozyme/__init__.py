"""Electrostatic enzyme design ("theozymes") on top of delta-fock Hartree–Fock.

Layers, cheapest last:

* `server`     the Rust `theozyme` binary: SCF, CPHF, Hessians, saddle searches.
* `reactions`  small model reactions; finds and verifies each transition state.
* `sites`      candidate positions around the substrate and a residue alphabet.
* `model`      the second-order response model of the barrier (no SCF per design).
* `search`     non-learning design optimisers (random, greedy, annealing, exhaustive).
* `rl`         the meta-layer: a policy that places residues, trained across reactions.

Units are atomic (bohr, hartree) inside; reports use kcal/mol and ångström.
"""

KCAL = 627.509474
ANGSTROM = 1.0 / 0.52917721092  # bohr per ångström (PySCF's constant)
