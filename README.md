# chem-rs

Quantum chemistry from scratch in Rust, as a learning and research project. See [docs/DESIGN.md](docs/DESIGN.md) for the roadmap.

**Status:** restricted Hartree–Fock with hand-written McMurchie–Davidson integrals, DIIS, analytic nuclear gradients, and BFGS geometry optimisation. Basis sets: STO-3G / 6-31G / 6-31G\* / cc-pVDZ. Energies are validated against PySCF to 10⁻¹⁰ Eₕ and gradients to 10⁻¹⁰ Eₕ/bohr.

```sh
cargo test --release
cargo run --release --example 01_water_walkthrough
cargo run --release -- data/molecules/h2o.xyz cc-pvdz
```

Start with [docs/GUIDE.md](docs/GUIDE.md), which walks from theory to code to examples to exercises.

| Path | Contents |
|---|---|
| `src/` | library: molecule, basis, integrals, SCF |
| `examples/` | six runnable, commented walkthroughs |
| `tests/` | validation against PySCF and physical invariants |
| `data/` | basis sets (Basis Set Exchange JSON) and molecule geometries |
| `scripts/` | PySCF reference generation and timing |
| `ml/` | learned potentials and RL geometry optimisation: see [ml/README.md](ml/README.md) |
