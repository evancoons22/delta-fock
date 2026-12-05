# delta-fock

**Quantum chemistry from scratch in Rust** — a validated electronic-structure engine paired with an open research program on physics-anchored acceleration of quantum chemistry.

- **Paper:** [Physics-Anchored Acceleration of Quantum Chemistry (PDF)](https://evancoons22.github.io/delta-fock/docs/paper/delta_fock_paper.pdf) ([LaTeX source](docs/paper/delta_fock_paper.tex))
- **Research summary:** [docs/RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md) (full log in [docs/research/](docs/research/README.md))
- **Code & theory walkthrough:** [docs/GUIDE.md](docs/GUIDE.md)

---

## What it is & what it does

`delta-fock` has two parts:

1. **A from-scratch, pure-Rust quantum chemistry library (`src/`)** with no external quantum-chemistry runtime dependencies:
   - **Restricted Hartree–Fock (RHF):** hand-written McMurchie–Davidson one- and two-electron integrals, Schwarz screening, 8-fold-symmetric Rayon-parallel Fock builds, and Pulay DIIS.
   - **Gradients & geometry:** analytic nuclear gradients, BFGS geometry optimization, numerical Hessians & harmonic vibrational frequencies, and P-RFO transition-state search.
   - **Environment & response:** point-charge (QM/MM) electrostatic embedding, coupled-perturbed HF (CPHF) orbital Hessians and linear response, singlet/triplet SCF stability analysis, and Harris–Foulkes energy bracketing (`Rhf::harris_bracket`, `Rhf::run_bracket_gated`).
   - **Built-in basis sets:** `sto-3g`, `6-31g`, `6-31g*`, `cc-pvdz` (elements H–Ne, Cartesian or spherical).
   - **Validated against PySCF 2.11.0** to $10^{-10}\ E_h$ in energy and $10^{-10}\ E_h/\text{bohr}$ in analytic gradients.

2. **Physics-anchored ML & response acceleration (`src/delta_fock.rs`, `src/python.rs`, `python/delta_fock/`, `ml/`):**
   - **Equivariant $\Delta$-Hamiltonian SCF acceleration (`DeltaFockNet`):** an $O(3)$-equivariant neural network trained only on $\le 12$-atom organics and anchored on a screened zero-exact-exchange Hamiltonian (`DF-JXC0`), reducing 20–25 cycle hybrid-DFT (`B3LYP/def2-SVP`) SCF on unseen 20–24 atom drugs/peptides to a single exact Fock build (up to **14.4×** cold-start wall-clock speedup on caffeine, **0.34 kcal/mol** relative conformer MAE on alanine dipeptide) with an ensemble-free variational–Harris bracket gate.
   - **Pure-Rust ML inference & drop-in PySCF package (`delta-fock`):** zero-dependency Rust inference loading compact `1.1 MB` `.dfnet` checkpoints in **0.42–1.46 ms** (242×–515× faster than PyTorch CPU, $\le 1.49 \times 10^{-7}\ E_h$ parity), packaged via PyO3/maturin so Python users can install it with `uv` or `pip` and accelerate `pyscf.dft.RKS` in one line.
   - **Earlier tracks:** delta-learning geometry optimization (`ml/chemrl/`), tight-binding conformational screening, and CPHF electrostatic active-site design (`ml/theozyme/`).

---

## Install & Use in Python (PySCF drop-in)

`delta-fock` builds as a standard Python package (via `maturin` + PyO3) with the trained `B3LYP/def2-SVP` (`DF-JXC0`) checkpoint bundled inside the wheel — no PyTorch required at runtime.

Installing from a checkout, a Git URL, or a source distribution requires `rustc`
and `cargo` to compile the extension. Maturin can provision a temporary Rust
toolchain when Cargo is missing. You can also install the toolchain with Rustup.
Installing a prebuilt wheel that matches your Python version and platform
requires no Rust toolchain.

```sh
# Install with uv (from a local checkout or git URL)
uv pip install .
# or add to a uv project:
uv add git+https://github.com/evancoons22/delta-fock.git

# Or install with pip
pip install .
```

### Drop-in PySCF usage

```python
from pyscf import dft, gto
import delta_fock

mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")

# Option A: wrap an existing PySCF RKS object
mf = delta_fock.accelerate(dft.RKS(mol, xc="b3lyp"))
e_tot = mf.kernel()

# Option B: drop-in RKS constructor
mf = delta_fock.RKS(mol, xc="b3lyp")
e_tot = mf.kernel()

print(mf.delta_fock_info)  # e_var, e_harris, e_mid, bracket_width_kcal, timings, fell_back
```

When a molecule's variational–Harris bracket width `W` exceeds `fallback_threshold_kcal` (default `100.0` kcal/mol) or when the basis/elements are outside the checkpoint's domain, `delta-fock` automatically falls back to exact PySCF SCF.

### Benchmark against PySCF

Run the included comparison CLI or script on any `.xyz` file or built-in molecule (`water`, `ethanol`, `benzene`, `paracetamol`, `aspirin`, `alanine_dipeptide`, `caffeine`):

```sh
uv run delta-fock-bench caffeine
uv run python scripts/benchmark_pyscf.py data/molecules/benzene.xyz alanine_dipeptide
```

On Apple Silicon, the lockfile selects the native PySCF 2.15.0 wheel.

Run the Python integration tests:

```sh
uv sync --extra dev
uv run pytest python/tests/test_pyscf_plugin.py -v
```

---

## Install & Test (Rust)

### Prerequisites

- **Rust toolchain (edition 2024, Rust ≥ 1.85):** install via [rustup.rs](https://rustup.rs/).
- *(Optional)* **[uv](https://docs.astral.sh/uv/) + Python 3.11–3.13** — only needed if you want to train ML models in `ml/` or regenerate PySCF reference data in `scripts/`. The entire Rust library, CLI, examples, and test suite run without Python.

### 1. Clone and run the test suite

Always use `--release` — the integral routines are ~50× slower in debug builds.

```sh
git clone https://github.com/evancoons22/delta-fock.git
cd delta-fock
cargo test --release
```

This builds the library and verifies Boys functions, one- and two-electron integrals, RHF energies, analytic gradients, geometry optimization, QM/MM embedding, CPHF response, stability analysis, Hessians, P-RFO transition states, physical invariants, and pure-Rust `DeltaFockModel` parity against PyTorch.

### 2. Run the CLI

Compute an RHF single-point energy, nuclear gradient, or optimized geometry for any `.xyz` file:

```sh
# Single-point energy (water, cc-pVDZ)
cargo run --release -- data/molecules/h2o.xyz cc-pvdz

# Include analytic nuclear gradient (dE/dR)
cargo run --release -- data/molecules/h2o.xyz cc-pvdz --gradient

# Optimize molecular geometry with BFGS
cargo run --release -- data/molecules/h2o.xyz cc-pvdz --optimize

# Use Cartesian d-functions (e.g., standard 6-31G*)
cargo run --release -- data/molecules/h2o.xyz 6-31g* --cartesian
```

Built-in basis sets: `sto-3g`, `6-31g`, `6-31g*`, `cc-pvdz`. Sample geometries live in `data/molecules/`.

### 3. Run the walkthrough examples

Seven self-contained examples demonstrate everything from step-by-step SCF to native Rust `DeltaFockModel` inference:

```sh
cargo run --release --example 01_water_walkthrough          # Step-by-step HF on water/STO-3G
cargo run --release --example 02_h2_dissociation            # H2 potential curve & RHF dissociation failure
cargo run --release --example 03_scf_convergence            # Initial guesses, DIIS, and multiple SCF solutions
cargo run --release --example 04_basis_sets                 # Basis-set convergence & Koopmans' theorem
cargo run --release --example 05_performance                # Integral/SCF timings and Rayon thread scaling
cargo run --release --example 06_gradients_and_optimization # Analytic gradients & BFGS relaxation
cargo run --release --example 07_delta_fock                 # Pure-Rust DeltaFockModel benchmark & Harris bracket
```

### 4. Optional: ML training & PySCF validation

```sh
# Python ML environment (PyTorch CPU)
cd ml && uv sync

# Regenerate PySCF reference fixtures (isolated, no local install required)
uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0 python scripts/gen_refs.py
```

See [ml/README.md](ml/README.md) and the `Reproduce` sections in [docs/research/](docs/research/README.md) for experiment commands.

---

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Pure-Rust library: molecule, basis, McMurchie–Davidson integrals, RHF/DIIS, gradients, BFGS, CPHF response, Hessians, P-RFO, native `DeltaFockModel` (`src/delta_fock.rs`), and optional PyO3 bindings (`src/python.rs`) |
| `python/` | `delta-fock` Python package (`delta_fock.accelerate`, `delta_fock.RKS`, `delta-fock-bench` CLI, bundled `.dfnet` weights, and pytest suite) |
| `examples/` | Seven runnable, commented walkthroughs (`01`–`07`) |
| `tests/` | Validation against PySCF reference fixtures (`tests/reference/`) and physical invariants |
| `data/` | Basis sets (Basis Set Exchange JSON), molecule `.xyz` geometries, and theozyme reaction benchmarks |
| `ml/` | PyTorch training/evaluation for learned potentials (`chemrl/`), RL active-site design (`theozyme/`), and `DeltaFockNet` (`delta_fock/`) |
| `scripts/` | PySCF reference generation, DFT datasets, and benchmarking scripts |
| `docs/paper/` | Research paper PDF, LaTeX source, and figure-generation script |
| `docs/research/` | Dated research log with raw-data links and reproduction commands ([index](docs/research/README.md)) |
| `docs/` | [GUIDE.md](docs/GUIDE.md) (theory-to-code guide), [DESIGN.md](docs/DESIGN.md) (roadmap), [RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md) |

Contributors and agents: see [AGENTS.md](AGENTS.md) for conventions and research-logging rules.
