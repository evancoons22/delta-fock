---
title: Apple Silicon PySCF benchmark
date: 2026-12-05
updated: 2026-12-05
status: concluded
tags: [scf, performance, tooling]
branch: ml-hf-training-community
follows: [2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md]
superseded_by:
code: [scripts/benchmark_pyscf.py, python/delta_fock/benchmark.py, pyproject.toml]
results:
  - ml/results/delta_fock/pyscf_benchmark_caffeine_m1pro_default.json
  - ml/results/delta_fock/pyscf_benchmark_caffeine_m1pro_gateoff.json
---

# Apple Silicon PySCF benchmark

## Summary

- The original lockfile selected PySCF 2.15.1, which has no macOS arm64 wheel. Its source build failed because `libxcfun.patch` was absent.
- Excluding that release on macOS arm64 selects the PySCF 2.15.0 native wheel. All four Python integration tests pass.
- The default caffeine run completes and returns the same energy as PySCF to the displayed precision. Its 111.28 kcal/mol bracket exceeds the default 100 kcal/mol threshold, so the calculation falls back to SCF.
- With the gate disabled, the benchmark completes in one exact Fock build and the energy is 4.729 kcal/mol below the converged PySCF reference.
- A clean environment with Cargo and Rustup off `PATH` installed the native wheel, loaded its bundled model, and completed the water smoke test.

## Question

Can the caffeine benchmark complete on Apple Silicon, and which Python installation paths require a Rust toolchain?

## Setup

Run the default caffeine comparison from the repository root on an Apple M1 Pro.

## Results

The PyO3 extension built for arm64 even though this host defaults to an Intel Rust toolchain. The installed PySCF wheel reports one thread by default on this host.

The requested command printed these values for B3LYP/def2-SVP. [Recorded output](../../ml/results/delta_fock/pyscf_benchmark_caffeine_m1pro_default.json)

| Path | Energy (Eh) | Wall time (s) | Work reported by CLI |
|---|---:|---:|---|
| PySCF | −679.88124287 | 80.992 | 14 SCF cycles |
| delta-fock | −679.88124287 | 65.475 | 14 Fock builds with fallback |

The gate-disabled diagnostic used the same benchmark function and settings, with `fallback_threshold_kcal=None`. [Recorded output](../../ml/results/delta_fock/pyscf_benchmark_caffeine_m1pro_gateoff.json)

| Path | Energy (Eh) | Wall time (s) | Work reported by CLI |
|---|---:|---:|---|
| PySCF | −679.88124287 | 50.776 | 14 SCF cycles |
| delta-fock | −679.88877904 | 15.785 | 1 exact Fock build |

Building from source runs Maturin and uses Cargo and the Rust compiler. Maturin's build backend can provision a temporary toolchain when Cargo is absent. A compatible wheel already includes the compiled extension and checkpoint.

## What did not work

PySCF 2.15.1 fell back to a CMake build on macOS arm64. The build reached libxcfun and stopped when CMake could not apply the missing patch.

## Caveats

The investigation covers one host and one sample per gate setting. Rust builds ran concurrently, and the PySCF reference wall time varied across runs. The default run's energies are recorded at CLI display precision.

## Reproduce

```sh
uname -m
sysctl -n machdep.cpu.brand_string
uv run python -c 'import platform, pyscf; print(platform.machine(), pyscf.__version__, pyscf.lib.num_threads())'
# About 2.5 minutes of calculation with the default gate.
uv run python scripts/benchmark_pyscf.py caffeine
# About a minute of calculation in the gate-disabled diagnostic.
uv run python scripts/benchmark_pyscf.py caffeine --threshold 0
uv run --locked --extra dev pytest python/tests/test_pyscf_plugin.py -q
cargo fmt --check
cargo build --release
cargo test --release
```

The wheel smoke test used CPython 3.11. From the repository root, after the project environment is installed:

```sh
wheel_dir=$(mktemp -d)
python_executable="$PWD/.venv/bin/python"
uv_executable=$(command -v uv)
"$uv_executable" build --wheel --python "$python_executable" --out-dir "$wheel_dir"
(
    cd "$wheel_dir"
    export PATH=/usr/bin:/bin
    ! command -v cargo
    ! command -v rustup
    "$uv_executable" venv --python "$python_executable" .venv
    "$uv_executable" pip install --python .venv/bin/python --only-binary :all: delta_fock-*.whl
    .venv/bin/python -c 'from delta_fock.benchmark import benchmark_molecule; r = benchmark_molecule("water"); assert r["delta_fock_builds"] == 1 and not r["fell_back"]'
)
```

## Files

- [Benchmark wrapper](../../scripts/benchmark_pyscf.py)
- [Benchmark CLI](../../python/delta_fock/benchmark.py)
- [Python build configuration](../../pyproject.toml)

## Next steps

1. **Start here.** When upgrading PySCF, verify the new release has a macOS arm64 wheel and rerun the caffeine comparison.
