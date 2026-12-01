---
title: Cross-stack performance audit and Tier 1 optimizations across Rust and ML
date: 2026-12-01
updated: 2026-12-01
status: concluded
tags: [performance, scf, response, transition-states, ml, design]
branch: parallel-performance-review
follows:
  - 2026-11-30-batched-radial-message-projections.md
  - 2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md
  - 2026-11-27-electronic-response-and-rl-theozyme-design.md
superseded_by:
code:
  - .cargo/config.toml
  - src/integrals/hermite.rs
  - src/linalg.rs
  - src/scf.rs
  - src/response.rs
  - src/hessian.rs
  - src/saddle.rs
  - src/bin/theozyme.rs
  - ml/theozyme/sites.py
  - ml/theozyme/search.py
  - ml/delta_fock/predict.py
results:
  - ml/results/performance/tier1_rust_before.json
  - ml/results/performance/tier1_rust_after.json
  - ml/results/performance/tier1_rust_no_v3.json
  - ml/results/performance/tier1_python_before.json
  - ml/results/performance/tier1_python_after.json
---

# Cross-stack performance audit and Tier 1 optimizations across Rust and ML

## Summary

- **Theozyme search (`ml/theozyme`)**: Caching `Sites.separation` via `functools.cached_property` and vectorizing `Actions.mask` cut `Actions.mask` from **14.13 ms → 0.022 ms (650×)**, `greedy` from **57.21 ms → 0.24 ms (235×)**, `beam(width=128)` from **5494.4 ms → 105.1 ms (52.3×)**, and `anneal(steps=5000)` from **575.7 ms → 194.2 ms (2.96×)** with bit-identical designs and scores.
- **Batched PyTorch inference (`ml/delta_fock/predict.py`)**: Grouping test entries by molecule and using `@torch.inference_mode()` cut mean inference time on 24 benzene/ethylene geometries from **59.00 ms → 5.05 ms/geometry (11.7×)** (subprocess wall time **3064.6 → 1678.4 ms**) with **0.0** max difference vs unbatched inference.
- **Rust `Rhf::clone` (`Arc<EriTensor>` + cached orthogonalizer `X`)**: Wrapping `Integrals.eri` in `Arc<EriTensor>` and caching `X` in `Rhf` via `OnceLock` cut 8× `Rhf::clone()` on benzene/6-31G\* from **283.11 ms → 0.26 ms (~1090×)**, eliminating ~0.7 GB of transient ERI copies per `theozyme::eval` / `stability` call.
- **Rust CPHF / stability (`src/response.rs`, `src/linalg.rs`)**: Sharing one `MoEri` build across singlet and triplet Hessians in `stability()` and switching `OrbitalHessian::eigenvalues()` to eigenvalues-only `sym_eigenvalues` cut formaldehyde/6-31G\* `stability()` from **71.09 → 32.41 ms (2.19×, 1T)** and **66.97 → 29.05 ms (2.31×, 8T)**, and `charge_response_with_densities()` from **39.47 → 33.83 ms (1.17×, 1T)**.
- **Rust SIMD (`-C target-cpu=x86-64-v3`) & `HermiteR::compute`**: Enabling `x86-64-v3` (AVX2 + FMA) improved `DeltaFockModel::predict` on dimethyl ether from **0.592 → 0.538 ms (1T, 1.10×)** and **0.442 → 0.419 ms (8T)** vs default `x86-64` on the same code (with max |ΔF| vs PyTorch unchanged at `5.96e-8` Eh). Eliminating `dim⁴` zeroing and branching in `HermiteR::compute` plus passing converged reference densities into `numerical_hessian_with_guess` passed all 44 release tests (`cargo test --release`) and fixed a pre-/post-alignment step mismatch in embedded `saddle.rs` trust-radius ratios.

## Question

A 7-way parallel performance audit across the Rust quantum-chemistry engine (`integrals`, `scf`, `linalg`, `gradient`, `response`, `hessian`, `optimize`, `saddle`, `delta_fock`) and Python ML/theozyme pipelines (`ml/delta_fock`, `ml/theozyme`) produced ranked optimization candidates. Which low-effort, high-return ("Tier 1") changes deliver verified speedups while preserving full numerical accuracy against PySCF and PyTorch baselines?

## Setup

- **Hardware:** Intel Core i7-8665U (4 physical cores / 8 threads, AVX2 + FMA = `x86-64-v3`, 15W mobile TDP).
- **Tier 1 changes implemented:**
  1. `.cargo/config.toml`: set `rustflags = ["-C", "target-cpu=x86-64-v3"]` for `x86_64-unknown-linux-gnu`.
  2. `src/integrals/hermite.rs`: removed `dim⁴` zero-fill in `HermiteR::compute` and split the recursion into three branch-free sweeps over disjoint `split_at_mut` slices (`cur`/`nxt`).
  3. `src/linalg.rs` & `src/response.rs`: added `sym_eigenvalues` (`faer::Mat::self_adjoint_eigenvalues`), built singlet and triplet orbital Hessians from a single `MoEri` pass in `stability()`, and removed div/mod + upper-triangle duplication in `OrbitalHessian::build_matrix`.
  4. `src/scf.rs` & `src/bin/theozyme.rs`: stored `Integrals.eri` as `Arc<EriTensor>`, cached the orthogonalizer `X` in `Rhf` (`OnceLock<(u64, Arc<Mat<f64>>)>`), fused `Rhf::fock` in place, skipped wasted DIIS extrapolation on the converged iteration, and switched `theozyme::stability` to `map_init`.
  5. `src/hessian.rs`, `src/saddle.rs`, `src/bin/theozyme.rs`: added `numerical_hessian_with_guess` so `saddle` and `theozyme` reuse the already-converged reference density instead of running a redundant cold SCF; moved `saddle`'s quadratic `predicted` step evaluation after `align_to` so `actual / predicted` compares the same aligned step in embedded runs.
  6. `ml/theozyme/sites.py` & `ml/theozyme/search.py`: memoized `Sites.separation` with `@cached_property` and vectorized `Actions.mask`.
  7. `ml/delta_fock/predict.py`: switched to `@torch.inference_mode()` and batched test geometries by `(name, z)` using `DeltaFockNet.forward_batch`.
- **Verification:** `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, full `cargo test --release` (44 tests including PySCF references and PyTorch parity), plus parity assertions inside `scripts/bench_tier1.py` and `examples/08_tier1_bench.rs`.

## Results

### 1. Python ML & theozyme search

`cd ml && uv run python ../scripts/bench_tier1.py --tag before` → `ml/results/performance/tier1_python_before.json`
`cd ml && uv run python ../scripts/bench_tier1.py --tag after` → `ml/results/performance/tier1_python_after.json`

| Benchmark | Before (ms) | After (ms) | Speedup | Parity |
|---|---:|---:|---:|---|
| `theozyme` `Actions.mask` (`S=48`) | 14.128 | 0.022 | **650.4×** | exact (`50/50` random designs) |
| `theozyme` `greedy` (`S=48`) | 57.209 | 0.244 | **234.9×** | bit-identical (`-0.0815666057`) |
| `theozyme` `beam(width=128)` (`S=48`) | 5494.388 | 105.116 | **52.3×** | bit-identical (`-0.0815666057`) |
| `theozyme` `anneal(steps=5000)` (`S=48`) | 575.687 | 194.221 | **2.96×** | bit-identical (`-0.0469667354`) |
| `predict.py` inference (`24` geoms, mean/geom) | 59.001 | 5.052 | **11.68×** | max diff `0.0` Eh |
| `predict.py` total inference (`24` geoms) | 1416.026 | 121.252 | **11.68×** | max diff `0.0` Eh |
| `predict.py` subprocess wall time | 3064.556 | 1678.418 | **1.83×** | max diff `0.0` Eh |

What this shows:

1. Recomputing the `(S, S)` pairwise distance matrix inside every `Sites.allowed` call dominated all theozyme searches; caching it plus vectorizing `Actions.mask` yields 50–650× speedups on mask/greedy/beam.
2. Batching `predict.py` by molecule amortizes PyTorch dispatch and per-molecule graph setup across geometries for an 11.7× kernel speedup (1.83× full subprocess wall including Python/PyTorch startup) with zero numerical drift.

### 2. Rust engine benchmarks

`cargo run --release --example 08_tier1_bench -- before` → `ml/results/performance/tier1_rust_before.json`
`RUSTFLAGS="" cargo run --release --example 08_tier1_bench -- no_v3` → `ml/results/performance/tier1_rust_no_v3.json`
`cargo run --release --example 08_tier1_bench -- after` → `ml/results/performance/tier1_rust_after.json`

| Benchmark | Before (ms) | After, `x86-64` (ms) | After, `x86-64-v3` (ms) | Speedup (After v3 vs Before) | Parity |
|---|---:|---:|---:|---:|---|
| `Rhf::clone` × 8 (benzene / 6-31G\*) | 283.110 | 0.261 | 0.260 | **1090.9×** | `E = -230.7014650225` Eh |
| `stability()` (formaldehyde / 6-31G\*, 1T) | 71.093 | 33.360 | 32.409 | **2.19×** | singlet/triplet match to `1e-14` |
| `stability()` (formaldehyde / 6-31G\*, 8T) | 66.970 | 28.846 | 29.048 | **2.31×** | singlet/triplet match to `1e-14` |
| `charge_response_with_densities` (form. / 6-31G\*, 1T) | 39.469 | 32.918 | 33.831 | **1.17×** | lowest eig match to `1e-14` |
| `DeltaFockModel::predict` (DME, 1T) | 0.550 | 0.592 | 0.538 | **1.02×** (**1.10×** vs `no_v3`) | max diff `5.96e-8` Eh |
| `DeltaFockModel::predict` (DME, 8T) | 0.488 | 0.442 | 0.419 | **1.16×** (**1.06×** vs `no_v3`) | max diff `5.96e-8` Eh |
| Warm SCF × 20 (formaldehyde / 6-31G\*, 1T) | 28.969 | 27.524 | 30.498 | 0.95× (see Caveats) | exact |
| `compute_eri` (formaldehyde / 6-31G\*, 1T) | 152.120 | 172.235 | 182.292 | 0.83× (thermal, see Caveats) | PySCF ref pass |
| `compute_eri` (benzene / 6-31G\*, 8T) | 3694.620 | 3634.407 | 4105.625 | 0.90× (thermal, see Caveats) | PySCF ref pass |
| `optimize_saddle` (HCN / 6-31G, 8T) | 6965.934 | 6950.018 | 7391.052 | 0.94× (`44→42` SCFs) | `E = -92.7236996690` Eh |
| `optimize_saddle` embedded (HCN / 6-31G, 8T) | 6772.385 | 7068.448 | 6966.296 | 0.97× (`42→40` SCFs) | `E = -92.7311942124` Eh |

What this shows:

1. Structural Rust changes (`Arc<EriTensor>` in `Integrals`, shared `MoEri` + `sym_eigenvalues` in `response.rs`) deliver large, noise-immune wins (**1091×** on `Rhf::clone`, **2.2–2.3×** on `stability()`, **1.17×** on `charge_response_with_densities()`).
2. In a 3-round interleaved comparison of `x86-64-v3` vs default `x86-64` on the same code, `x86-64-v3` was consistently faster on `DeltaFockModel::predict` (1T medians **0.584 vs 0.744 ms**, **1.27×**; cool Round 1 **0.499 vs 0.739 ms**, **1.48×**) and slightly faster on 1T formaldehyde ERI (medians **172.9 vs 176.7 ms**; cool Round 1 **152.8 vs 170.3 ms**).
3. On HCN/6-31G (`N = 3` atoms), reusing `current.density` in `numerical_hessian_with_guess` removes 2 cold reference SCFs out of 44 total (42 actual vs 44 previously), a ~4.5% reduction in SCF calls that is below the thermal variance of this 15W CPU; the relative saving grows for larger molecules or when `recompute_hessian_every` is enabled.

## What did not work

- **Claimed redundant final diagonalization in `Rhf::run` (`src/scf.rs:700`):** Code inspection showed the audit finding was a false positive on converged SCF runs — `break` at `src/scf.rs:694` already skips the loop-end `diagonalize(&next_f, &x)`, so the post-loop `diagonalize(&f, &x)` is the *only* diagonalization of the final converged Fock matrix `f` and is required for exact `orbital_energies` and `coefficients`. Instead, we skipped only the genuinely wasted `diis.extrapolate(f.clone(), error)` call on the converged iteration.
- **First pass of `HermiteR::compute` without `split_at_mut`:** Direct `self.work[base_c + v]` indexing inside the 3-sweep refactor kept bounds checks and potential aliasing; refactoring to disjoint `split_at_mut` slices (`cur`, `nxt`) cleaned up codegen and passed all integral/gradient PySCF tests.
- **Small-`N` sensitivity of cached orthogonalizer `X`:** For formaldehyde/6-31G\* (`N = 32`), `sym_eigen(S)` is ~30 µs, so caching `X` only moves 20 warm SCFs by ~2% (below thermal jitter). The real payoff is at larger `N` (e.g., benzene `N = 96` in `theozyme::eval` / `run_bracket_gated`).

## Caveats

- **Thermal throttling on the test host:** This machine (Intel i7-8665U, 15W mobile TDP) was under load (`load average ~5.5`, CPU scaling dropping to 800 MHz during sustained multi-threaded runs), creating ±10–20% drift between non-interleaved Rust runs (`before` vs `after`). Small (<10%) changes such as `HermiteR::compute` and skipping 2 cold SCFs on 3-atom HCN fall within this thermal band; multi-round interleaved runs were used to confirm `x86-64-v3` on `delta_fock` and ERI.
- **`.cargo/config.toml` portability:** `target-cpu=x86-64-v3` is scoped to `[target.x86_64-unknown-linux-gnu]`, which covers post-2013 Intel/AMD Linux hosts without affecting macOS/ARM targets, but older pre-AVX2 x86-64 Linux CPUs would need to override `RUSTFLAGS`.
- **`scripts/bench_tier1.py` `predict.py` benchmark:** Uses a synthetic 24-geometry benzene + ethylene dataset (matching `DeltaFockNet` 6-31G\* shells and `use_phys_in=True`) rather than a full PySCF-generated `.npz` checkpoint, since `.pt` checkpoints are not committed in git.

## Reproduce

```sh
# Verify formatting, lints, and full release test suite (~30 s)
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release

# Rust Tier 1 benchmark (~45 s)
cargo run --release --example 08_tier1_bench -- after

# Python Tier 1 benchmark (~10 s)
cd ml && uv run python ../scripts/bench_tier1.py --tag after
```

## Files

| Path | What |
|---|---|
| `.cargo/config.toml` | `x86-64-v3` (AVX2 + FMA) rustflags for `x86_64-unknown-linux-gnu` |
| `src/integrals/hermite.rs` | Non-zeroing, branch-free `split_at_mut` `HermiteR::compute` |
| `src/linalg.rs` | Eigenvalues-only `sym_eigenvalues` helper |
| `src/scf.rs` | `Arc<EriTensor>`, cached orthogonalizer `X`, fused `fock()`, skip DIIS on convergence |
| `src/response.rs` | Shared `MoEri` in `stability()`, symmetric triangle build, `sym_eigenvalues` |
| `src/hessian.rs` | `numerical_hessian_with_guess` reusing converged reference density |
| `src/saddle.rs` | Post-alignment `predicted` step fix + `numerical_hessian_with_guess` |
| `src/bin/theozyme.rs` | `numerical_hessian_with_guess` in `model`, `map_init` in `stability` |
| `ml/theozyme/sites.py` | `@cached_property` on `Sites.separation` |
| `ml/theozyme/search.py` | Vectorized `Actions.mask` |
| `ml/delta_fock/predict.py` | Batched per-molecule inference + `@torch.inference_mode()` |
| `examples/08_tier1_bench.rs` | Reproducible Rust benchmark harness |
| `scripts/bench_tier1.py` | Reproducible Python benchmark & parity harness |
| `ml/results/performance/tier1_rust_before.json` | Rust baseline measurements |
| `ml/results/performance/tier1_rust_after.json` | Rust post-Tier-1 (`x86-64-v3`) measurements |
| `ml/results/performance/tier1_rust_no_v3.json` | Rust post-Tier-1 (`x86-64` baseline CPU) measurements |
| `ml/results/performance/tier1_python_before.json` | Python baseline measurements |
| `ml/results/performance/tier1_python_after.json` | Python post-Tier-1 measurements |

## Next steps

1. **Start here — Tier 2 Rust SCF & ERI kernels:** Restructure `build_jk` (`src/scf.rs:109-146`, 70–88% of SCF time) around constant-`k` contiguous runs, and vectorize `contract_ket` (`src/integrals/two_electron.rs:135-161`, 46% of ERI time) by folding `(-1)^(τ+ν+φ)` into `E^{cd}`.
2. **Tier 2 ML training speedup:** Cache `_extract_node_phys` / `_extract_pair_phys` once per dataset group in `ml/delta_fock/train.py` (~60% faster forward pass during training/eval).
3. **Tier 2 gradients & response:** Add `l+1` derivative Schwarz + density screening in `eri_gradient` (`src/integrals/two_electron.rs:373`), partial occupied-first AO→MO transform in `MoEri::new` (`src/response.rs:53`), and persistent trust-radius step control in `src/optimize.rs:245`.
