---
title: Batched SIMD integral engine for ERIs and analytic gradients
date: 2026-12-24
updated: 2026-12-26
status: concluded
tags: [performance, scf, geometry, transition-states]
branch: find-10x-speedup
follows:
  - 2026-12-01-cross-stack-performance-audit-and-optimizations.md
superseded_by:
code:
  - src/integrals/pairs.rs
  - src/integrals/simd.rs
  - src/integrals/two_electron.rs
  - src/boys.rs
  - src/scf.rs
  - src/gradient.rs
  - examples/09_integral_engine_bench.rs
results:
  - ml/results/performance/integral_engine_before.json
  - ml/results/performance/integral_engine_after.json
  - ml/results/performance/integral_engine_pyscf.json
---

# Batched SIMD integral engine for ERIs and analytic gradients

## Summary

- RHF energy + analytic gradient is **15–77× faster** on every system tested: benzene/6-31G\* **36.3 → 1.15 s (32×)**, benzene/cc-pVDZ **214 → 2.79 s (77×)**, 8 threads.
- By phase: ERIs **12–44×**, gradient **17–89×**, SCF iterations 1–3.6× (no gain on the smallest molecules).
- Whole workflows gain the same way: methanol/6-31G\* relaxation **9.27 → 0.55 s (17×)**, HCN/6-31G saddle search **6.64 → 0.40 s (17×)**, with the same steps and energies.
- This is not an approximation. Every ERI agrees with the old engine to **4×10⁻¹⁴** and every gradient component to **1.3×10⁻¹¹** hartree/bohr.
- The gradient, not the ERIs, was the main cost: 89% of an energy + gradient on benzene/6-31G\*.

## Question

Is there another order of magnitude in the exact engine, without giving up accuracy? The
[2026-12-01 audit](2026-12-01-cross-stack-performance-audit-and-optimizations.md) sped up
the code around the integrals but left the integrals themselves unchanged. They set the
cost of every relaxation, Hessian, saddle search and training label in this project.

## Setup

- **Hardware:** Intel Core i7-8665U (4 cores / 8 threads, 15 W), `x86-64-v3` build.
- **Baseline:** commit `03047a4`, with the same benchmark file copied in.
- **Success criterion:** ≥ 10× on energy + gradient, ERIs unchanged to 10⁻¹², gradients to 10⁻¹⁰.

What changed:

1. **Batching.** Shell pairs with equal angular momenta form a class. One bra pair meets all ket pairs of a class, four ket primitives at a time, one per SIMD lane.
2. **Work moved out of the primitive loop.** Contraction coefficients, the spherical transformation and the prefactor are folded into E once per pair. The ket's E is applied after the sum over bra primitives. Only the non-zero entries of E are visited.
3. **Tabulated Boys function** with a 7-term Taylor expansion, instead of a series of up to ~100 terms.
4. **Primitive-level Schwarz screening** (10⁻¹⁶). Primitives are sorted by bound, so loops stop early.
5. **Shared exponents.** Shells on one atom whose exponents overlap (cc-pVDZ) are merged, so their primitives are visited once.
6. **Gradient.** Each unordered pair of shells is visited once and gives the derivatives on both centres. The derivative is written as a shift of P plus a change of A − B, with the density summed into Hermite functions first. There was no screening before; now a derivative Schwarz bound times the density is used (10⁻¹³).
7. **`build_jk`** works on contiguous runs in `l`. The one-electron matrices and their gradient run in parallel.

## Results

### 1. Energy and gradient

`examples/09_integral_engine_bench.rs` → `integral_engine_before.json`, `integral_engine_after.json`. Best times in ms.

| System | N | Threads | ERI | SCF | Gradient | Energy + gradient |
|---|---:|---:|---:|---:|---:|---:|
| H₂O / cc-pVDZ | 24 | 1 | 102 → 6.5 (15.7×) | 3.4 → 2.8 | 702 → 24.9 (28×) | 809 → 35.3 (**23×**) |
| H₂O / cc-pVDZ | 24 | 8 | 27.9 → 1.9 (14.6×) | 2.2 → 2.4 | 224 → 6.6 (34×) | 255 → 11.6 (**22×**) |
| Formaldehyde / 6-31G\* | 32 | 1 | 146 → 12.1 (12.1×) | 7.7 → 6.3 | 1020 → 60.5 (17×) | 1176 → 80.7 (**15×**) |
| Formaldehyde / 6-31G\* | 32 | 8 | 39.8 → 3.2 (12.3×) | 5.7 → 5.6 | 319 → 15.5 (21×) | 365 → 24.8 (**15×**) |
| Ethanol / 6-31G\* | 54 | 1 | 1314 → 82.7 (15.9×) | 94.5 → 34.0 | 9892 → 443 (22×) | 11304 → 569 (**20×**) |
| Ethanol / 6-31G\* | 54 | 8 | 383 → 21.1 (18.2×) | 38.0 → 18.6 | 3264 → 121 (27×) | 3732 → 162 (**23×**) |
| Propane / cc-pVDZ | 82 | 8 | 3481 → 116 (30×) | 183 → 50.4 | 29964 → 560 (53×) | 33640 → 736 (**46×**) |
| Benzene / 6-31G | 66 | 8 | 1700 → 85.8 (19.8×) | 70.6 → 27.4 | 16068 → 409 (39×) | 17848 → 525 (**34×**) |
| Benzene / 6-31G\* | 96 | 8 | 3861 → 180 (21.5×) | 222 → 79.7 | 32195 → 882 (36×) | 36291 → 1147 (**32×**) |
| Benzene / cc-pVDZ | 114 | 8 | 20890 → 472 (44×) | 452 → 132 | 192984 → 2179 (89×) | 214357 → 2793 (**77×**) |

What this shows:

1. The gain exceeds 10× everywhere, including on one thread, so it does not come from better threading.
2. cc-pVDZ gains most because of the shared exponents.
3. Largest differences from the old engine: 3.6×10⁻¹⁴ for ERIs, 1.3×10⁻¹¹ for gradients (`max_abs_diff_*` in the "after" file). Energies agree to 2×10⁻¹² Eh, with equal iteration counts.

### 2. Whole workflows

Commands under Reproduce, 8 threads.

| Workflow | Before | After | Speedup | Agreement |
|---|---:|---:|---:|---|
| Relax methanol / 6-31G\* (10 steps) | 9.27 s | 0.55 s | **17×** | −115.034237334852 Eh in both |
| HCN saddle / 6-31G (42 evaluations) | 6.64 s | 0.40 s | **17×** | energy to 10⁻¹³ Eh |
| HCN saddle in point charges (40 evaluations) | 6.42 s | 0.41 s | **16×** | energy to 2×10⁻¹³ Eh |

### 3. Compared with PySCF 2.11.0

`scripts/pyscf_timing.py` → `integral_engine_pyscf.json`. Benzene, PySCF's better thread count (4), against the 8-thread table above.

| Basis | PySCF energy | PySCF gradient | delta-fock energy + gradient |
|---|---:|---:|---:|
| 6-31G\* | 1.25 s | 4.69 s | 1.15 s |
| cc-pVDZ | 3.43 s | 9.07 s | 2.79 s |

delta-fock was far slower than PySCF here and is now faster on this machine. See Caveats
before quoting this.

### 4. One Fock build against a full SCF

`examples/07_delta_fock.rs`, benzene/6-31G\*, 8 threads, ERIs excluded, medians of seven
runs (2026-12-26). The paper quotes these in place of the 167.0 and 1419.0 ms from
[2026-11-30](2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md).

| | Runs (ms) | Median |
|---|---|---:|
| 13-cycle SCF | 99.9, 90.7, 87.4, 99.0, 89.7, 86.4, 82.5 | 89.7 ms |
| `Rhf::harris_bracket` (1 Fock build) | 7.0, 7.2, 7.1, 7.0, 10.5, 13.4, 6.9 | 7.1 ms (**12.6×**) |

## What did not work

- **Batching alone left cc-pVDZ behind.** The first version took 1088 ms for benzene/cc-pVDZ ERIs and 5.96 s for energy + gradient. Merging shells with shared exponents brought these to 450 ms and 2.64 s. (Development runs; not saved as result files.)
- **Small molecules gain little in SCF.** Below about 40 functions, linear algebra and thread overhead dominate, not J/K.

## Caveats

- **Old-engine timings of the larger systems are single passes**, since each took 18–214 s. The laptop CPU throttles, so treat individual factors as good to about ±20%. The smallest total gain is 15×.
- **The old and new runs were not interleaved**, except for the methanol relaxation (two alternating rounds, 9.25/9.29 s vs 0.56/0.54 s).
- **The PySCF comparison is one machine and one molecule**, with the generic PyPI wheel. PySCF's own 8-thread times varied by about 2× between runs. It does not show that this engine beats libcint in general.
- **Benzene is planar**, which makes more entries of E vanish. Ethanol and propane are not planar and gain 20–46×.
- **ERIs are still stored in memory** (N⁴/8). This makes them cheaper to compute, not to store, so the practical limit of ~250 functions is unchanged.
- **The PySCF plugin (`delta_fock.accelerate`) is unaffected.** It uses PySCF's integrals.

## Reproduce

```sh
# Tests, including the direct-formula and finite-difference checks (~2 min with the build)
cargo test --release

# New engine (~30 s)
cargo run --release --example 09_integral_engine_bench -- ml/results/performance/integral_engine_after.json

# Old engine (~6 min). Save its integrals, then check the new ones against them.
git worktree add /tmp/df-before 03047a4
cp examples/09_integral_engine_bench.rs /tmp/df-before/examples/
mkdir -p /tmp/df-ref
(cd /tmp/df-before && cargo run --release --example 09_integral_engine_bench -- /tmp/before.json --save /tmp/df-ref)
cargo run --release --example 09_integral_engine_bench -- /tmp/after.json --check /tmp/df-ref

# Workflows; run in both checkouts. Example 08 also writes ml/results/performance/tier1_rust_<tag>.json.
time target/release/delta-fock data/molecules/ch3oh.xyz '6-31g*' --optimize
cargo run --release --example 08_tier1_bench -- engine

# One Fock build against a full SCF; repeat and take medians (the paths skip the ML benchmark)
cargo run --release --example 07_delta_fock -- \
  ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet /nonexistent /tmp/unused.json

# PySCF (~2 min)
uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0 \
  python scripts/pyscf_timing.py ml/results/performance/integral_engine_pyscf.json
```

## Files

| Path | What |
|---|---|
| `src/integrals/pairs.rs` | Pair classes, shared-exponent blocks, Hermite numbering, R recursion, bounds |
| `src/integrals/simd.rs` | Four-lane `f64` type, no intrinsics or `unsafe` |
| `src/integrals/two_electron.rs` | Batched ERI and gradient kernels |
| `src/boys.rs` | `BoysTable` |
| `src/scf.rs` | Vectorised `build_jk` |
| `tests/integrals.rs` | New checks with f shells and shared exponents |
| `examples/09_integral_engine_bench.rs` | Benchmark and old/new comparison |
| `ml/results/performance/integral_engine_*.json` | Raw timings |

## Next steps

1. **Start here: direct SCF.** ERIs are now cheap enough to recompute, which would lift the ~250-function memory limit. Contract batches into J and K instead of storing them, with density screening on ΔP.
2. **Visit each unordered pair of pairs once in the gradient**, using ∂/∂Q = −∂/∂P. This removes half of the R evaluations; the gradient is still ~77% of the total.
3. **Regenerate larger training sets.** Labels that took minutes now take seconds.
