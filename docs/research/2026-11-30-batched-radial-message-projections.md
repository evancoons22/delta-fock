---
title: Batched radial message projections
date: 2026-11-30
updated: 2026-11-30
status: concluded
tags: [ml, performance]
branch: inference-performance
follows: [2026-11-30-delta-fock-inference-phase-profile.md]
superseded_by:
code: [src/delta_fock.rs, tests/delta_fock.rs]
results: [ml/results/delta_fock/message_batch_motifs_dfjxc0.json, ml/results/delta_fock/message_phase_motifs_dfjxc0.json]
---

# Batched radial message projections

## Summary

- PaiNN phase latency fell by 31.5–37.2% in the four-thread benchmark. Full prediction latency fell by 10.3–20.8% on the same inputs.
- The production predictor now batches the shared PaiNN affine transformations across atoms and directed edges. It uses sequential faer matrix multiplication inside the existing Rayon inference pipeline.
- Radial features occupy contiguous columns. The filter temporary covers up to 128 edges at a time. The edge sum at each destination follows its prior order.
- The scalar message and update networks operate on all atom columns. Stacking the two vector weights allows one multiplication over all atoms and Cartesian components.

## Question

Does batching the shared projections reduce both the PaiNN phase time and full prediction latency relative to the packed, per-edge and per-atom engine?

## Setup

The seven cases span 9–24 atoms and 72–246 AOs. The optional rings checkpoint and fixture used in the previous profile were unavailable. We regenerated real DF-JXC0 and overlap matrices for the repository geometries using PySCF 2.11.0 and the def2-SVP spherical basis. Both builds used the same committed motif checkpoint. Independent references came from the PyTorch model loaded with those exact weights.

The release benchmark used rustc 1.99.1 on an Intel i7-8665U. We alternated process order for six paired runs. After warm-up, each process measured 32 predictions per molecule and thread count. Full latency is the median across six process upper medians. Separate instrumented binaries timed only the message-passing block, including packing, projections, reductions, and updates. Phase durations are medians across six process medians.

## Results

Each cell gives the packed baseline and the batched result. Modeled chemistry, inputs, and weights are identical within each pair.

| Molecule | PaiNN, 1 thread (ms) | PaiNN, 4 threads (ms) | Predict, 1 thread (ms) | Predict, 4 threads (ms) |
|---|---:|---:|---:|---:|
| dimethyl ether | 0.281 → 0.179 | 0.283 → 0.180 | 0.551 → 0.466 | 0.505 → 0.421 |
| benzene | 0.432 → 0.283 | 0.421 → 0.268 | 1.527 → 1.390 | 1.050 → 0.942 |
| uracil | 0.411 → 0.256 | 0.395 → 0.248 | 1.442 → 1.285 | 1.005 → 0.856 |
| paracetamol | 0.752 → 0.485 | 0.733 → 0.463 | 2.064 → 1.819 | 1.484 → 1.175 |
| aspirin | 0.771 → 0.503 | 0.704 → 0.482 | 1.952 → 1.739 | 1.396 → 1.146 |
| alanine dipeptide | 0.875 → 0.572 | 0.810 → 0.535 | 2.025 → 1.685 | 1.459 → 1.198 |
| caffeine | 0.914 → 0.586 | 0.863 → 0.573 | 2.586 → 2.188 | 1.701 → 1.458 |

Full prediction latency fell by 9.0–16.8% on one thread and 10.3–20.8% on four. Maximum absolute error against PyTorch across the seven batched predictions was 1.49e-07 hartree. [Prediction samples](../../ml/results/delta_fock/message_batch_motifs_dfjxc0.json) and [phase samples](../../ml/results/delta_fock/message_phase_motifs_dfjxc0.json)

## What did not work

The earlier destination-parallel edge loop had inconsistent full-predictor gains. Batching radial filters alone also left the atom-update projections as a series of small multiplies. The final implementation batches both.

## Caveats

These timings cover warm single-molecule inference on one CPU. They exclude checkpoint loading, anchor preparation and SCF. Batched kernels change float32 rounding. Numerical parity is measured against PyTorch for each complete AO matrix.

## Reproduce

From the repository root, use a Python 3.12 environment with CPU PyTorch, NumPy, and PySCF. The measured reference used PyTorch 2.14.1+cpu. The timing script needs Rust, Python, Git, and patch. It builds isolated copies from the current packed-and-batched tree and reconstructs the preceding packed engine from the recorded patch.

```sh
asset=docs/research/assets/2026-11-30-batched-radial-message-projections
fixture=$(mktemp)
PYTHONPATH="$PWD/ml:$PWD/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --project ml --python 3.12 --with pyscf==2.11.0 python "$asset/make_fixture.py" "$fixture"
python3 "$asset/measure.py" "$fixture"
cargo build --release
cargo test --release
cargo clippy --release --all-targets -- -D warnings
cargo fmt --check
```

## Files

| Path | Contents |
|---|---|
| [Inference engine](../../src/delta_fock.rs) | PaiNN batched scalar and vector projections and bounded edge batches |
| [Integration tests](../../tests/delta_fock.rs) | PyTorch parity across a batch boundary and disconnected-atom prediction |
| [Experiment assets](assets/2026-11-30-batched-radial-message-projections/) | Fixture generator, comparison runner, and packed baseline patch |
| [Prediction latency and parity](../../ml/results/delta_fock/message_batch_motifs_dfjxc0.json) | Per-process observations for each molecule and thread setting |
| [Phase timings](../../ml/results/delta_fock/message_phase_motifs_dfjxc0.json) | Message-passing duration in nanoseconds |

## Next steps

Profile the off-site block heads on the batched engine to locate the next bottleneck.
