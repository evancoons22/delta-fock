---
title: Rust inference matrix multiplication
date: 2026-11-30
updated: 2026-11-30
status: concluded
tags: [ml, performance]
branch: inference-performance
follows: [2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md]
superseded_by:
code: [src/delta_fock.rs, examples/07_delta_fock.rs]
results: [ml/results/delta_fock/latency_dimethyl_ether_output_tiles.json]
---

# Rust inference matrix multiplication

## Summary

A warm DeltaFockNet prediction on dimethyl ether fell from 1.725 to 0.558 ms on one thread and from 1.312 to 0.507 ms on four. Packing the linear layers accounted for nearly all the improvement. The maximum difference from the PyTorch reference was 5.96 × 10⁻⁸ hartree for every variant.

## Question

Can the native inference engine reduce single-molecule latency while preserving checkpoint compatibility and output accuracy?

## Setup

The existing release example runs the committed motif-trained DF-JXC0 checkpoint on dimethyl ether. Each scalar projection processes one feature vector. For example, the checkpoint's message projections have 144 outputs and 24 or 48 inputs. The original inner loop reduces one full row of weights at a time. At load time the new layout interleaves weights for 16 outputs at each input. Multiplication can proceed across independent outputs in both scalar and three-component vector projections, with inputs accumulated in their original order. The last tile is zero-padded.

Benchmarks used rustc 1.99.1, the default release target, and an Intel Core i7-8665U. Each fresh process ran a warm-up and the example's five timed predictions per thread setting. The table gives medians across eight process medians per variant. Variant order rotated between rounds. Timing excluded the following benzene SCF demonstration.

## Results

| Variant (raw result key) | One thread (ms) | Four threads (ms) | Model load (ms) |
|---|---:|---:|---:|
| Original (`baseline`) | 1.725 | 1.312 | 1.322 |
| Packed projections only (`packed`) | 0.564 | 0.493 | 1.437 |
| Packed with cached pair features (`cache`, exploratory) | 0.535 | 0.488 | 1.439 |
| Shipped implementation (`optimized`) | 0.558 | 0.507 | 1.449 |

The shipped implementation also reuses the edge projection and atom-update buffers and selects off-site jobs from the existing directed graph. This removes per-edge and per-atom allocations and a second all-pairs distance scan. Their incremental latency effect was small and varied by thread count. The original and final RMS errors against PyTorch were both 3.66 × 10⁻⁹ hartree.

## What did not work

Caching each canonical pair's geometric radial features and physics inputs gave a small additional gain on this fixture. It also kept an extra radial vector per pair alive until block assembly. We omitted that cache given the limited evidence for the additional storage and code.

## Caveats

The fixture covers one small molecule on one CPU. The results measure prediction given existing anchor matrices. Model loading, anchor construction, and SCF are outside the timed region. Packing adds a one-time load cost and increases storage for layers with partially filled tiles.

## Reproduce

From the optimized tree, build the original example in a temporary directory and run both binaries on the same inputs. Each invocation prints and saves its warm prediction medians. The subsequent SCF demo can be interrupted once the JSON has been written.

```sh
base=$(mktemp -d)
git archive 428eabfee6ce78d04baa7712f211685afce1e270 | tar -x -C "$base"
cargo build --release --example 07_delta_fock --manifest-path "$base/Cargo.toml"
cargo build --release --example 07_delta_fock
d=ml/results/delta_fock
for binary in "$base/target/release/examples/07_delta_fock" target/release/examples/07_delta_fock
do
    RAYON_NUM_THREADS=4 "$binary" "$d/delta_fock_b3lyp_motifs_dfjxc0.dfnet" \
        "$d/parity_b3lyp_motifs_dme.json" "$(mktemp)"
done
cargo test --release
```

## Files

| Path | Contents |
|---|---|
| [Inference engine](../../src/delta_fock.rs) | Packed projection kernels, buffer reuse, pair selection, and a row-major reference test covering partial tiles |
| [Benchmark example](../../examples/07_delta_fock.rs) | Timing and PyTorch parity calculations |
| [Run measurements](../../ml/results/delta_fock/latency_dimethyl_ether_output_tiles.json) | Per-process medians, checkpoint load times, and numerical errors |

## Next steps

Measure larger molecules with the optional multi-molecule parity fixture before choosing whether to batch projections across edges or cache pair features.
