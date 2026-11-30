---
title: DeltaFock inference phase profile
date: 2026-11-30
updated: 2026-11-30
status: concluded
tags: [ml, performance]
branch: inference-performance
follows: [2026-11-30-rust-inference-matrix-multiplication.md]
superseded_by:
code: [src/delta_fock.rs, examples/07_delta_fock.rs]
results: [ml/results/delta_fock/profile_rings_dfjxc0.json, ml/results/delta_fock/incoming_edges_rings_dfjxc0.json, ml/results/delta_fock/atom_projections_rings_dfjxc0.json]
---

# DeltaFock inference phase profile

## Summary

- Across seven real molecules, the off-site prediction stage used 33–48% of single-thread inference time. Caching the two atoms' linear contributions to each pair reduced single-thread latency by 0.9–8.4% in a prototype.
- On four threads, PaiNN message passing used 34–58% of inference time. Grouping messages by receiving atom and parallelizing that loop alone gave mixed results.
- On caffeine, graph and edge feature construction accounted for 14% on four threads. Final AO matrix assembly took 4%.

## Question

Where does warm prediction spend time after packing the linear layers, and which changes merit implementation?

## Setup

The optional rings DF-JXC0 checkpoint and its seven PyTorch parity cases cover 9–24 atoms and 72–246 atomic orbitals. The prior small-fixture measurements used the motif-trained checkpoint. We used the packed engine in the preceding entry, default release settings, rustc 1.99.1, and the same i7-8665U. The production inference path has no timing probes.

One instrumented run recorded elapsed nanoseconds at phase boundaries for each prediction. After excluding warm-up and dropping the first two timed predictions in each group, each phase had 30 samples. Percentages are relative to the sum of per-phase medians. Message passing includes node projections, directed-edge projection and accumulation, and atom updates. The graph phase includes cutoff testing, radial features, and directed physics features. Assembly ends before intermediate buffers are dropped.

Each prototype was compared with its own uninstrumented packed baseline in six alternating-order pairs of processes. Each process reported the upper median of 32 calls per molecule and thread setting. Prototype results below compare the medians of those six values.

## Results

**Warm phase shares.** The table gives single-thread / four-thread percentages, rounded independently.

| Molecule | Off-site blocks | PaiNN messages and updates | Graph and edge features | AO assembly |
|---|---:|---:|---:|---:|
| Dimethyl ether | 33 / 16 | 48 / 54 | 8 / 9 | 1 / 2 |
| Benzene | 48 / 30 | 27 / 34 | 15 / 19 | 1 / 2 |
| Uracil | 42 / 27 | 29 / 34 | 18 / 20 | 1 / 2 |
| Paracetamol | 41 / 27 | 37 / 43 | 11 / 13 | 2 / 3 |
| Aspirin | 42 / 23 | 39 / 48 | 8 / 10 | 3 / 4 |
| Alanine dipeptide | 38 / 15 | 44 / 58 | 8 / 11 | 2 / 4 |
| Caffeine | 42 / 17 | 37 / 51 | 10 / 14 | 2 / 4 |

Other phases include on-site blocks, quadrupoles, initial state, and vector projections. [Raw phase samples](../../ml/results/delta_fock/profile_rings_dfjxc0.json)

**Reuse atom projections.** The first pair layer reads 148 features, including 48 from each atom. Its first 96 inputs repeat across all neighbors of that atom in the same role. The prototype computes the left and right projections per atom and adds the pair-dependent terms before applying SiLU. Single-thread latency on paracetamol fell from 1.808 to 1.657 ms and on aspirin from 1.723 to 1.603 ms. The four-thread implementation serializes the new per-atom work and increased latency on all cases (0.9–9.7%). The maximum PyTorch error across cases was 8.95 × 10⁻⁸ hartree or less. Reordering sums can change individual float32 results. [Raw projection comparisons](../../ml/results/delta_fock/atom_projections_rings_dfjxc0.json)

**Parallel incoming messages.** Each destination atom accumulated its incoming edges in the original order with independent scratch space. On four threads, this cut dimethyl ether latency from 0.498 to 0.405 ms. Caffeine moved from 1.511 to 1.500 ms, and benzene rose from 0.992 to 1.069 ms. The maximum and RMS errors against PyTorch matched the baseline on each case. [Raw parallel-loop comparisons](../../ml/results/delta_fock/incoming_edges_rings_dfjxc0.json)

## What did not work

Neither prototype improved both thread counts consistently. The destination-parallel implementation builds adjacency lists and schedules fresh parallel work at each layer. The timings include those costs. The experiment did not isolate them.

## Caveats

These are warm CPU predictions given prepared anchor matrices. The sample covers one CPU, one checkpoint, and one geometry per molecule. Small differences can reflect host variability. Coarse timings cannot distinguish allocation, activation, and contraction costs inside a phase.

## Reproduce

Run from the packed engine worktree. Set `runs` to the folder containing the exported rings checkpoint and parity JSON from the earlier [export procedure](2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md). The benchmark uses temporary source copies. A clean Rust build can take a few minutes.

```sh
runs="${RUNS_DIR:-$PWD/ml/runs}"
asset="$PWD/docs/research/assets/2026-11-30-delta-fock-inference-phase-profile"
work=$(mktemp -d)
cp -r Cargo.toml Cargo.lock src examples "$work/"
ln -s "$PWD/data" "$work/data"
export RAYON_NUM_THREADS=4
model="$runs/delta_fock_b3lyp_rings_dfjxc0.dfnet"
fixture="$runs/parity_b3lyp_dfjxc0.json"
test -s "$model" && test -s "$fixture" || exit 1
patch -d "$work" -p1 < "$asset/profile.patch"
build_example() { cargo build --release --manifest-path "$work/Cargo.toml" --example 07_delta_fock; }
exe="$work/target/release/examples/07_delta_fock"
build_example && "$exe" "$model" "$fixture" "$work/profile.json" 2>"$work/phases.jsonl"
for variant in before parallel-edges atom-projections
do
    cp src/delta_fock.rs "$work/src/delta_fock.rs"
    if [ "$variant" != before ]; then patch -d "$work" -p1 < "$asset/$variant.patch"; fi
    build_example && cp "$exe" "$work/$variant"
done
for variant in parallel-edges atom-projections
do
    for i in 1 2 3 4 5 6
    do
        order="before $variant"
        if [ $((i % 2)) -eq 0 ]; then order="$variant before"; fi
        for version in $order
        do
            "$work/$version" "$model" "$fixture" "$work/$variant-$version-$i.json"
        done
    done
done
```

The recorded A/B runs ended each process after it wrote the timing JSON and before the unrelated SCF demo. The phase JSONL contains a warm-up followed by one-thread and four-thread measurements for each case in fixture order.

## Files

| Path | Contents |
|---|---|
| [Experiment patches](assets/2026-11-30-delta-fock-inference-phase-profile/) | Stage probes and the two independently tested prototypes |
| [Inference source](../../src/delta_fock.rs) | Packed baseline, directed physics extraction, PaiNN layers, and block heads |

## Next steps

1. **Batch PaiNN work across edges and atoms.** Start by applying each layer's shared radial projection to a contiguous batch of edge features, then accumulate in the original order. Compare full prediction latency including packing the batch. This targets the largest measured four-thread phase without creating a parallel task for each receiving atom.
2. For single-thread callers, evaluate per-atom pair projections on additional geometries. A multi-thread version could calculate the per-atom terms alongside the existing atom projections before launching pair jobs.
3. Within graph construction, measure extracting total and angular-sector statistics in one traversal of each AO block. The current implementation reads Fock values once for full-block statistics and again for sector norms. Preserve direction-dependent inputs and verify float32 parity. The table gives the time for the entire graph stage, so its share is an upper bound for this change.
