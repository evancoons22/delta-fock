# Research log

This folder holds one write-up per investigation: what was asked, what was tried, what
the numbers were, and what to do next. Negative and inconclusive results belong here too.
A finding recorded nowhere gets rediscovered later at full cost.

Reference docs that describe the code (how it works, how to use it) live one level up in
`docs/` ([GUIDE.md](../GUIDE.md), [DESIGN.md](../DESIGN.md)). Findings go here, and the
reference docs link to them.

## Naming convention

```
docs/research/YYYY-MM-DD-<slug>.md
```

- **`YYYY-MM-DD`** is the day the investigation started. Do not change it later, so
  links stay valid. Entries then sort by date in any file listing.
- **`<slug>`** is 3–7 lowercase words joined by hyphens. It names the subject or the
  question, not the result, because results change as the work goes on.
  Good: `electronic-response-and-rl-theozyme-design`, `delta-learning-cc-pvdz-target`.
  Bad: `results`, `new-experiments`, `response-theory-wins`.
- Only files that match this pattern are entries. Upper-case files (`README.md`,
  `TEMPLATE.md`) are not.
- **Figures and other files** used by one entry go in `docs/research/assets/<same
  basename>/`. Raw results go next to the code that produces them, in
  `ml/results/<topic>/` (see below).
- **Never rename an entry.** A follow-up is a new entry. It names the earlier one in
  `follows:`. If it replaces the earlier one's conclusions, set the earlier entry's
  `status: superseded` and add `superseded_by:`.

### Raw result files

Name raw result files so that the name says how they were made:

```
ml/results/<topic>/<experiment>_<subject>[_<setting>…]_s<seed>.<ext>
```

`<topic>` is a short directory name for the line of work, such as `theozyme`. Settings
are compact `key value` pairs with no separator: `eps4`, `fold2`. Example:
`ml/results/theozyme/meta_fold2_physics_eps4_s0.json` (meta-RL, fold 2, physics
features, ε = 4, seed 0). Leave out the seed for deterministic runs.

## Front matter

Every entry starts with this YAML block:

```yaml
---
title: Electronic response and an RL designer for electrostatic active sites
date: 2026-11-27            # same as the filename; the day the work started
updated: 2026-11-28         # last substantive edit
status: concluded           # in-progress | concluded | superseded | abandoned
tags: [response, scf, rl, design]
branch: rl-enzyme-chemistry # or pr: 3 once merged
follows: []                 # earlier entries this builds on (filenames)
superseded_by:              # set only when status is superseded
code: [src/response.rs, ml/theozyme/]
results: [ml/results/theozyme/]
---
```

Use tags from this list, and extend it here if a new area starts: `scf`, `response`,
`geometry`, `transition-states`, `frequencies`, `ml`, `rl`, `delta-learning`, `design`,
`sampling`, `semi-empirical`, `performance`, `validation`, `tooling`.

## Sections

Copy [TEMPLATE.md](TEMPLATE.md). Every entry has these sections, in this order:

1. **Summary**: 3–6 bullets with the main findings and their numbers. A reader who stops
   here should know the answer.
2. **Question**: what was asked and why it matters.
3. **Setup**: systems, methods, settings, and what counts as success.
4. **Results**: tables with units. Each one names the command or file that produced it.
5. **What did not work**: dead ends, bugs that cost time, and settings that failed.
6. **Caveats**: seeds, sample sizes, and anything that limits the conclusions.
7. **Reproduce**: exact commands, run times, and the environment.
8. **Files**: code, data and results, as repo-relative links.
9. **Next steps**: ranked, with the first one to try marked.

## Rules for agents and contributors

- **Start the entry when the investigation starts**, with `status: in-progress`. Update
  it as results arrive, so that a context reset or handoff loses nothing. Finish it when
  the work ends.
- **Add a row to the index below** (newest first) when you create an entry, and update
  its status there when it changes.
- **Every number must come from a file in the repo or a command under Reproduce.**
  Do not quote numbers that exist only in a chat or a terminal.
- **Record failures.** A method that did not work, and why, is a result.
- **Small corrections** are made in place, with a dated line under an `## Updates`
  heading at the end. Anything that changes a conclusion is a new entry.
- Code-facing docs (`docs/GUIDE.md`, `ml/README.md`) explain how to use the code. They
  link to entries here for findings and do not repeat them.

## Index

| Date | Entry | Status | Finding in one line |
|---|---|---|---|
| 2026-12-24 | [Batched SIMD integral engine](2026-12-24-batched-simd-integral-engine.md) | concluded | Exact RHF energy + gradient is 15–77× faster (benzene/6-31G\*: 36.3 → 1.15 s) with ERIs unchanged to 4×10⁻¹⁴; relaxations and saddle searches gain 17×. |
| 2026-12-05 | [Apple Silicon PySCF benchmark](2026-12-05-apple-silicon-pyscf-benchmark.md) | concluded | The native PySCF wheel restores the caffeine benchmark, and the delta-fock wheel installs and runs without Rust on `PATH`. |
| 2026-12-01 | [Cross-stack performance audit and Tier 1 optimizations](2026-12-01-cross-stack-performance-audit-and-optimizations.md) | concluded | Tier 1 fixes gave 1091× faster `Rhf::clone` (`Arc<EriTensor>`), 2.3× faster `stability()`, 52–650× faster theozyme search, 11.7× faster `predict.py` inference, and 1.27× interleaved `x86-64-v3` `DeltaFockModel` speedup, with all 44 tests passing. |
| 2026-11-30 | [Batched radial message projections](2026-11-30-batched-radial-message-projections.md) | concluded | Batched edge and atom projections reduced four-thread PaiNN time by 31.5–37.2% and full latency by 10.3–20.8% on seven molecules. |
| 2026-11-30 | [DeltaFock inference phase profile](2026-11-30-delta-fock-inference-phase-profile.md) | concluded | Across seven molecules, PaiNN took 34–58% at four threads. Per-atom projection reuse cut single-thread latency by up to 8.4%. |
| 2026-11-30 | [Rust inference matrix multiplication](2026-11-30-rust-inference-matrix-multiplication.md) | concluded | Packed projections cut dimethyl ether prediction from 1.725 to 0.558 ms on one thread and from 1.312 to 0.507 ms on four. |
| 2026-11-30 | [Conformational accuracy with motif coverage, second-order fallback, and native Rust DeltaFockNet inference](2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md) | concluded | 8 conjugated motifs cut `W(caffeine)` 40% (`113→68`) and hit **0.34 kcal/mol** relative conformer MAE ($\rho=0.976$) on `alanine_dipeptide` at 1 B3LYP Fock build (`aspirin` ortho H-bond flagged by $W=64\text{–}75$); exact `mf.newton()` is **1.47× slower** than warm DIIS due to inner `vind` calls; pure-Rust `DeltaFockModel` (`src/delta_fock.rs`) matches PyTorch to **$8.9\times 10^{-8}$ Eh** at **47.5×–85.4×** faster inference (`caffeine`: `694→9.7 ms`) |
| 2026-11-29 | [Physics-informed delta-Hamiltonian features, 1-Fock-build screened anchors, and hybrid-DFT scaling](2026-11-29-physics-informed-delta-fock-scaling-and-hybrid-dft.md) | concluded | Exact $O(3)$ $(F_{\text{base}}, S)$ features + 3 small training rings cut aromatic V1 >4×; pure `DF-J0` fails (missing $V_{\text{xc}}$), but `DF-JXC0` (`DF-J + level-0 PBE XC`, 0 exact $K$) cuts `B3LYP/def2-SVP` to 1 exact Fock build with **10.9×** total cold-start wall-clock speedup (up to **13.5× on 24-atom caffeine**, 2.99 kcal/mol Mid error) and 2.24 kcal/mol bracket-gated MAE at 3.91× fewer builds |
| 2026-11-29 | [Delta-Hamiltonian learning and commutator-gated Harris–Foulkes SCF acceleration](2026-11-29-delta-hamiltonian-and-harris-scf-acceleration.md) | concluded | `build_jk` 13.1× faster; DFT Harris+variational brackets $E_{\text{SCF}}$ in 100% of cases ($\rho=0.992$); $O(3)$-equivariant `DeltaFockNet` with `full_mo` loss hits 1.13 kcal/mol on 7 unseen molecules at 2 Fock builds (9× fewer), and bracket gating catches OOD uracil cleanly (0.95 kcal/mol at 2.2× fewer builds) |
| 2026-11-27 | [Electronic response and an RL designer for electrostatic active sites](2026-11-27-electronic-response-and-rl-theozyme-design.md) | concluded | CPHF response replaces the embedded SCF to 0.003–0.08 kcal/mol in µs; meta-RL with physics features reaches 97% of the optimal design zero-shot, 57% without them |

### Earlier write-ups (before this convention)

These predate the folder and stay where they are, so existing links keep working. Put
new work on these topics in a new entry here, with the old section in `follows:`.

| Date | Write-up | Finding in one line |
|---|---|---|
| 2026-11-27 | [Ammonia inversion with a tight-binding first pass](../../ml/README.md#m1-pro-pilot--ammonia-inversion-with-a-tight-binding-first-pass), [cross-molecule sampling tests](../../ml/README.md#cross-molecule-sampling-tests) | Rescoring the best two xTB radii per height recovers the cc-pVDZ grid barrier exactly with 42 of 189 calls; uncertainty sampling beats RL at 8 labels |
| 2026-11-19 | [Learned potentials, RL and delta learning for geometry optimisation](../../ml/README.md) | Delta learning (6-31G − STO-3G) was the only approach that was both accurate and safe on unseen molecules; the direct surrogate does not transfer |
| 2026-10-27 | [Technical design document](../DESIGN.md) | Roadmap, and the proposed error-budgeted SCF research question (§8) |
