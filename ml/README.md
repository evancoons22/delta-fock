# Learned potentials and RL geometry optimisation

> Follow-up: [the response-theory and theozyme write-up](../docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md)
> covers the electronic side, where response theory replaces the SCF for environment changes,
> and an RL designer of electrostatic active sites that transfers across reactions. New write-ups go in [docs/research/](../docs/research/README.md).

Can machine learning cut the number of Hartree–Fock evaluations needed to optimise a
geometry? This directory holds three experiments on water / 6-31G that answer it, and
the training setup for the approach that came out ahead.

Everything is in atomic units (bohr, hartree, hartree/bohr).

## Pieces

| Where | What |
|---|---|
| `src/sample.rs`, `src/bin/gen_dataset.rs` | Distorted geometries labelled with RHF energies and analytic gradients |
| `src/bin/oracle_server.rs` | Hartree–Fock over a pipe: batched energy+gradient, and the Rust BFGS (optionally seeded with an inverse Hessian) |
| `chemrl/schnet.py` | SchNet-style potential; forces by autograd |
| `chemrl/oracle.py` | `HFOracle` (Rust) and `SurrogateOracle` (network) behind one interface, both counting evaluations |
| `chemrl/env.py` | The RL environment. Runs on either oracle |
| `chemrl/policy.py` | Equivariant learned-optimiser policy and PPO |
| `chemrl/optim.py` | Surrogate relaxation and Hessian seeding for BFGS |
| `train_surrogate.py`, `train_policy.py`, `evaluate.py` | The three single-molecule experiments |
| `evaluate_transfer.py`, `scripts/gen_ml_datasets.sh` | The held-out-molecule experiments |
| `relabel.py`, `run_round2.sh` | Cheap-basis labels for delta learning; the round-2 pipeline |

## Reproduce

```sh
cargo build --release
cargo run --release --bin gen_dataset -- data/molecules/h2o.xyz 6-31g --out data/ml/h2o_6-31g   # ~2 min
cd ml
uv run train_surrogate.py     # ~6 min on a laptop CPU
uv run train_policy.py --lr 1e-3   # ~17 min; trains on the surrogate, checks on HF every 25 iterations
uv run evaluate.py            # ~10 min; the benchmark table below
```

`gen_dataset` takes any molecule and basis (`--help` for the sampling options); the
scripts take `--data`. cc-pVDZ water costs ~10× more per evaluation.

## The environment

* **State**: atomic numbers, positions, and the energy and forces there.
* **Action**: a displacement for every atom, capped at 0.3 bohr per atom (the same
  trust radius as the BFGS optimiser).
* **Transition**: one oracle evaluation at the new geometry. An episode therefore
  costs `1 + steps` evaluations, directly comparable with BFGS.
* **Ends** when max |dE/dR| < 1e-5 (converged), after 15 steps, or when a geometry is
  unphysical: an interatomic distance outside 0.6–1.7× its equilibrium value, or an
  SCF failure. That costs a penalty. On the surrogate the same rule keeps the policy
  inside the region the surrogate was trained on, so it cannot exploit model errors.
* **Reward**, two variants:
  * `energy`: energy lowered this step (÷ 0.01 Eh) minus 0.2 per step.
  * `log_grad` (default): orders of magnitude of max-gradient removed this step, minus
    0.2 per step.

The policy is not a generic network emitting coordinates. It outputs rotation-invariant
coefficients for vectors that rotate with the molecule (bond directions and forces),
with the overall force magnitude factored out:

```
step_i = (rms|F| / k0) · [ c_i F̂_i + Σ_j ( w_ij r̂_ij + v_ij F̂_j ) ]
```

So it is equivariant by construction, its steps shrink as the forces do (the true
stationary point is a fixed point however imperfect the network), and it starts out as
steepest descent. What PPO learns is a geometry-dependent preconditioner.

## Single-molecule results (water, RHF/6-31G, 3585 training geometries)

**Surrogate.** 62k parameters, 400 epochs.

| Split | Energy MAE | Force MAE |
|---|---|---|
| test (σ ≤ 0.30 bohr, as in training) | 3.0e-5 Eh (0.02 kcal/mol) | 9.3e-5 Eh/bohr |
| ood (σ 0.30–0.45 bohr, never seen) | 6.4e-4 Eh (0.40 kcal/mol) | 1.8e-3 Eh/bohr |

Energy+forces take 1.7 ms against 29.5 ms for Hartree–Fock. The surrogate's own
minimum has a Hartree–Fock gradient of 4.1e-5 Eh/bohr: inside the usual 1e-4
convergence threshold, just outside 1e-5.

**Benchmark.** Mean Hartree–Fock evaluations to converge from 100 held-out starts per
split. Every method converged on every start.

| Method | test 1e-4 | test 1e-5 | ood 1e-4 | ood 1e-5 |
|---|---|---|---|---|
| BFGS (baseline) | 7.69 | 8.69 | 8.78 | 9.65 |
| BFGS, surrogate Hessian seed | 4.81 | 5.63 | 8.55 | 9.39 |
| RL policy | 3.91 | 4.44 | 5.25 | 5.74 |
| surrogate pre-opt → RL policy | 1.00 | 6.00 | 1.00 | 5.96 |
| surrogate pre-opt → BFGS | 1.00 | 4.00 | 1.00 | 4.00 |
| **surrogate pre-opt → BFGS + Hessian seed** | **1.00** | **2.00** | **1.00** | **2.00** |

"1.00" means the single evaluation that confirms the surrogate minimum already
satisfies the threshold.

**Reward comparison.** Same PPO settings, 300 iterations (2.5M surrogate steps), one
seed each.

| Reward | Training episodes converged | Steps per episode | On Hartree–Fock (24 starts) |
|---|---|---|---|
| `log_grad` | 100% | 3.9 | 100% converged, 4.33 evaluations |
| `energy` | 8% | 14.7 (limit 15) | 4% converged |

With `log_grad` the converged fraction goes from 37% at iteration 100 to 100% at 150.
With `energy` it never leaves the level of the untrained policy. Near the minimum the
energy is quadratic in the remaining error, so tightening the gradient from 1e-3 to
1e-5 is worth ~1e-6 Eh of reward: no signal. (One seed and one `energy_scale`; a
differently scaled energy reward was not tried.)

## Reading the results

1. **The surrogate is the lever, RL is not.** Minimising on the surrogate and then
   letting BFGS finish with the surrogate's Hessian needs 2 evaluations where BFGS
   needs 9–10. It is also the simplest method here.
2. **RL works, and transfers.** A policy that never saw a Hartree–Fock calculation
   during training halves the evaluation count on real Hartree–Fock (the forces it is
   fed at test time are exact, so surrogate error does not accumulate). It also
   degrades more gracefully out of distribution than the Hessian seed, which stops
   helping when taken far from the minimum.
3. **The policy is weakest where it matters least to train**: started at the surrogate
   minimum (gradient 4e-5) it needs 5 more steps to reach 1e-5, because training
   episodes end at 1e-5 and it has almost no experience below 1e-4.
4. **This benchmark is amortised, and single-molecule.** The dataset cost 4457
   evaluations; at ~7 saved per optimisation, that pays for itself after ~670 water
   optimisations, which nobody needs. Both models have effectively memorised one
   surface. The numbers show the machinery works; whether it is *useful* depends on
   transfer to molecules that were not in the training set.

## Transfer: one surrogate, unseen and larger molecules

Does a surrogate trained on small molecules give a useful *first pass* at a favourable
geometry for a molecule it has never seen, including bigger ones? This is where a
learned potential could matter most: its cost grows roughly linearly with size, while
Hartree–Fock grows as the fourth power of the basis size.

Round 1. (The commands below reproduce it with today's scripts, which generate 400
geometries for the held-out molecules; the numbers here used the first 40.)

```sh
./scripts/gen_ml_datasets.sh
cd ml
uv run train_surrogate.py --data ../data/ml/{h2,hf,n2,co,nh3,ch4,h2o,hcn,c2h2,co2,h2o2,formaldehyde,ch2nh,ch3f,ethylene,ch3oh,n2h4,c2h6}_6-31g \
    --cutoff 7 --max-train 800 --hidden 96 --layers 4 --epochs 250 --out runs/transfer/surrogate.pt
```

The table below came from the first version of `evaluate_transfer.py` (surrogate
relaxation by Newton steps); the current script is the round-2 one.

**Split.** Train on 18 molecules with at most two heavy atoms (CO₂ excepted), 9039
geometries. Hold out methylamine (same size as training molecules) and six larger
molecules. The model has a 7 bohr cutoff so that atomic energies are local.

**On the training molecules** (held-out geometries): energy MAE 0.01–1.5 kcal/mol,
force MAE 6e-5–3.5e-3 Eh/bohr. Good, though 3–10× worse than the single-molecule model.

**On the held-out molecules.** "First pass" is the geometry obtained by relaxing on the
surrogate alone, with no Hartree–Fock. Medians over 4 distorted starts per molecule;
energies are Hartree–Fock energies above the true minimum; the last three columns are
Hartree–Fock evaluations to converge to 1e-4.

| Molecule | Atoms | Force MAE (Eh/bohr) | Start → first pass (kcal/mol) | BFGS | First pass → BFGS | First pass → BFGS + Hessian seed |
|---|---|---|---|---|---|---|
| methylamine | 7 | 4.3e-3 | 11.1 → 0.32 | 21 | 14 | 5 |
| propane | 11 | 8.1e-3 | 32.2 → 0.62 | 31.5 | 30 | 12.5 |
| ethanol | 9 | 8.3e-3 | 41.5 → 4.3 | 25 | 24.5 | 17 |
| acetaldehyde | 7 | 1.1e-2 | 35.1 → 5.2 | 17.5 | 15 | 7 |
| formamide | 6 | 1.3e-2 | 8.0 → 6.2 | 18 | 19.5 | 13 |
| acetonitrile | 6 | 1.7e-2 | 12.4 → 14.1 | 16 | 11 | 7 |
| formic acid | 5 | 2.0e-2 | 8.3 → 13.1 | 16 | 20 | 15 |

Every optimisation, with or without the first pass, ended at the same Hartree–Fock
minimum.

What this shows:

1. **Size is not the obstacle; chemistry is.** Propane is the largest molecule and
   one of the two best: its first-pass geometry is 0.6 kcal/mol above the true minimum
   and 0.02 Å from it, from starts 6–250 kcal/mol up. It is built from environments the
   model has seen (ethane, methane). The failures are the molecules with functional
   groups absent from training: carboxylic acid, amide, a nitrile next to a methyl.
   There the first pass lands 6–14 kcal/mol up, worse than a mildly distorted start.
2. **A first pass rescues bad starts, and can spoil good ones.** From starts more than
   ~15 kcal/mol above the minimum the surrogate improved the energy in 11 of 12 cases.
   It always goes to *its own* minimum, so a start that is already better than that
   gets worse.
3. **Curvature transfers better than position.** Starting BFGS from the first-pass
   geometry alone barely helps. Adding the surrogate's Hessian cuts evaluations by
   2–4× on four of the seven molecules, even where the geometry itself was mediocre
   (acetaldehyde 17.5 → 7, acetonitrile 16 → 7).
4. **It fails silently.** One ethanol relaxation (largest distortion) wandered to a
   structure 134 kcal/mol above the minimum. Nothing in the surrogate flagged it; only
   the Hartree–Fock check did.
5. **The relaxation is not yet cheap.** It took 10–25 s per molecule here, the price of
   5–10 Hartree–Fock evaluations at this size, because `surrogate_minimum` builds a
   full autograd Hessian every iteration. A gradient-only optimiser would be far
   faster; the model itself evaluates in milliseconds.

Four starts per molecule and one training seed: these are indications, not statistics.

## Round 2: wider coverage, an error bar, and delta learning

Three follow-ups to the transfer experiment, tested together.

```sh
./scripts/gen_ml_datasets.sh    # adds the round-2 data, ~75 min more
cd ml && ./run_round2.sh        # STO-3G relabel, 4 trainings, evaluation: ~3 h
```

**Split.** The seven round-1 held-out molecules move into training (25 molecules,
11,377 geometries), so every functional group below has a small example in training.
Held out: dimethyl ether, acetic acid, acetamide, acetone (8–10 atoms, 2.3–5.3 s per
6-31G evaluation). Three starts each. (Round 1 above used the first 40 geometries of
the datasets that are now 400 strong.)

**Methods.** Each produces a first-pass geometry without any 6-31G calculation, then
hands it and an inverse-Hessian guess to BFGS at 6-31G.

* `ml`: relax on the direct surrogate (mean of a 3-seed ensemble).
* `low`: relax with Hartree–Fock in STO-3G. No learning; the classic multi-level trick.
* `delta`: relax on STO-3G Hartree–Fock plus a network trained on the 6-31G − STO-3G
  difference (same architecture and data as the direct surrogate).

Medians over starts. "First pass" is kcal/mol above the true 6-31G minimum; "evals"
are 6-31G evaluations to converge to 1e-4; "time" is total wall seconds including the
first pass.

| Molecule | BFGS evals / time | `ml` first pass / evals / time | `low` first pass / evals / time | `delta` first pass / evals / time |
|---|---|---|---|---|
| dimethyl ether | 28 / 65 | 8.1 / 6 / 15 | 1.6 / 8 / 35 | 1.0 / 9 / 38 |
| acetic acid | 20 / 77 | 15.3 / 25 / 97 | 3.5 / 12 / 64 | 0.5 / 13 / 65 |
| acetamide | 25 / 113 | 21.8 / 23 / 105 | 10.0 / 33 / 226 | 0.5 / 13 / 85 |
| acetone | 28 / 150 | 4.7 / 19 / 102 | 1.1 / 10 / 89 | 0.1 / 7 / 86 |

What this shows:

1. **Delta learning is the method that transfers.** Its first pass landed within
   1.4 kcal/mol of the true minimum on all 12 runs (0.1–1.0 median), and every run
   then converged to the right minimum in 6–14 expensive evaluations instead of 16–34.
   On the training molecules the delta model's force error is 2.6× lower than the
   direct surrogate's (5.5e-4 against 1.5e-3 Eh/bohr, mean over molecules), from
   identical data: the cheap calculation already carries the chemistry, and the
   network only has to learn a smooth correction.
2. **It also beats the no-learning baseline on geometry**, by 2–20× in first-pass
   energy. Acetamide is the clearest case: STO-3G alone lands 10 kcal/mol up and its
   Hessian guess makes BFGS *slower* than starting cold (33 evaluations against 25).
3. **Covering the chemistry did not fix the direct surrogate.** I expected errors on
   larger molecules to fall to the round-1 propane level once their groups were in
   training. They did not: held-out force MAE is 6e-3–1.2e-2 Eh/bohr (round 1:
   4e-3–2e-2) and first passes land 5–22 kcal/mol up. Composing known groups into a
   new molecule is itself something this model does poorly. (These models trained for
   150 epochs against 250 in round 1, which may account for part of it.)
4. **The direct surrogate can change the molecule.** In 3 of 12 runs BFGS from the
   `ml` first pass converged to a different stationary point: a conformer of acetic
   acid 8.4 kcal/mol up (twice), and a structure of acetamide 59.9 kcal/mol up. As a
   first pass for a large molecule that is the failure that matters, and neither
   `low` nor `delta` ever did it.
5. **The ensemble error bar ranks well but did not catch that failure.** Across 29
   molecules (25 training, 4 held out) the spread between the three models predicts
   the actual force error with rank correlation 0.94, and 0.92 geometry by geometry;
   the error is typically 1–3× the spread. So it reliably says "this molecule is
   outside what I know". But at the endpoint of the acetamide run that went wrong the
   spread was *lower* (5.1e-3) than at the endpoints that went right (8.4e-3). It is a
   useful screen, not a safety net.
6. **Wall time is a modest win here, for a specific reason.** `delta` is 1.2–1.7×
   faster than plain BFGS end to end. STO-3G is only ~4× cheaper than 6-31G in
   delta-fock, and the first pass takes 15–40 cheap evaluations, so it eats much of the
   saving. `ml` is the fastest when it works (15 s against 65 s on dimethyl ether)
   because its first pass costs under a second.

Three starts per molecule and a single delta model: indications, not statistics.

## Status and handoff

State of the work as of 2026-11-19, for picking it up on another machine.

**Findings so far**

1. *Single molecule (water).* A surrogate trained on ~3600 geometries is accurate
   enough that pre-optimising on it and seeding BFGS with its Hessian converges in 2
   Hartree–Fock evaluations instead of ~9. The RL policy learns (4.4 evaluations) but
   only with the `log_grad` reward; the `energy` reward does not train.
2. *Direct surrogate across molecules.* It does not transfer reliably to larger unseen
   molecules, even with every functional group covered in training. First passes land
   5–22 kcal/mol up, and 3 of 12 runs ended at a different structure.
3. *Delta learning (network learns 6-31G − STO-3G).* The only method that was both
   accurate and safe on unseen molecules: first pass within 1.4 kcal/mol on all 12
   runs, 6–14 expensive evaluations against 16–34 for BFGS. Wall-time gain is only
   1.2–1.7× because STO-3G is just ~4× cheaper than 6-31G in delta-fock.
4. *Ensemble spread* ranks force error well (Spearman 0.94 over 29 molecules) but did
   not flag the worst failure. Use it as a screen, not a guarantee.

**Not done:** RL policy across molecules; an ensemble of delta models (one seed only);
benzene; any target basis above 6-31G. Round 2 used 3 starts per molecule and 150
epochs (round 1 used 250), so its numbers are indicative.

**What is in git and what is not**

- Code, molecules, scripts and this write-up are tracked.
- `ml/results/` holds the result JSON files and training logs behind every number
  above (copied from `ml/runs/`).
- Datasets (`data/ml/`, 16 MB) and checkpoints (`ml/runs/*.pt`, 8 MB) are *not*
  tracked. Regenerate them: `./scripts/gen_ml_datasets.sh` (seeded, skips files that
  exist), then the commands under Reproduce, then `cd ml && ./run_round2.sh`
  (~3 hours on a 4-core laptop; it skips checkpoints that exist).

**Setup on a new machine:** Rust toolchain, `uv`, then `cargo build --release` and
`cd ml && uv sync`. Python must be below 3.14; torch is the CPU build. No GPU needed.

**Things that cost time the first time**

- The policy step scale `K0` in `chemrl/policy.py` must stay at 1.0. At 0.5 the
  steepest-descent initialisation is unstable on water and PPO learns nothing.
- PPO needs `--lr 1e-3`.
- Checkpoints saved before per-element reference energies were added do not load;
  retrain rather than convert.
- `evaluate_transfer.py` on the four round-2 molecules takes over an hour; run it on
  its own if a job time limit applies.

**Start here next:** item 1 below (cc-pVDZ target), then item 3.

## Where to take it

Delta learning is now the most promising avenue: it is the only method here that was
both accurate and safe on unseen, larger molecules.

1. **Widen the gap between the two levels.** The saving scales with how much cheaper
   the low level is. Target cc-pVDZ (≈10× the cost of 6-31G here) with STO-3G or
   6-31G as the base, or use a semi-empirical / tight-binding base once one exists in
   delta-fock. The expensive side is then where almost all the time goes.
2. **Larger molecules.** Benzene is in `data/molecules/` and contains chemistry
   (aromaticity) absent from training: a hard test for the delta model and a natural
   place to see whether the ensemble screen fires.
3. **Make the first pass cheaper.** It currently restarts BFGS from an identity
   Hessian; seeding it with the direct surrogate's Hessian (which costs nothing)
   should cut its 15–40 cheap evaluations substantially. That combines both models:
   the direct surrogate for curvature, the delta model for position.
4. **Ensemble the delta model** and test whether its spread flags failures better
   than the direct ensemble's did.
5. **RL on top of the delta surface.** Still untested across molecules. The policy is
   per-atom and per-pair, so the same weights apply to any molecule; the delta model
   gives it a far more trustworthy training environment than the direct surrogate.
6. **A stronger architecture** (equivariant, e.g. PaiNN) for the direct surrogate, if
   a Hartree–Fock-free first pass is still wanted. Result 3 suggests the limit is the
   model, not the data.

## M1 Pro pilot — ammonia inversion with a tight-binding first pass

Can a cheap method search more configurations while preserving an inversion profile?
We scanned neutral singlet ammonia on 21 signed N heights above the H plane
(−0.50 to +0.50 Å) and nine in-plane H radii (0.88 to 1.04 Å). The three H atoms
form an equilateral triangle. At each height the reference takes the lowest of
nine RHF/cc-pVDZ energies. The grid barrier is the difference between the planar
profile energy and the lowest pyramidal grid energy. This is a symmetry-constrained
electronic energy difference. Continuous relaxation, zero-point energy and tunnelling
are outside this experiment.

| Search | cc-pVDZ calls | Error at selected minimum (kcal/mol) | Grid barrier (kcal/mol) |
|---|---:|---:|---:|
| Full cc-pVDZ grid | 189 | 0 | 7.25 |
| Fixed radius 0.94 Å, cc-pVDZ at each height | 21 | 0.19 | 12.56 |
| GFN2-xTB alone | 0 | 0.19¹ | 6.06 |
| Best STO-3G radius per height, rescore | 21 | 0.23 | 7.02 |
| Best xTB radius per height, rescore | 21 | 0.19 | 7.07 |
| Best two xTB radii per height, rescore | 42 | 0.00 | 7.25 |

¹ Post-hoc cc-pVDZ energy of the xTB-selected geometry relative to the cc-pVDZ
grid minimum. Energies from different Hamiltonians are never subtracted.

On the M1 Pro the 189 energy-plus-gradient calls totaled 0.036 s with xTB,
5.53 s with PySCF/STO-3G and 16.47 s with PySCF/cc-pVDZ. Summing the measured
calls used by each shortlist gives 1.86 s for one xTB candidate per height and
3.69 s for two. These are replay estimates from one timed sweep.

The cc-pVDZ wells lie at signed heights ±0.40 Å and radius 0.92 Å. xTB alone
places them at ±0.35 Å and 0.94 Å. Sampling both signs was built into the search.
The experiment tests candidate ranking given an inversion coordinate. Finding
that coordinate or discovering a pathway autonomously remains an open experiment.
A native arm64 release build of the Rust oracle agreed with PySCF within
3e-13 hartree at the two reference minima and the planar geometry of radius 1.00 Å.

Reproduce from the repo root (isolated Python environment, one untimed warm-up
per method, fresh electronic guess for each timed energy and gradient):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0 \
  python scripts/inversion_scan.py > scan.csv
```

[Raw energies, nitrogen axial gradients and timings](results/inversion/scan.csv).
The tight-binding backend is [tblite](https://tblite.readthedocs.io/en/latest/api/python.html).

**Next experiment.** Try held-out neutral closed-shell torsions such as ethanol.
Give xTB screening, a uniform scan and randomized multistart the same wall time.
Refine each shortlist with the Rust optimiser and count distinct reference minima
recovered. Keep a separate score for missed low-energy minima. This tests whether
xTB buys structural diversity as the dimension grows. Train an xTB→cc-pVDZ delta
model only if ranking errors repeatedly consume the refinement budget.

For reaction-specific RL, start with inversion as a controlled benchmark. Supply
a start and target basin, let the policy propose intermediate path images, and
score endpoint connectivity and the maximum energy along the path. Interpolate
and rescore between images to detect jumps. Compare with interpolated paths
relaxed by a nudged elastic band under the same force-call budget. Verify candidate
saddles by a single imaginary vibrational mode and downhill paths to both endpoints.
The existing force-scaled PPO action vanishes at a stationary point, so starting
in a relaxed basin requires an explicit displacement proposal. Reuse the policy
as a local relaxer first. Train a proposal policy only after the classical baseline
establishes how much search effort is available to save.

### Cross-molecule sampling tests

Run `uv run --with numpy python scripts/sampling_holdouts.py stretch` and repeat
with `bend` from the repository root. Both commands replay saved surfaces and
write one force MAE per training set, test molecule, sampling rule, budget and
evaluation seed. Each policy trains for 1,500 episodes at 16 calls; evaluation
uses 100 matched seeds and includes the three random starting labels in the budget.
The spaced baseline greedily maximizes distance from existing points in normalized
coordinates. Uncertainty maximizes linear-model leverage.

On four diatomic leave-one-molecule-out folds, RL beat uniform random sampling
at 8, 12 and 16 calls. At 8 calls uncertainty sampling beat RL on every fold.
For coupled motion, 49 geometries per molecule vary one hydrogen's bond length
(±15%) and direction (±15°) while the remaining atoms stay fixed. On each grid,
25 checkerboard points are available for acquisition and 24 for force scoring.
The metric averages radial and in-plane tangential absolute force errors for the
moving hydrogen. The model fits a cubic correction to xTB with ten coefficients;
at eight labels the regularizer determines some coefficients. Increasing the
training set from water to water + methane + ammonia had little effect at 16
calls on formaldehyde or methanol. Uncertainty achieved the lowest error on both.

The two-dimensional reference data can be regenerated with
`OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --isolated --python 3.12 --with pyscf==2.11.0 --with tblite==0.8.0 python scripts/stretch_bend.py`.
