# Hartree–Fock in delta-fock: a reading guide

This guide walks through the Restricted Hartree–Fock (RHF) implementation, which covers milestones M0–M5 of [DESIGN.md](DESIGN.md): energies, then analytic gradients and geometry optimisation. Every equation below links to the code that implements it. The examples print the intermediate quantities, and the tests prove the results against PySCF.

Recommended companion text: Szabo & Ostlund, *Modern Quantum Chemistry*, ch. 3 (HF and the Roothaan equations) and appendix A (Gaussian integrals). For the McMurchie–Davidson integrals, see Helgaker, Jørgensen & Olsen, ch. 9.

---

## 0. Running things

```sh
cargo test --release                                   # all checks (~1 s once built)
cargo run --release --example 01_water_walkthrough     # step-by-step HF on water
cargo run --release --example 02_h2_dissociation       # potential energy curve + RHF failure
cargo run --release --example 03_scf_convergence       # guesses, DIIS, multiple SCF solutions
cargo run --release --example 04_basis_sets            # basis-set convergence
cargo run --release --example 05_performance           # timings and thread scaling (~1 min)
cargo run --release --example 06_gradients_and_optimization  # forces and geometry optimisation
cargo run --release --example 07_delta_fock            # pure-Rust DeltaFockModel benchmark & Harris bracket
cargo run --release -- data/molecules/h2o.xyz cc-pvdz  # CLI: any .xyz + built-in basis
cargo run --release -- data/molecules/h2o.xyz 6-31g* --cartesian
cargo run --release -- data/molecules/h2o.xyz cc-pvdz --gradient   # also print dE/dR
cargo run --release -- data/molecules/h2o.xyz cc-pvdz --optimize   # find the minimum
```

Built-in basis sets: `sto-3g`, `6-31g`, `6-31g*`, `cc-pvdz` (elements H–Ne, from basissetexchange.org, stored in `data/basis/`). Molecules are in `data/molecules/` (XYZ format in Å, with an optional `charge=` on line 2).

To regenerate the reference data you need PySCF (`pip install pyscf`). Then run `python scripts/gen_refs.py`, which rewrites `tests/reference/*.json`.

---

## 1. The problem

Under the Born–Oppenheimer approximation the nuclei are fixed, and we want the lowest energy of the electrons. Hartree–Fock approximates the many-electron wavefunction as **one Slater determinant**. RHF puts electrons in pairs: *N*/2 spatial orbitals ψᵢ, each holding one α and one β electron.

Each orbital is expanded in a fixed set of atom-centred functions: ψᵢ = Σ_μ C_μi χ_μ. The unknowns are the coefficient matrix **C**, and minimising the energy gives the Roothaan–Hall equations:

```
F(C) C = S C ε
```

The equation is nonlinear because the Fock matrix **F** depends on **C**, so it is solved by iteration.

## 2. Molecule → [src/molecule.rs](../src/molecule.rs)

All internal units are atomic: bohr and hartree. The XYZ reader converts Å → bohr using PySCF's constant (`src/units.rs`), so geometries agree with PySCF to the last bit.

E_nn = Σ_{A<B} Z_A Z_B / R_AB is [`nuclear_repulsion`](../src/molecule.rs#L116). This is a constant for a fixed geometry, but it matters for energy differences and forces.

## 3. Basis functions → [src/basis.rs](../src/basis.rs)

A *shell* is a group of contracted Gaussians sharing a centre, an angular momentum *l*, and exponents:

```
χ(r) = Σ_k c_k · x^lx y^ly z^lz · exp(−α_k r²)
```

Gaussians are used, rather than the physically better Slater functions exp(−ζr), because a product of two Gaussians is a Gaussian. That turns every integral into closed form plus one special function.

Things to look at in [`make_shell`](../src/basis.rs#L240):

- **Normalisation.** Each primitive gets N(α, l). Then the whole contraction is rescaled so ⟨χ|χ⟩ = 1 (line ~257).
- **Basis-file layouts.** "SP" shells (Pople bases) share exponents between s and p. *General contractions* (cc-pVDZ) reuse one set of exponents for several s functions.
- **Cartesian vs. spherical d.** There are 6 Cartesian d functions (xx, xy, ...), but only 5 true l = 2 functions. The 6th combination, x²+y²+z², is really s-like. [`spherical_transform`](../src/basis.rs#L302) builds the 6×5 matrix that removes it. Example 04 shows the resulting small energy difference.

## 4. Integrals → [src/integrals/](../src/integrals/)

Four kinds of integrals over basis functions are needed:

| Symbol | Meaning | Code |
|---|---|---|
| S_μν = ⟨μ\|ν⟩ | overlap (the basis is not orthogonal) | [`overlap_cartesian`](../src/integrals/one_electron.rs#L40) |
| T_μν = ⟨μ\|−½∇²\|ν⟩ | kinetic energy | [`kinetic_cartesian`](../src/integrals/one_electron.rs#L57) |
| V_μν = ⟨μ\|−Σ Z_C/r_C\|ν⟩ | attraction to nuclei | [`nuclear_cartesian`](../src/integrals/one_electron.rs#L86) |
| (μν\|λσ) | electron–electron repulsion | [`compute_eri`](../src/integrals/two_electron.rs) |

### The McMurchie–Davidson method

- **Gaussian product theorem.** exp(−a x_A²)·exp(−b x_B²) is a single Gaussian centred at P = (aA + bB)/(a + b).
- **Hermite expansion.** The polynomial prefactor x_A^i x_B^j is re-expanded around P in *Hermite Gaussians* Λ_t, with coefficients E^{ij}_t from a three-term recurrence: [`HermiteE::new`](../src/integrals/hermite.rs#L41).
- **Overlap.** Hermite Gaussians integrate to zero except for t = 0, which leaves S = E₀ᴵ·E₀ʸ·E₀ᶻ·(π/p)^{3/2}.
- **Coulomb integrals.** 1/r becomes a 1D integral (the **Boys function** F_m(T), in [src/boys.rs](../src/boys.rs)). Derivatives with respect to the centre give the Hermite Coulomb integrals R_tuv: [`HermiteR::compute`](../src/integrals/hermite.rs#L122).
- **Electron repulsion.** (ab|cd) = prefactor · Σ E^{ab}_{tuv} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ,u+ν,v+φ}.

### ERI storage

There are N⁴ ERIs, but only about N⁴/8 are unique, because (μν|λσ) = (νμ|λσ) = (λσ|μν) = …. [`EriTensor`](../src/integrals/two_electron.rs) stores only the unique ones. [`compute_eri`](../src/integrals/two_electron.rs) also skips primitive quartets whose **Schwarz bound** √(ab|ab)·√(cd|cd) is negligible.

**Memory:** 114 functions (benzene/cc-pVDZ) need 21 M doubles, about 170 MB. 300 functions would need about 8 GB, which is why big codes recompute ERIs every iteration ("direct SCF").

### How the integrals are made fast

The formula above is evaluated for millions of primitive quartets, so the order of the loops matters:

- **Shell pairs first** ([src/integrals/pairs.rs](../src/integrals/pairs.rs)). E, the contraction coefficients and the spherical transformation depend only on a pair, so they are combined once. Shells on one atom that share exponents are merged into one block, whose primitives are visited once.
- **Four quartets at a time** ([src/integrals/simd.rs](../src/integrals/simd.rs)). Pairs with equal angular momenta run through identical arithmetic, so each SIMD lane carries a different ket primitive.
- **Tabulated Boys function** (`BoysTable` in [src/boys.rs](../src/boys.rs)), and an in-place R recursion.
- **The ket's E is applied last**, once per ket primitive instead of once per primitive quartet.

Measurements are in [the research entry](research/2026-12-24-batched-simd-integral-engine.md).

## 5. The SCF loop → [src/scf.rs](../src/scf.rs)

[`Rhf::run`](../src/scf.rs#L325) performs these steps:

1. **Orthogonaliser.** [`orthogonalizer`](../src/linalg.rs#L22) builds X with XᵀSX = 1. This turns FC = SCε into an ordinary eigenproblem F′C′ = C′ε with F′ = XᵀFX, and C = XC′.
2. **Guess a density.** `CoreHamiltonian` diagonalises H = T + V and ignores electron repulsion. `Gwh` (the default, [line 338](../src/scf.rs#L338)) is a Hückel-style estimate.
3. **Build the Fock matrix:** F = H + J − ½K. [`build_jk`](../src/scf.rs#L73) contracts the ERIs with the density:
   - J (Coulomb): the classical repulsion from the average electron cloud.
   - K (exchange): a purely quantum term from antisymmetry. It lowers the energy of same-spin electrons and cancels the self-interaction that J alone would include.
4. **Energy:** E = ½ Tr[P(H + F)] + E_nn ([line 365](../src/scf.rs#L365)). Why ½(H + F) rather than F? Each Fock eigenvalue already counts the repulsion with every other electron, so summing ε would double-count it.
5. **Convergence check.** FPS − SPF = 0 exactly at self-consistency ([line 371](../src/scf.rs#L371)). This commutator is the orbital gradient: the derivative of E with respect to rotating occupied into virtual orbitals.
6. **DIIS.** [`Diis::extrapolate`](../src/scf.rs#L234) finds the combination of previous Fock matrices whose combined error is smallest.
7. **Diagonalise and rebuild.** Diagonalise F′, then rebuild P = 2 C_occ C_occᵀ ([`density`](../src/scf.rs#L314)), filling the lowest N/2 orbitals (*aufbau*).

### What the examples show

- **01:** every matrix and every iteration for water/STO-3G. Plain iteration takes 23 steps; DIIS takes 8.
- **02:** RHF gives a reasonable H₂ bond length (0.75 Å in cc-pVDZ vs. 0.741 Å experiment), but the energy goes to the wrong limit as R → ∞. At 6 Å it is about 155 kcal/mol above two H atoms. One determinant cannot describe two separated radicals. This is the motivation for UHF and correlated methods.
- **03:** N₂/STO-3G has **two** self-consistent solutions. The core guess finds one 0.73 Eₕ too high, with broken cylindrical symmetry. SCF convergence is a real research topic (see DESIGN.md §1.4).
- **04:** the variational principle in action: bigger basis → lower energy. Koopmans' theorem: −ε_HOMO ≈ ionisation energy. For water it gives 13.4 eV vs. 12.6 eV measured, because HF neglects both relaxation and correlation.
- **05:** where the time goes (next section).

## 5b. Nuclear gradients and geometry optimisation → [src/gradient.rs](../src/gradient.rs), [src/optimize.rs](../src/optimize.rs)

The force on a nucleus is −dE/dR_A. Differentiating the RHF energy gives four terms ([`rhf_gradient_terms`](../src/gradient.rs#L100)):

```
dE/dX = Σ P_μν ∂H_μν/∂X                      core Hamiltonian
      + ½ Σ Γ_μνλσ ∂(μν|λσ)/∂X                electron repulsion,  Γ = P_μν P_λσ − ¼(P_μλ P_νσ + P_μσ P_νλ)
      − Σ W_μν ∂S_μν/∂X                       overlap,             W = 2 Σ_occ ε_i C_μi C_νi
      + ∂E_nn/∂X                               nuclear repulsion
```

**Why is there no ∂C/∂X term?** The SCF energy is stationary with respect to orbital rotations, so changing C has no first-order effect. The only catch is that orbitals must stay orthonormal while S changes with the geometry. Enforcing that constraint produces the −W·∂S term. This "variational ⇒ no response needed" result is why HF and DFT gradients are cheap. Non-variational methods (MP2, CIS) need extra response equations.

**Why do the basis functions contribute at all?** They are attached to atoms and move with them. Those contributions are called *Pulay forces*. If the basis were complete, only the Hellmann–Feynman force would remain: the electrostatic pull of the electron density on the nucleus.

**Derivative integrals are almost free to code.** Differentiating a Gaussian with respect to its centre gives two Gaussians with angular momentum one higher and one lower:

```
∂/∂A_x [x_A^i e^(−a x_A²)] = 2a x_A^(i+1) e^(…) − i x_A^(i−1) e^(…)
```

So the Hermite coefficients become D^{ij}_t = 2a E^{i+1,j}_t − i E^{i−1,j}_t ([`bra_derivative`](../src/integrals/hermite.rs#L111)). Everything else is unchanged.

The code only differentiates the first function of each integral and uses symmetry for the rest:
- ⟨μ|ν⟩ and Γ are symmetric, so summing bra derivatives over all ordered shell pairs and doubling covers the ket derivatives too.
- The ERI derivative can act on any of four positions, and all four contribute equally. [`eri_gradient`](../src/integrals/two_electron.rs) differentiates the bra pair (a, b), which covers half of them. It writes the derivative as a shift of the pair's centre P plus a change of A − B, and sums the density into Hermite functions first, so no derivative integral is ever stored.
- The derivative of the nuclear attraction with respect to the nucleus itself (Hellmann–Feynman) comes from **translational invariance**: ∂/∂C = −(∂/∂A + ∂/∂B).

**Checking it.** [`numerical_gradient`](../src/gradient.rs#L172) uses central differences [E(x+h) − E(x−h)]/2h with h = 10⁻⁴ bohr. The truncation error is about h²·E‴, around 10⁻⁹. The analytic and numerical gradients agree to that level.

**Optimisation** ([`optimize_geometry`](../src/optimize.rs#L123)) uses BFGS in Cartesian coordinates. It learns an approximate inverse Hessian M from successive gradients, steps Δx = −M·g, caps any atom's displacement at 0.3 bohr, and halves a step if the energy rises. Each new geometry's SCF starts from the previous density.

Example 06 shows:
- **The four gradient terms for water.** Each is several hartree/bohr, yet they cancel to 0.01. This is why gradient code must be exactly right.
- **Optimisation from a badly distorted start.** RHF/cc-pVDZ water converges to r(OH) = 0.946 Å and 104.6°. The experimental values are 0.958 Å and 104.5°; RHF bonds are systematically short.

## 5c. Embedding, response, stability and transition states

These pieces exist for the enzyme-design experiments in [docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md](research/2026-11-27-electronic-response-and-rl-theozyme-design.md), but each is standard quantum chemistry and is tested on its own.

**Point-charge embedding** ([`Rhf::with_external_charges`](../src/scf.rs)). External charges q_k at r_k add V_ext = Σ_k q_k ⟨μ|−1/|r − r_k||ν⟩ to the core Hamiltonian and Σ_A Σ_k Z_A q_k / |R_A − r_k| to the nuclear energy. That is QM/MM electrostatic embedding. The ERIs do not change, so `set_external_charges` swaps the environment without recomputing them. The gradient gains an `embedding` term: basis functions moving through V_ext, plus the nucleus–charge repulsion. [`external_charge_gradient`](../src/gradient.rs) gives the force on the charges themselves, which is pure Hellmann–Feynman since they carry no basis functions.

**The orbital Hessian** ([src/response.rs](../src/response.rs)). This is the second derivative of the energy with respect to rotating occupied orbital i into virtual a:

```
A_ai,bj = δ (ε_a − ε_i) + 4(ai|bj) − (ab|ij) − (aj|ib)      singlet: stays RHF
T_ai,bj = δ (ε_a − ε_i)            − (ab|ij) − (aj|ib)      triplet: RHF → UHF
```

It is built from MO integrals made by four one-index transforms (`MoEri`, O(N⁵)). It has three uses:

- **Stability analysis.** A negative eigenvalue of A means SCF converged to a saddle point among determinants. This is how the N₂ core-guess state of example 03 is recognised as wrong. A negative eigenvalue of T means breaking spin symmetry lowers the energy, as in H₂ past the Coulson–Fischer point. This checks that the "electron configuration" SCF found is the right one.
- **CPHF.** A one-electron perturbation V rotates the orbitals by U = −A⁻¹v, with v_ai = (C_vᵀ V C_o)_ai. The density changes by P¹ = 2(C_v U C_oᵀ + C_o Uᵀ C_vᵀ).
- **Polarisation by point charges.** `charge_response` returns φ_k, the electrostatic potential at each point (= ∂E/∂q_k), and Π_kl = −4 v_kᵀA⁻¹v_l (= ∂²E/∂q_k∂q_l). With these the energy of *any* arrangement of charges on those points is E₀ + φᵀq + ½qᵀΠq + O(q³). That costs microseconds instead of an SCF.

**Energy functionals of a guess density & bracket-gated SCF** ([`energy_of_density`, `harris_energy`, `harris_bracket`, `run_bracket_gated`](../src/scf.rs)). E[P] is variational for idempotent P. The Harris–Foulkes energy E_H[P₀] = Tr[P₁F(P₀)] − ½Tr[P₀G(P₀)] + E_nn needs one Fock build and one diagonalisation. It is stationary at the SCF density, so its error is second order in the error of P₀. Fed the linear-response density P₀ + Σ q_k ∂P/∂q_k, whose error is itself O(q²), it is accurate to O(q⁴). [`Rhf::harris_bracket`](../src/scf.rs) evaluates a predicted Fock matrix `F_pred` in one Fock build, returning the variational/Harris bracket `(E_var, E_H, E_mid, W)`, orthonormal commutator norm, and analytic PT2 estimate; [`Rhf::run_bracket_gated`](../src/scf.rs) accepts `E_mid` immediately when `|W|` and the commutator pass tolerance or falls back to warm-started SCF from `P₁`.

**Native `DeltaFockNet` inference & PySCF Python package** ([src/delta_fock.rs](../src/delta_fock.rs), [src/python.rs](../src/python.rs), [python/delta_fock/](../python/delta_fock/)). A pure-Rust, zero-ML-runtime $O(3)$-equivariant PaiNN + shared-tensor-basis AO-block model (`DeltaFockModel::load` / `from_bytes` / `predict`) that reads compact `.dfnet` checkpoints exported by `ml/delta_fock/export_rust.py` and predicts symmetric $\Delta F$ matrices in parallel with `rayon` (example 07). The optional `python` Cargo feature exposes `DeltaFockModel` via PyO3 (`maturin`), powering the pip/uv-installable `delta-fock` drop-in PySCF accelerator (`delta_fock.accelerate`, `delta_fock.RKS`, and `delta-fock-bench`). See [docs/research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md](research/2026-11-30-conformer-accuracy-newton-fallback-and-rust-inference.md) for benchmarks and accuracy findings.

**DIIS conditioning.** Near convergence the DIIS matrix B_ij = ⟨e_i, e_j⟩ falls to ~10⁻²⁰ and was declared singular, so DIIS kept discarding its history and stalled at |FPS − SPF| ≈ 10⁻¹⁰. [`Diis::extrapolate`](../src/scf.rs) now rescales B by its largest diagonal entry first, which leaves the coefficients unchanged.

**Hessians and frequencies** ([src/hessian.rs](../src/hessian.rs)). `numerical_hessian` takes central differences of analytic gradients (6N gradients, run in parallel). `harmonic_frequencies` mass-weights the Hessian, projects out translations and rotations, and converts to cm⁻¹. Imaginary frequencies are reported as negative numbers.

**Transition states** ([src/saddle.rs](../src/saddle.rs)). Partitioned rational-function optimisation (Baker 1986) maximises along one Hessian mode and minimises along the others, with a trust radius and Bofill updates. The test finds the HCN → HNC saddle point, checks it has one imaginary frequency, and relaxes downhill both ways to HCN and HNC.

**A molecule held in a field.** A molecule surrounded by fixed charges feels a net force and torque. To mimic a substrate held by a binding pocket, rigid-body motion is frozen (`OptimizeOptions::freeze_rigid_body`) in two steps:
1. Project translations and rotations out of each gradient.
2. Re-align every trial geometry exactly onto the reference (Horn's quaternion method, [`align_to`](../src/hessian.rs)).

The projection alone is only first-order. In a strong field, the small rotation that a finite step still contains can cost more energy than the step gains, and the line search then fails. For a linear reference the alignment is degenerate (spinning about the axis changes nothing), so the optimal rotation closest to no rotation is taken. An optional harmonic restraint ½κΣ|r_i − r_i⁰|² (`restraint`) models a pocket's stiffness, and keeps very soft modes from following a strong field indefinitely.

## 6. How correctness is established → [tests/](../tests/)

| Test file | What it proves |
|---|---|
| `boys.rs` | F_m(T) matches SciPy's ₁F₁ to 10⁻¹³ relative, for m ≤ 16 and T up to 500 |
| `integrals.rs` | Every S, T, V element and sampled ERIs match PySCF/libcint to 10⁻¹⁰ (observed ~10⁻¹⁴) for STO-3G, Cartesian 6-31G\*, and spherical cc-pVDZ. The batched ERIs match a plain evaluation of the formula to 10⁻¹² for f shells and shared exponents, and `eri_gradient` matches finite differences for an arbitrary density |
| `rhf_energies.rs` | 23 molecule/basis combinations match PySCF total energies to 10⁻⁸ Eₕ (observed ≤ 10⁻¹²) and orbital energies to 10⁻⁶; Crawford's water; N₂ multiple-solution trap |
| `gradients.rs` | Analytic gradients match PySCF to 10⁻⁷ Eₕ/bohr (observed ≤ 1.4×10⁻¹⁰) for 8 molecule/basis cases, and finite differences to 10⁻⁶ (observed 2×10⁻⁹). Net force and torque vanish. Optimised geometries match tightly converged PySCF minima to 10⁻⁴ Å (observed ≤ 6×10⁻⁶ Å). The optimiser recovers from a distorted start with a monotonically falling energy. |
| `response.rs` | Embedded energies, QM gradients and gradients on the charges match PySCF's `qmmm.mm_charge` to 10⁻¹³ Eₕ and 10⁻¹⁰ Eₕ/bohr. φ = ∂E/∂q and the CPHF polarisation Π match finite fields to 10⁻⁸. The second-order model beats first order 500× on a strong 3-charge environment. Harris error is quadratic in the density error. Stability analysis flags the N₂ core-guess state and the RHF → UHF instability of stretched H₂. Hessians match PySCF's analytic ones (frequencies to 0.002 cm⁻¹). P-RFO finds the HCN → HNC saddle and its two endpoints. Relaxation in a field keeps the centroid fixed. Alignment undoes rigid motions, and does not spin a molecule aligned onto a linear reference. |
| `invariants.rs` | Energy is unchanged by rotation and translation. Tr(PS) = N. PSP = 2P. CᵀSC = 1. Mulliken charges sum to the total charge. DIIS changes speed but not the answer. A converged density is a fixed point. Szabo & Ostlund's H₂ value. `build_jk` matches explicit $O(N^4)$ contraction element-wise. |
| `delta_fock.rs` | `harris_bracket` exactness at SCF stationary points and variational/commutator bounds at GWH; `run_bracket_gated` accept and fallback paths; pure-Rust `DeltaFockModel` matches PyTorch checkpoints to `< 1e-7 E_h` across 9–24 atom molecules. |

The reference data in `tests/reference/` is generated by `scripts/gen_refs.py` from the **same** basis-set files, so both codes use identical exponents.

## 7. Performance baseline

**This is the historical baseline.** The causes listed below have since been fixed; current numbers are in [the batched-engine entry](research/2026-12-24-batched-simd-integral-engine.md). It was measured on the development machine (Linux, 8 hardware threads) before the `build_jk` refactor (see bullet 3 below). PySCF 2.14 was run on the same machine with `scripts/pyscf_timing.py`. Energies agree to 10⁻¹⁰ Eₕ.

| Benzene | N | delta-fock ERI | delta-fock SCF | delta-fock total | PySCF total |
|---|---|---|---|---|---|
| STO-3G | 36 | 0.23 s | 0.02 s | ~0.25 s | 0.32 s |
| 6-31G | 66 | 1.0 s | 0.23 s | ~1.2 s | 0.69 s |
| 6-31G\* | 96 | 2.2 s | 1.9 s | ~4.1 s | 1.5 s |
| cc-pVDZ | 114 | 13.1 s | 4.8 s | ~18 s | 2.6 s |

So delta-fock was 2.7× slower than PySCF at 6-31G\* and 7× slower at cc-pVDZ. M4's target is ≤ 3×. The causes at the time:

1. **General contractions.** cc-pVDZ's three s shells on each carbon share 9 primitives. They are treated as separate shells, so the same primitive integrals are recomputed up to 3×3×3×3 times. libcint computes all contractions at once.
2. **Boys function.** It uses a series of up to ~100 terms. Tabulated values plus a Taylor expansion would be ~10× faster.
3. **`build_jk`** now streams once over the unique packed quartets with strided thread accumulators (cutting benzene/cc-pVDZ SCF time from 7.2 s to 0.54 s and 6-31G\* single J/K from 0.132 s to 0.014 s on 8 threads), so the remaining bottleneck is ERI evaluation above.
4. **Allocations.** Each shell quartet allocates its output and transform buffers.
5. **Thread scaling.** ERI evaluation scales well to 4 threads (3.3×) but not to 8, which suggests hyper-threads or memory bandwidth. This is worth investigating on the M1, which has performance and efficiency cores.

---

## 8. Exercises (roughly easiest first)

Each exercise names its validation. PySCF can produce the reference value for all of them.

1. **Dipole moment.** Add dipole integrals ⟨μ|r_C|ν⟩. Hint: x_C = x_P + (P_x − C_x), so it's an E^{ij}_1 term. Then μ = −Tr(P·D) + Σ Z_A R_A. Check against `mf.dip_moment()`.
2. **MP2 correlation energy.** Transform ERIs to the MO basis, (ia|jb) = Σ C_μi C_νa C_λj C_σb (μν|λσ), then E_MP2 = Σ (ia|jb)[2(ia|jb) − (ib|ja)] / (ε_i + ε_j − ε_a − ε_b). Check against `pyscf.mp.MP2`. Doing the transform as four successive one-index transforms (O(N⁵)) instead of all at once (O(N⁸)) is the lesson.
3. **Faster `build_jk`** *(implemented in `src/scf.rs`)*. Loop over unique (ij|kl) only and add each value into the 2 J and 4 K entries it touches. Measure before and after with example 05.
4. **Tabulated Boys function** *(implemented as `BoysTable` in `src/boys.rs`)*. Precompute F_m on a grid in T and use a 6-term Taylor expansion. The test in `tests/boys.rs` must still pass.
5. **UHF.** Use separate α and β orbitals, with F^α = H + J[P^α + P^β] − K[P^α]. Re-run example 02 and watch H₂ dissociate correctly beyond the Coulson–Fischer point (~1.2 Å).
6. **SCF stability analysis** *(implemented in `src/response.rs`)*. Build the orbital Hessian, find its lowest eigenvalue, and detect that the N₂ core-guess solution is unstable (example 03).
7. **SAD guess.** Superpose spherically averaged atomic densities. Compare iteration counts with GWH in example 03.
8. **Faster gradients** *(implemented in `eri_gradient`)*. Density-weighted screening and summing the density before the integrals. Still open: use ∂/∂Q = −∂/∂P to visit each unordered pair of pairs once. `tests/gradients.rs` guards correctness.
9. **Vibrational frequencies** *(implemented in `src/hessian.rs`)*. Build the Hessian by finite differences of the analytic gradient, mass-weight it, and diagonalise. For water at the optimised geometry you should find 3 vibrations (plus 6 near-zero translations and rotations). Compare with PySCF's `hessian` module. RHF frequencies are ~10% too high.
10. **Born–Oppenheimer MD.** Combine `rhf_gradient` with velocity Verlet (DESIGN.md §1.7) and watch the total energy drift as you loosen the SCF tolerance. This is the starting point for the research question in DESIGN.md §8.

After these, the next phase in DESIGN.md is Kohn–Sham DFT (M6–M7). It reuses everything above except that K is replaced by a numerically integrated exchange–correlation potential.
