# delta-fock: Technical Design Document

**Status:** Draft v0.1 (2026-10-27)
**Scope:** Phase 0 deliverable. This covers foundations, prior art, bottlenecks, MVP comparison, architecture, validation, benchmarks, and one research question. No simulator code yet.

---

## 0. Summary of recommendations

| Decision | Recommendation |
|---|---|
| First MVP | **Restricted Hartree–Fock (RHF)** with hand-written Gaussian integrals. Classical MD is an optional side track for quick performance work. |
| Second MVP | **Restricted Kohn–Sham (RKS) DFT** with LDA, then PBE. Reuses about 80% of the RHF code. |
| Third | **CIS / TDA-TDDFT** with a Davidson solver. |
| Linear algebra | [`faer`](https://docs.rs/faer) (pure Rust, no system BLAS to set up on macOS). Hide it behind a thin trait so Apple Accelerate/OpenBLAS can be benchmarked against it. |
| Integrals | Native McMurchie–Davidson first, for learning and correctness. Add an optional `libcint` backend behind a cargo feature for cross-checks and speed. |
| Reference data | PySCF (pinned version) generates JSON reference values that are checked into `tests/reference/`. |
| Units | Atomic units (Bohr, Hartree, electron mass, ħ = 1) everywhere internally. Convert only at I/O boundaries. |
| ERI notation | Chemists' notation $(\mu\nu\|\lambda\sigma)$, real spherical or Cartesian Gaussians, row-major dense matrices. |
| Research question | **Error-budgeted SCF for Born–Oppenheimer MD.** Choose SCF tolerance, integral screening threshold, and arithmetic precision per MD step from an explicit force-error budget, and measure the trade-off between cost per simulated picosecond and energy drift (§8). |

---

## 1. Mathematical foundations

### 1.1 The electronic problem

Within the Born–Oppenheimer approximation, nuclei at positions $\{\mathbf{R}_A\}$ are fixed and we solve for $N$ electrons:

$$
\hat H_{el} = -\sum_i \tfrac12 \nabla_i^2 \;-\; \sum_{i,A} \frac{Z_A}{|\mathbf r_i - \mathbf R_A|} \;+\; \sum_{i<j} \frac{1}{|\mathbf r_i - \mathbf r_j|},
\qquad E_{tot}(\mathbf R) = E_{el}(\mathbf R) + \sum_{A<B}\frac{Z_A Z_B}{R_{AB}}.
$$

$E_{tot}(\mathbf R)$ is the **potential energy surface (PES)**. Every direction in this project (HF, DFT, CIS, AIMD, surface hopping) is a way to approximate the PES, its gradient, or the coupling between several PESs.

### 1.2 Gaussian basis sets

Molecular orbitals are expanded in atom-centred contracted Gaussians:

$$
\psi_i(\mathbf r) = \sum_\mu C_{\mu i}\,\chi_\mu(\mathbf r), \qquad
\chi_\mu(\mathbf r) = \sum_k d_{k\mu}\, N_k\, x_A^{l}y_A^{m}z_A^{n}\, e^{-\alpha_k |\mathbf r-\mathbf A|^2}.
$$

Gaussians are used because of the **Gaussian product theorem**: the product of two Gaussians on centres A and B is a Gaussian on a point P between them. This turns every integral into a closed form or a 1D special function, the **Boys function**:

$$
F_m(T) = \int_0^1 t^{2m} e^{-T t^2}\, dt .
$$

A good Boys-function implementation (Taylor or Chebyshev tables plus downward recursion) is a correctness and performance bottleneck in its own right.

### 1.3 Integrals

| Integral | Definition | Formal cost |
|---|---|---|
| Overlap | $S_{\mu\nu} = \langle\mu\|\nu\rangle$ | $O(N^2)$ |
| Kinetic | $T_{\mu\nu} = \langle\mu\|-\tfrac12\nabla^2\|\nu\rangle$ | $O(N^2)$ |
| Nuclear attraction | $V_{\mu\nu} = \sum_A \langle\mu\|{-Z_A}/{r_A}\|\nu\rangle$ | $O(N^2 N_{atoms})$ |
| Electron repulsion (ERI) | $(\mu\nu\|\lambda\sigma) = \iint \frac{\chi_\mu(1)\chi_\nu(1)\chi_\lambda(2)\chi_\sigma(2)}{r_{12}}$ | $O(N^4)$, with 8-fold permutational symmetry |

Core Hamiltonian: $H^{core} = T + V$.

ERI algorithms, from easiest to fastest:
1. **McMurchie–Davidson (MD)** [MD78]: expand products in Hermite Gaussians, then use Hermite Coulomb integrals $R_{tuv}$. Simplest to derive and debug. Recommended first.
2. **Obara–Saika (OS)** [OS86]: vertical recurrence relations. Faster for higher angular momentum.
3. **Head-Gordon–Pople (HGP)** [HGP88]: OS plus horizontal recurrence to move angular momentum between centres. This is what Libint-style generated code uses.
4. **Rys quadrature**: good at high $l$, and the approach libcint uses for many integral classes.

### 1.4 Hartree–Fock (Roothaan–Hall, closed shell)

Minimising the energy of one Slater determinant gives the generalized eigenproblem

$$
\mathbf F \mathbf C = \mathbf S \mathbf C \boldsymbol\varepsilon,
$$

$$
P_{\mu\nu} = 2\sum_{i\in occ} C_{\mu i}C_{\nu i},\qquad
F_{\mu\nu} = H^{core}_{\mu\nu} + \underbrace{\sum_{\lambda\sigma} P_{\lambda\sigma}(\mu\nu|\lambda\sigma)}_{J_{\mu\nu}} - \tfrac12\underbrace{\sum_{\lambda\sigma} P_{\lambda\sigma}(\mu\lambda|\nu\sigma)}_{K_{\mu\nu}},
$$

$$
E_{el} = \tfrac12 \sum_{\mu\nu} P_{\mu\nu}\,(H^{core}_{\mu\nu} + F_{\mu\nu}).
$$

**SCF loop:**
1. Build $S, T, V$. Form an orthogonalizer $X = S^{-1/2}$ (symmetric) or a canonical one with near-linear-dependence removal.
2. Initial guess: core Hamiltonian at first. Later SAD (superposition of atomic densities) or Hückel.
3. Repeat: build $F(P)$, form $F' = X^\top F X$, diagonalize, $C = X C'$, rebuild $P$.
4. Converge on $\Delta E$, $\|\Delta P\|$, and the commutator error $e = FPS - SPF$, which is zero exactly at convergence.

**Convergence acceleration.** Most of the "research" in SCF lives here:
- **DIIS** [Pulay80, Pulay82]: extrapolate $F = \sum c_i F_i$ by minimising $\|\sum c_i e_i\|$ subject to $\sum c_i = 1$.
- **EDIIS / ADIIS** [KSC02, HY10]: energy-based. More robust far from convergence.
- Damping, level shifting, and second-order methods (Newton–Raphson / orbital rotation with $\kappa$ parameters, trust region).

**Nuclear gradients** (needed for geometry optimization and AIMD):

$$
\frac{\partial E}{\partial X_A} = \sum_{\mu\nu}P_{\mu\nu}\frac{\partial H^{core}_{\mu\nu}}{\partial X_A}
+ \tfrac12\sum_{\mu\nu\lambda\sigma}\Big(P_{\mu\nu}P_{\lambda\sigma}-\tfrac12 P_{\mu\lambda}P_{\nu\sigma}\Big)\frac{\partial(\mu\nu|\lambda\sigma)}{\partial X_A}
- \sum_{\mu\nu}W_{\mu\nu}\frac{\partial S_{\mu\nu}}{\partial X_A} + \frac{\partial E_{nn}}{\partial X_A},
$$

with the energy-weighted density $W_{\mu\nu} = 2\sum_{i\in occ}\varepsilon_i C_{\mu i}C_{\nu i}$. Because HF is variational, no orbital response (CPHF) is needed. Integral derivatives come from the same recurrences with raised angular momentum.

### 1.5 Kohn–Sham DFT

Replace exchange with an exchange–correlation functional of the density $\rho(\mathbf r) = \sum_{\mu\nu}P_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)$ [HK64, KS65]:

$$
E_{KS}[P] = \mathrm{Tr}(P H^{core}) + \tfrac12 \mathrm{Tr}(P J) - \tfrac{c_x}{4}\mathrm{Tr}(PK) + E_{xc}[\rho] + E_{nn},
$$

$$
F^{KS}_{\mu\nu} = H^{core}_{\mu\nu} + J_{\mu\nu} - \tfrac{c_x}{2}K_{\mu\nu} + V^{xc}_{\mu\nu}, \qquad c_x = 0 \text{ (pure)},\; 0.2 \text{ (B3LYP)},\;0.25\text{ (PBE0)}.
$$

For a GGA, $E_{xc} = \int f(\rho, \sigma)\,d\mathbf r$ with $\sigma = |\nabla\rho|^2$, and

$$
V^{xc}_{\mu\nu} = \int \Big[\frac{\partial f}{\partial\rho}\chi_\mu\chi_\nu + 2\frac{\partial f}{\partial\sigma}\nabla\rho\cdot\nabla(\chi_\mu\chi_\nu)\Big] d\mathbf r .
$$

These integrals have no closed form, so they are evaluated on a **molecular grid**:
- **Becke partitioning** [Becke88] splits space into fuzzy atomic cells: $\int f = \sum_A\sum_g w_A(\mathbf r_g)\, w_g\, f(\mathbf r_g)$.
- **Radial grids**: Treutler–Ahlrichs M4 [TA95], Mura–Knowles, or Becke's Chebyshev mapping.
- **Angular grids**: Lebedev–Laikov [LL99], for example 302 or 590 points.
- **Pruning**: fewer angular points near the nucleus and far away.

Functionals in order: Slater exchange plus VWN5 correlation (LDA) [VWN80], then PBE (GGA) [PBE96]. Implement these natively for learning, and validate against **Libxc** [Libxc18], optionally linked as a backend.

**Grid work per SCF iteration:** evaluate basis functions (and gradients) on the grid, form $\rho$ and $\nabla\rho$, evaluate the functional, and assemble $V^{xc}$. With a $(N_g \times N)$ basis-value matrix $\Phi$, this is mostly GEMM-shaped: $\rho_g = \sum_{\mu\nu}\Phi_{g\mu}P_{\mu\nu}\Phi_{g\nu}$ and $V^{xc} = \Phi^\top \mathrm{diag}(w v)\Phi$. That shape matters a lot for performance.

### 1.6 Excited states: CIS, TDA, TDDFT

Linear response of the SCF solution gives the **Casida equations** [Casida95]:

$$
\begin{pmatrix} \mathbf A & \mathbf B \\ \mathbf B & \mathbf A\end{pmatrix}\begin{pmatrix}\mathbf X\\\mathbf Y\end{pmatrix} = \omega\begin{pmatrix}\mathbf 1 & 0\\ 0 & -\mathbf 1\end{pmatrix}\begin{pmatrix}\mathbf X\\\mathbf Y\end{pmatrix}.
$$

For closed-shell **singlets** ($i,j$ occupied; $a,b$ virtual, MO basis):

| Method | $A_{ia,jb}$ | $B_{ia,jb}$ |
|---|---|---|
| CIS (= TDA on HF) [FHPF92] | $\delta_{ij}\delta_{ab}(\varepsilon_a-\varepsilon_i) + 2(ia\|jb) - (ij\|ab)$ | n/a ($B=0$) |
| TD-HF (RPA) | same as CIS | $2(ia\|jb) - (ib\|ja)$ |
| TDDFT, pure functional | $\delta\delta(\varepsilon_a-\varepsilon_i) + 2(ia\|jb) + 2(ia\|f_{xc}\|jb)$ | $2(ia\|jb) + 2(ia\|f_{xc}\|jb)$ |
| TDA-TDDFT [HHG99] | as above | n/a ($B=0$) |

Triplets drop the $2(ia|jb)$ Coulomb term. **Oscillator strength:** $f = \tfrac23\,\omega\,|\langle 0|\hat{\boldsymbol\mu}|n\rangle|^2$, where the transition dipole is $\sqrt2\sum_{ia}X_{ia}\langle i|\mathbf r|a\rangle$.

**Algorithm.** $A$ has dimension $n_{occ}n_{vir}$ and is never built explicitly. A **Davidson** solver [Dav75] only needs products $\sigma = A\,x$. Each product is a Fock-like build with a *non-symmetric transition density* $D = C_{occ}\,x\,C_{vir}^\top$: $\sigma \leftarrow C_{occ}^\top[\,2J(D) - K(D^\top)\,]C_{vir} + \Delta\varepsilon \circ x$. This means **the J/K engine from SCF gets reused**, which is a strong architectural argument for building it well once.

**Analysis tools** for active sites and charge transfer:
- Natural transition orbitals (SVD of $X$).
- Attachment and detachment densities.
- Hole–electron centroid distance.
- Fragment-based CT numbers (Plasser's $\Omega$ matrix).

**Known caveat:** TDDFT with local or semilocal functionals badly underestimates charge-transfer excitation energies [DWHG03, DHG05]. CIS overestimates excitation energies by roughly 1 eV but gets the CT distance dependence qualitatively right. Comparing the two is a good *study*, not a bug.

### 1.7 Dynamics

**Classical MD:** $m_A\ddot{\mathbf R}_A = -\nabla_A U(\mathbf R)$, integrated with **velocity Verlet** [Verlet67, Swope82], which is symplectic and time-reversible, with global error $O(\Delta t^2)$:

$$
\mathbf v(t+\tfrac{\Delta t}{2}) = \mathbf v(t) + \tfrac{\Delta t}{2m}\mathbf f(t),\quad
\mathbf r(t+\Delta t) = \mathbf r(t) + \Delta t\,\mathbf v(t+\tfrac{\Delta t}{2}),\quad
\mathbf v(t+\Delta t) = \mathbf v(t+\tfrac{\Delta t}{2}) + \tfrac{\Delta t}{2m}\mathbf f(t+\Delta t).
$$

Lennard-Jones potential: $U = 4\epsilon[(\sigma/r)^{12} - (\sigma/r)^6]$, truncated and shifted at $r_c$. Use periodic boundaries with minimum image, and **cell lists or Verlet neighbor lists** for $O(N)$ cost. Thermostats: Langevin, Nosé–Hoover chains, or Bussi–Donadio–Parrinello (CSVR).

**BOMD (AIMD):** the same integrator with $\mathbf f = -\nabla E_{SCF}(\mathbf R)$. Energy conservation only holds if the SCF is converged *tightly enough*, or the scheme is made time-reversible. Options: **ASPC** [Kolafa04], **XL-BOMD** [Niklasson08], second-generation Car–Parrinello [KKMP07], and **Grassmann extrapolation** of density matrices [PDSL21]. §8 builds on these.

**Nonadiabatic MD (FSSH)** [Tully90]: nuclei move on one adiabatic surface $k$. Electronic amplitudes evolve as $i\dot c_j = \sum_l c_l(E_l\delta_{jl} - i\,\mathbf d_{jl}\cdot\dot{\mathbf R})$, and stochastic hops follow the fewest-switches probability. This needs excited-state gradients and nonadiabatic couplings $\mathbf d_{jl}$ (or time-derivative couplings from wavefunction overlaps between steps). Start with Tully's 1D model Hamiltonians, which need no electronic structure at all.

---

## 2. Survey of existing implementations

| Package | Language | Basis / approach | What to learn from it |
|---|---|---|---|
| **PySCF** [PySCF18, PySCF20] | Python + C (libcint, libxc) | Gaussian, all-electron | The cleanest reference for *algorithms*. Readable SCF, DIIS, grids, and TDDFT in Python. **Primary validation source.** |
| **libcint** [Sun15] | C | Gaussian integrals | Integral engine design: Rys and OS recurrences, shell-pair data, code generation for derivatives. |
| **Psi4** [Psi4-20] | C++ / Python | Gaussian, Libint2 | Density fitting (DF-JK), modular JK builders, and Psi4Numpy tutorials (excellent reference implementations). |
| **Libint2** (Valeev) | C++ | Integrals | Code-generated OS/HGP. Its SIMD vectorization across primitives is an example of a CPU-optimized integral kernel. |
| **CP2K** [CP2K20, Quickstep05] | Fortran | Gaussian + plane waves (GPW) | Mixed basis for condensed phase, linear-scaling DFT, AIMD workflows, ASPC extrapolation in production. |
| **NWChem, ORCA, Q-Chem** | Fortran/C++ (ORCA and Q-Chem closed) | Gaussian | RIJCOSX (ORCA) [Neese09]. Seminumerical exchange is a CPU-friendly K build. |
| **LAMMPS** [LAMMPS22] | C++ | Classical MD | Neighbor lists, domain decomposition, the standard LJ benchmark. |
| **REST** ([RESTGroup](https://github.com/RESTGroup), [docs](https://rest-doc.readthedocs.io/en/about.html)) | **Rust** | Gaussian, libcint FFI | Existing Rust quantum chemistry: HF, DFT, MP2, RPA, double hybrids. Shows what's already done in Rust. |
| **`libcint` crate** ([docs.rs](https://docs.rs/crate/libcint/latest)) | Rust FFI | Integrals | Unofficial libcint bindings with an RHF/def2-TZVP water example using the RSTSR tensor library. A ready-made backend option. |
| **`bse` crate** ([docs.rs](https://docs.rs/crate/bse/latest)) | Rust | Basis sets | Basis Set Exchange data in Rust. Possibly avoids writing a parser. |
| **`faer`** ([docs.rs](https://docs.rs/faer/latest/faer/)) | Rust | Dense linear algebra | Pure-Rust GEMM, Cholesky, and `self_adjoint_eigen`. Avoids BLAS linking pain. |
| **Crawford Programming Projects** (GitHub `CrawfordGroup/ProgrammingProjects`) | — | Tutorials | Step-by-step HF/MP2/CCSD exercises with reference outputs (H₂O/STO-3G). The best *learning* scaffold. |

**Takeaway:** Rust already has a serious package (REST) and libcint bindings. So "an HF/DFT code in Rust" is **not** novel. The value of this project is (a) learning, (b) a clean, benchmarked, CPU-focused codebase, and (c) a specific research question (§8).

---

## 3. Computational bottlenecks and CPU opportunities

Let $N$ be the number of basis functions, $o$ the number of occupied orbitals, $v$ the number of virtual orbitals, and $N_g$ the number of grid points (typically about $10^4$ per atom).

| Stage | Formal scaling | Practical scaling | Shape of the work | CPU opportunity |
|---|---|---|---|---|
| ERI evaluation | $N^4$ | ~$N^2$–$N^3$ with Schwarz screening $\|(\mu\nu\|\lambda\sigma)\| \le \sqrt{(\mu\nu\|\mu\nu)(\lambda\sigma\|\lambda\sigma)}$ | Irregular, recursion-heavy, branchy by angular momentum | Shell-pair precomputation, SIMD over primitives or shell quartets, work-stealing over quartets (Rayon), specializing kernels per $(l_a,l_b,l_c,l_d)$ with const generics or macros |
| J/K build (direct SCF) | $N^4$ | $N^2$–$N^3$; density-weighted screening [HA89] | Scatter of quartets into $J$, $K$ (write conflicts) | Thread-local Fock accumulators then reduce. Incremental Fock build ($\Delta P$ screening). |
| J/K via density fitting (RI) [VAF93, Weigend02] | $N^2 N_{aux}$ (J), $o N^2 N_{aux}$ (K) | Same | **GEMM-dominated** | Turns irregular work into BLAS3. Strongest single CPU win for medium molecules. |
| Diagonalization | $N^3$ | $N^3$ | LAPACK `syevd` | Small for $N<1000$. Benchmark faer vs Accelerate (which uses Apple's AMX units). |
| DFT grid ($V^{xc}$) | $N_g N^2$ | $N_g N$ with basis-function screening per grid block | GEMM on grid blocks, plus elementwise functional | Blocked grids (~128 points), cache-sized tiles, sparsity per block |
| Becke weights | $N_g N_{at}^2$ | Same unless pruned | Elementwise | Avoidable with cutoffs or Stratmann weights |
| CIS/TDA Davidson | $N_{roots}\times$ (J/K cost) | Same | Reuses J/K | Batch several trial vectors per integral pass (amortizes ERI evaluation) |
| Classical MD (LJ) | $N^2$ | $N$ with cell lists | Gather/scatter over neighbor pairs | SoA layout, SIMD (NEON: 2×f64 or 4×f32), Newton's third law vs. half lists, spatial sorting (Morton/Hilbert) for cache locality, Rayon over cells |

**Memory limit on a 16 GB M1:** unique ERIs take about $N^4/8 \times 8$ bytes. That is ~0.1 GB at $N=100$ (benzene/6-31G\*), ~1.6 GB at $N=200$, and ~8 GB at $N=300$. **Above about 250 basis functions, switch to direct SCF or RI.** This sets a natural milestone boundary.

**Apple Silicon notes:**
- The M1 has heterogeneous performance and efficiency cores. Rayon's default pool includes efficiency cores, so parallel scaling curves will bend. Measuring this is an interesting result in itself.
- NEON is 128-bit: f32 doubles the lane count over f64. This is relevant to §8's mixed-precision question.
- Apple Accelerate routes BLAS3 through the AMX coprocessor and can outrun NEON GEMM by a large factor, so the linear algebra backend is a measured choice, not an assumption.

---

## 4. MVP comparison

| Criterion | **A. Minimal RHF** | **B. Basic RKS-DFT** | **C. Classical MD (LJ)** |
|---|---|---|---|
| Prerequisite code | None | Everything in A, plus grids and functionals | None |
| Time to first verified result | Medium (integrals are the hard part) | Long | **Short** |
| Verifiability | **Excellent**: deterministic, matches PySCF to $10^{-10}$ Eh | Good: grid-dependent, ~$10^{-6}$ Eh agreement needs matched grids | Good for invariants (energy drift, momentum). Statistical for observables (RDF, EOS). |
| Learning value (QM) | **Highest**: integrals, SCF, linear algebra | High: numerical integration, functionals | Low QM, high statistical mechanics |
| Performance headroom | High (ERIs, J/K) | High (grid GEMMs) | **Very high and easy to measure** (SIMD, cache, threading) |
| Unlocks later phases | DFT, CIS, AIMD, FSSH | TDDFT, AIMD | Integrators and thermostats for AIMD |
| Risk | Integral bugs (mitigated by per-integral tests against PySCF) | Grid and functional bugs (validate against Libxc) | Low |

**Recommendation.** Build **A first** as the backbone; B, the excited-state phase, D, and E all depend on it. Run **C as an independent side track** whenever you want a fast performance-engineering loop. It shares only the `core` crate (geometry, units, I/O) and later supplies the integrators for AIMD. Do not start with B: DFT bugs are much harder to localize without a validated HF underneath.

---

## 5. Architecture

### 5.1 Workspace layout

Start with one library crate whose modules map to the future crates below. Split into a Cargo workspace once compile times or boundaries make it worthwhile, probably around milestone M3.

```
delta-fock/
├── crates/
│   ├── chem-core/      # Molecule, Atom, elements, units/constants, XYZ I/O, geometry
│   ├── chem-basis/     # Shell/BasisSet, BSE JSON/NWChem parsing, normalization, cart↔sph
│   ├── chem-linalg/    # thin trait over faer (+ optional accelerate/openblas)
│   ├── chem-ints/      # Boys fn; S,T,V; ERIs; derivatives; `IntegralEngine` trait
│   │                   #   backends: `native` (MD → OS/HGP), `libcint` (feature)
│   ├── chem-scf/       # JK builders, RHF/RKS drivers, guesses, DIIS/EDIIS/ADIIS, gradients
│   ├── chem-dft/       # radial/angular grids, Becke weights, functionals, Vxc assembly
│   ├── chem-excited/   # Davidson, CIS/TDA/RPA, NTOs, transition analysis
│   ├── chem-md/        # classical MD: potentials, cell lists, integrators, thermostats
│   ├── chem-dyn/       # BOMD driver, SCF extrapolation (ASPC/XL-BOMD/Grassmann), FSSH
│   ├── chem-cli/       # `chem run input.toml`
│   └── chem-py/        # optional pyo3 bindings (comparison + plotting)
├── tests/reference/    # JSON reference data (generated by scripts/, committed)
├── scripts/            # gen_refs.py (PySCF), plotting, LAMMPS comparison
├── benches/            # Criterion benches
└── docs/
```

### 5.2 Key abstractions

```rust
/// Anything that can contract ERIs with densities. SCF, CIS, and TDDFT depend only on this.
pub trait JkBuilder {
    /// For each density D_k, return (J[D_k], K[D_k]). Densities may be non-symmetric (CIS).
    fn jk(&self, densities: &[MatRef<f64>], want_j: bool, want_k: bool) -> Vec<(Mat<f64>, Mat<f64>)>;
}
// impls: InCoreJk (stored ERIs), DirectJk (screened, on the fly), DfJk (RI), later SemiNumericK

pub trait IntegralEngine {
    fn overlap(&self, basis: &BasisSet) -> Mat<f64>;
    fn kinetic(&self, basis: &BasisSet) -> Mat<f64>;
    fn nuclear(&self, basis: &BasisSet, charges: &[(f64, [f64; 3])]) -> Mat<f64>;
    fn eri_shell_quartet(&self, sh: [&Shell; 4], out: &mut [f64]);
    // + derivative variants
}

pub trait ScfAccelerator { fn next_fock(&mut self, f: &Mat<f64>, err: &Mat<f64>) -> Mat<f64>; }

pub trait XcFunctional {
    fn kind(&self) -> XcKind; // Lda | Gga
    fn eval(&self, rho: &[f64], sigma: Option<&[f64]>, out: &mut XcOutput); // e, vrho, vsigma (+ fxc)
}

/// Shared by classical MD and BOMD.
pub trait ForceProvider { fn energy_forces(&mut self, pos: &[[f64; 3]], forces: &mut [[f64; 3]]) -> f64; }
```

**Design rules:**
- Shell-level loops, not basis-function-level loops. Precompute shell pairs with their screening bounds.
- SCF state is an explicit struct passed through iterations. This makes the extrapolation and warm-starting in §8 straightforward.
- Every numeric threshold (screening, convergence, grid level) is a field in a `Tolerances` struct, never a literal in code. §8 depends on this.
- All parallelism goes through Rayon with an injectable thread pool, so scaling benchmarks can pin thread counts.
- Use `f64` everywhere at first. Make kernels generic over `T: Float` only where §8 needs it.

### 5.3 Dependencies (initial)

| Crate | Purpose |
|---|---|
| `faer` | Dense matrices, GEMM, symmetric eigen, Cholesky |
| `rayon` | Data parallelism |
| `serde`, `serde_json`, `toml` | Basis sets, reference data, input files |
| `criterion` (dev) | Benchmarks |
| `approx` (dev) | Float assertions |
| `proptest` (dev, optional) | Invariance tests (rotation/translation) |
| `libcint` (optional feature) | Reference and fast integral backend |
| `pyo3` (optional) | Python bindings |

---

## 6. Implementation milestones

Each milestone has a **binary acceptance criterion**. Effort estimates assume part-time learning pace and are rough.

**Status (2026-10-28):** M0–M3 and M5 are complete and meet their acceptance criteria; [GUIDE.md](GUIDE.md) has the measured results. M4 (performance) was skipped ahead of M5 and is still open. Benzene/6-31G\* is currently 2.7× PySCF wall time, just inside the M4 target, but cc-pVDZ is 7× slower. *Update 2026-12-24: the [batched integral engine](research/2026-12-24-batched-simd-integral-engine.md) meets the M4 time target for both bases; direct SCF is still open.*

| # | Milestone | Acceptance criterion | Est. |
|---|---|---|---|
| **M0** | Scaffolding: `Molecule`, units, XYZ parser, basis-set loader (STO-3G, 6-31G, 6-31G\*, cc-pVDZ from BSE JSON), `scripts/gen_refs.py` | Nuclear repulsion for the H₂O reference geometry matches PySCF to $10^{-12}$. Basis function count matches PySCF for 5 molecules × 4 basis sets. | 1 wk |
| **M1** | Boys function, plus $S$, $T$, $V$ via McMurchie–Davidson (Cartesian, then spherical) | Every matrix element matches PySCF `int1e_*` to $10^{-10}$ for H₂O, NH₃, CH₄ in STO-3G and cc-pVDZ. Boys function matches high-precision reference to $10^{-14}$ relative error over $T\in[0,100]$, $m\le 16$. | 1–2 wk |
| **M2** | ERIs (MD), in-core, 8-fold symmetry | Full ERI tensor matches PySCF `int2e` to $10^{-10}$ (STO-3G, 6-31G\*). | 2 wk |
| **M3** | RHF with core guess plus DIIS | H₂O/STO-3G on the Crawford geometry gives **−74.942079928 Eh** (Crawford Project #3). 10-molecule set matches PySCF to $10^{-8}$ Eh. Iteration counts are within ±3 of PySCF with matched settings. | 1 wk |
| **M4** | Performance pass 1: Schwarz screening, shell pairs, Rayon over quartets, direct SCF | Benzene/6-31G\* RHF **≤ 3× PySCF wall time** on the same machine, same thread count. Parallel efficiency ≥ 70% on 4 performance cores. | 2 wk |
| **M5** | RHF analytic gradients | Match finite differences (central, $h=10^{-4}$ Bohr) to $10^{-6}$ Eh/Bohr and match PySCF to $10^{-7}$. Geometry optimization of H₂O converges to PySCF's geometry within $10^{-4}$ Å. | 2 wk |
| **M6** | Grids (Becke + Treutler M4 + Lebedev) and LDA (Slater+VWN5) | $\int\rho = N_{el}$ to $10^{-6}$. LDA energy matches PySCF (identical grid spec) to $10^{-7}$ Eh. Functional values match Libxc to $10^{-12}$ at sample points. | 2–3 wk |
| **M7** | PBE (GGA), SAD guess, EDIIS/ADIIS | PBE/cc-pVDZ energies for the 10-molecule set match PySCF to $10^{-6}$ Eh. The stretched-H₂O and ozone stress cases converge to the PySCF solution. | 2 wk |
| **M8** | Davidson plus CIS and TDA-TDDFT (singlets/triplets), oscillator strengths, NTOs | Lowest 5 excitations for H₂O, formaldehyde, and ethylene match PySCF to $10^{-6}$ eV. Davidson residual $< 10^{-5}$. | 2–3 wk |
| **M9** | Density fitting (DF-J, DF-K) | DF errors versus PySCF-DF $< 10^{-8}$ Eh. Speedup over direct SCF measured on the benchmark set. | 2 wk |
| **MD1** *(side track)* | LJ MD: velocity Verlet, PBC, cell lists, NVE/NVT | NVE energy drift $< 10^{-5}\,\epsilon$ per atom per 1000 steps at $\Delta t = 0.005\,\tau$. Pressure and energy at a few state points match the Johnson–Zollweg–Gubbins LJ equation of state within statistical error. RDF overlays LAMMPS. | 1–2 wk |
| **MD2** | MD performance: SoA, Verlet lists, SIMD, Rayon, Morton ordering | LJ melt benchmark (32,000 atoms, $r_c=2.5\sigma$) within **2× of single-core LAMMPS** atom-steps/s, with documented multi-core scaling. | 2–3 wk |
| **M10** | BOMD driver (HF/DFT forces + velocity Verlet) | H₂O NVE trajectory of 1 ps at 0.5 fs with tight SCF: total-energy drift $< 10^{-5}$ Eh/ps. | 1–2 wk |
| **M11** | Research experiments (§8) | See §8. | open |
| **M12** | FSSH on Tully's three 1D models | Transmission and reflection probabilities reproduce Tully (1990) figures. | 2 wk |

---

## 7. Validation strategy and benchmark suite

### 7.1 Validation tiers

1. **Unit tests against analytic results.** Examples: s–s overlap closed form, $F_0(T) = \frac12\sqrt{\pi/T}\,\mathrm{erf}(\sqrt T)$, H atom energies, LJ dimer minimum at $2^{1/6}\sigma$.
2. **Element-wise integral tests against PySCF.** Every integral class is tested independently *before* SCF. This is where most bugs are caught.
3. **Energies, gradients, and excitation energies against PySCF.** Use a pinned version, with references stored as JSON containing geometry, basis, grid spec, and PySCF version.
4. **Physical invariants** (property tests):
   - Energy is invariant under rigid rotation and translation (catches angular-momentum ordering bugs).
   - $\mathrm{Tr}(PS) = N_{el}$, idempotency $PSP = 2P$, Brillouin condition $\|FPS - SPF\| \to 0$.
   - Total force sums to zero.
   - Gradients match finite differences.
   - Grid integrates $\rho$ to $N_{el}$.
   - Thomas–Reiche–Kuhn sum rule for RPA oscillator strengths, approaching $N_{el}$ in a complete basis (used as a trend check).
5. **Dynamics invariants:** NVE energy drift, conserved total momentum, time-reversibility (run forward and backward, measure deviation), and Maxwell–Boltzmann velocity distribution in NVT.
6. **Regression:** CI runs tiers 1–4 on every commit. Fast set < 60 s.

**Tolerances:** integrals $10^{-10}$; HF energy $10^{-8}$ Eh; DFT energy $10^{-6}$ Eh (grid-matched); gradients $10^{-6}$ Eh/Bohr; excitation energies $10^{-5}$ eV (HF) or $10^{-4}$ eV (DFT).

### 7.2 Benchmark molecule set

| Tier | Molecules | Basis sets | Approx. $N$ (cc-pVDZ) |
|---|---|---|---|
| Tiny | H₂, HeH⁺, H₂O, NH₃, CH₄, HF, N₂ | STO-3G, 6-31G\*, cc-pVDZ | 2–28 |
| Small | Formaldehyde, ethylene, benzene, pyridine, glycine | 6-31G\*, cc-pVDZ, def2-SVP | 40–120 |
| Medium | (H₂O)$_n$ clusters, $n=2..16$ (scaling series); caffeine; a donor–bridge–acceptor CT dye (e.g. a small push–pull molecule) | cc-pVDZ, def2-SVP | 50–400 |
| Stress / SCF-difficult | Stretched H₂O ($2\times R_e$), ozone, other closed-shell SCF-difficult cases from the literature | 6-31G\* | small |

The water-cluster series is the **scaling benchmark**: it varies $N$ while keeping chemistry fixed, so plots of time versus $N$ give clean effective exponents.

### 7.3 Metrics collected per run (machine-readable JSON)

- Wall time, broken down by phase: 1e integrals, ERI/JK, diagonalization, grid/XC, other.
- Thread count and core type (performance or efficiency, where detectable). Parallel efficiency $E_p = T_1/(p\,T_p)$.
- Peak RSS memory (`getrusage`).
- SCF iterations, final $\|[F,PS]\|$, energy error versus reference.
- ERI quartets computed versus screened out.
- For MD: atom-steps/s, ns/day, energy drift per atom per ns.
- For AIMD: **wall time per simulated ps** and **energy drift per ps**. These are the two axes for §8.

### 7.4 Performance targets (relative, measured on the same machine)

Absolute numbers depend on the chip (M1, M1 Pro, or M1 Max), so targets are ratios against reference codes run locally.

| Workload | Target |
|---|---|
| RHF energy, benzene/6-31G\* | ≤ 3× PySCF (M4). ≤ 1.5× PySCF with the native optimized ERI engine (stretch goal). |
| RHF, (H₂O)₁₆/cc-pVDZ, direct SCF | Completes in < 16 GB RAM. Effective scaling exponent ≤ 3.0. |
| PBE/def2-SVP, caffeine | ≤ 2× PySCF wall time |
| CIS, 10 roots, formaldehyde/cc-pVDZ | ≤ 2× PySCF |
| LJ melt, 32k atoms | ≤ 2× LAMMPS single core; ≥ 5× speedup on 8 threads |
| Parallel efficiency, ERI/JK | ≥ 70% on performance cores |

---

## 8. Proposed research question

### 8.1 Question

> **For Born–Oppenheimer MD on a commodity CPU, how much wall time per simulated picosecond can be saved by an *error-budgeted* SCF?** Here the SCF convergence tolerance, the integral-screening threshold, and the arithmetic precision (f32 vs f64) are chosen *each step* from an explicit bound on the nuclear-force error. The constraint is that long-time energy drift and structural observables stay statistically indistinguishable from a tightly converged reference.

### 8.2 Why this question

- **Measurable with a single scalar trade-off:** cost per ps versus energy drift per ps, plus a structural check (RDF / bond-length distribution).
- **It exercises the whole stack:** SCF, integrals, gradients, MD integrators, and CPU performance (f32 NEON lanes, screening).
- **Fits local hardware:** small molecules (H₂O, (H₂O)$_n$, glycine) in small basis sets at thousands of MD steps.
- **Builds on Phase 1–5 code** instead of needing a separate effort.

### 8.3 What already exists (must be read before claiming novelty)

- **Extrapolation and warm starts:** ASPC [Kolafa04]; XL-BOMD [Niklasson08], which gives time reversibility with few SCF iterations; second-generation CPMD [KKMP07]; Grassmann extrapolation of density matrices [PDSL21].
- **Mixed precision ERIs:** used on GPUs [LUM11]. Less explored on CPU SIMD where the f32/f64 ratio is only 2× rather than 32–64×.
- **Error-controlled screening:** density-weighted screening [HA89] and incremental Fock builds.

**The likely novel slice:** almost all of these fix the tolerances *a priori*. The candidate contribution is a **controller** that converts a target force error $\delta f$ into per-step choices of (SCF tolerance, screening threshold, precision) using estimates available inside the SCF. Examples: commutator norm → force error via a linear-response bound; quartet magnitude bounds → screening error; f32 rounding statistics. This is then evaluated as a Pareto frontier on CPU. **A literature review in M11 must confirm this gap.** Adaptive-precision AIMD may already be addressed in the XL-BOMD or CP2K literature, and that would change the framing.

### 8.4 Experimental design

1. **Systems:** H₂O, (H₂O)₈, glycine, and protonated water dimer (Zundel cation). HF/6-31G\* and PBE/def2-SVP.
2. **Reference:** SCF converged to $\|[F,PS]\| < 10^{-10}$, no screening, f64, velocity Verlet at 0.5 fs, 10 ps NVE.
3. **Baselines:** fixed loose tolerances (several values) with (a) previous-step guess, (b) ASPC, (c) XL-BOMD.
4. **Treatment:** the error-budget controller over the same extrapolators, with $\delta f \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ Eh/Bohr.
5. **Outputs:**
   - Pareto plot of wall time per ps against energy drift per ps.
   - Force-error histograms versus the reference along the same trajectory, replayed.
   - RDF / bond-length distributions with a Kolmogorov–Smirnov test against the reference.
   - Fraction of steps that used f32.
6. **Success criterion:** at least **3× lower cost per ps** than the tightly converged reference, with drift within 2× of the best fixed-tolerance baseline at equal cost, or a clear negative result explaining why not. A well-measured negative result is still a publishable-quality finding for a blog post or workshop paper.

### 8.5 Alternative questions (backups)

- **CPU-optimized J/K for small molecules:** how far can code-generated, NEON-vectorized shell-quartet kernels close the gap to libcint and Libint at low angular momentum? Pure engineering; very measurable.
- **Charge-transfer diagnostics versus geometry:** how CIS and TDA-PBE CT-state energies and hole–electron distances change along a donor–acceptor torsion coordinate. Scientific; needs M8 and M5.
- **Heterogeneous-core scheduling:** performance versus efficiency core-aware work partitioning for ERI and MD workloads on Apple Silicon.

---

## 9. Open decisions for the project owner

1. **Hand-written integrals vs. libcint first.** Hand-written is recommended for learning, with libcint as a cross-check. Using libcint first would skip ~4 weeks but bypass the core numerical learning.
2. **Spherical vs. Cartesian d-functions.** Spherical matches PySCF defaults for cc-pVDZ and def2. 6-31G\* is conventionally Cartesian (6d), so references must match.
3. **Linear algebra backend:** faer (default, portable) vs. Accelerate on macOS. Settle this with a benchmark at M4.
4. **Primary dev machine.** CI on Linux x86-64 plus benchmarks on the M1 keeps results reproducible; record CPU model in every benchmark JSON.

---

## 10. References

Textbooks and tutorials:
- [SO] A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry*, Dover (1996).
- [HJO] T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*, Wiley (2000). The definitive source for integrals (ch. 9) and SCF.
- [AT] M. P. Allen, D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed., OUP (2017). [FS] D. Frenkel, B. Smit, *Understanding Molecular Simulation*.
- Crawford Group Programming Projects, github.com/CrawfordGroup/ProgrammingProjects. Psi4Numpy, github.com/psi4/psi4numpy.

Integrals and SCF:
- [Boys50] S. F. Boys, *Proc. R. Soc. A* **200**, 542 (1950).
- [MD78] L. E. McMurchie, E. R. Davidson, *J. Comput. Phys.* **26**, 218 (1978).
- [OS86] S. Obara, A. Saika, *J. Chem. Phys.* **84**, 3963 (1986).
- [HGP88] M. Head-Gordon, J. A. Pople, *J. Chem. Phys.* **89**, 5777 (1988).
- [HA89] M. Häser, R. Ahlrichs, *J. Comput. Chem.* **10**, 104 (1989). Direct SCF and screening.
- [Pulay80] P. Pulay, *Chem. Phys. Lett.* **73**, 393 (1980). [Pulay82] *J. Comput. Chem.* **3**, 556 (1982).
- [KSC02] K. N. Kudin, G. E. Scuseria, E. Cancès, *J. Chem. Phys.* **116**, 8255 (2002). EDIIS.
- [HY10] X. Hu, W. Yang, *J. Chem. Phys.* **132**, 054109 (2010). ADIIS.
- [VAF93] O. Vahtras, J. Almlöf, M. W. Feyereisen, *Chem. Phys. Lett.* **213**, 514 (1993). [Weigend02] F. Weigend, *PCCP* **4**, 4285 (2002).
- [Neese09] F. Neese et al., *Chem. Phys.* **356**, 98 (2009). RIJCOSX.
- [BSE19] B. P. Pritchard et al., *J. Chem. Inf. Model.* **59**, 4814 (2019). Basis Set Exchange.

DFT:
- [HK64] P. Hohenberg, W. Kohn, *Phys. Rev.* **136**, B864 (1964). [KS65] W. Kohn, L. J. Sham, *Phys. Rev.* **140**, A1133 (1965).
- [Becke88] A. D. Becke, *J. Chem. Phys.* **88**, 2547 (1988). Multicenter integration.
- [TA95] O. Treutler, R. Ahlrichs, *J. Chem. Phys.* **102**, 346 (1995).
- [LL99] V. I. Lebedev, D. N. Laikov, *Dokl. Math.* **59**, 477 (1999).
- [VWN80] S. H. Vosko, L. Wilk, M. Nusair, *Can. J. Phys.* **58**, 1200 (1980).
- [PBE96] J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
- [Libxc18] S. Lehtola et al., *SoftwareX* **7**, 1 (2018).

Excited states:
- [FHPF92] J. B. Foresman, M. Head-Gordon, J. A. Pople, M. J. Frisch, *J. Phys. Chem.* **96**, 135 (1992). CIS.
- [Casida95] M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I, World Scientific (1995).
- [HHG99] S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999). TDA.
- [Dav75] E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
- [DWHG03] A. Dreuw, J. L. Weisman, M. Head-Gordon, *J. Chem. Phys.* **119**, 2943 (2003). [DHG05] A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005).

Dynamics:
- [Verlet67] L. Verlet, *Phys. Rev.* **159**, 98 (1967). [Swope82] W. C. Swope et al., *J. Chem. Phys.* **76**, 637 (1982).
- [Tully90] J. C. Tully, *J. Chem. Phys.* **93**, 1061 (1990).
- [Kolafa04] J. Kolafa, *J. Comput. Chem.* **25**, 335 (2004). ASPC.
- [Niklasson08] A. M. N. Niklasson, *Phys. Rev. Lett.* **100**, 123004 (2008). XL-BOMD.
- [KKMP07] T. D. Kühne, M. Krack, F. R. Mohamed, M. Parrinello, *Phys. Rev. Lett.* **98**, 066401 (2007).
- [PDSL21] É. Polack, G. Dusson, B. Stamm, F. Lipparini, Grassmann extrapolation of density matrices for BOMD, *J. Chem. Theory Comput.* (2021). *(verify volume/pages)*
- [JZG93] J. K. Johnson, J. A. Zollweg, K. E. Gubbins, *Mol. Phys.* **78**, 591 (1993). LJ equation of state.
- [LUM11] N. Luehr, I. S. Ufimtsev, T. J. Martínez, *J. Chem. Theory Comput.* **7**, 949 (2011). Mixed-precision ERIs on GPU.

Software:
- [PySCF18] Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018). [PySCF20] Q. Sun et al., *J. Chem. Phys.* **153**, 024109 (2020).
- [Sun15] Q. Sun, *J. Comput. Chem.* **36**, 1664 (2015). libcint.
- [Psi4-20] D. G. A. Smith et al., *J. Chem. Phys.* **152**, 184108 (2020).
- [CP2K20] T. D. Kühne et al., *J. Chem. Phys.* **152**, 194103 (2020). [Quickstep05] J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005).
- [LAMMPS22] A. P. Thompson et al., *Comput. Phys. Commun.* **271**, 108171 (2022).
- REST: github.com/RESTGroup, rest-doc.readthedocs.io. Rust `libcint` crate: docs.rs/crate/libcint. `faer`: docs.rs/faer. `bse`: docs.rs/crate/bse.

*Citations were written from memory except the Rust ecosystem entries, which were checked on 2026-10-27. Verify bibliographic details before reusing them in any publication.*
