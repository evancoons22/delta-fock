//! Restricted (closed-shell) Hartree–Fock via the Roothaan–Hall equations.
//!
//! ```text
//! F C = S C ε                                   (generalised eigenproblem)
//! P_μν = 2 Σ_{i ∈ occ} C_μi C_νi                (density matrix)
//! F_μν = H_μν + J_μν − ½ K_μν                   (Fock matrix)
//! J_μν = Σ_λσ P_λσ (μν|λσ)                      (Coulomb)
//! K_μν = Σ_λσ P_λσ (μλ|νσ)                      (exchange)
//! E    = ½ Σ_μν P_μν (H_μν + F_μν) + E_nn
//! ```
//!
//! F depends on P, which depends on the eigenvectors of F, so the equations
//! are solved by **self-consistent field (SCF)** iteration:
//! guess P → build F(P) → diagonalise → new P → repeat until nothing changes.
//!
//! "Nothing changes" is measured by the energy change and by the orbital
//! gradient `FPS − SPF`, which is exactly zero at a converged solution (F and
//! P commute in the S metric). Pulay's **DIIS** uses that same commutator as
//! an error vector to extrapolate a better Fock matrix from previous iterations.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use faer::Mat;
use rayon::prelude::*;

use crate::basis::BasisSet;
use crate::integrals::simd::{F64x4, LANES};
use crate::integrals::{EriTensor, compute_eri, kinetic_matrix, nuclear_matrix, overlap_matrix};
use crate::linalg::{dot, max_abs, orthogonalizer, solve_small, sym_eigen};
use crate::molecule::Molecule;
use crate::molecule::distance;
use crate::{Result, bail};

/// All integrals an RHF calculation needs (computed once, reused every iteration).
#[derive(Debug, Clone)]
pub struct Integrals {
    pub overlap: Mat<f64>,
    pub kinetic: Mat<f64>,
    pub nuclear: Mat<f64>,
    /// Attraction to external point charges (zero unless the molecule is embedded,
    /// see [`Rhf::with_external_charges`]).
    pub external: Mat<f64>,
    /// H = T + V (+ V_ext): the energy of one electron alone in the field of the
    /// nuclei and any external charges.
    pub core_hamiltonian: Mat<f64>,
    pub eri: Arc<EriTensor>,
    /// Wall-clock seconds spent on (one-electron, two-electron) integrals.
    pub timings: (f64, f64),
}

impl Integrals {
    pub fn compute(mol: &Molecule, basis: &BasisSet) -> Self {
        let t0 = Instant::now();
        let overlap = overlap_matrix(basis);
        let kinetic = kinetic_matrix(basis);
        let nuclear = nuclear_matrix(basis, &mol.point_charges());
        let core_hamiltonian = &kinetic + &nuclear;
        let t1 = Instant::now();
        let eri = Arc::new(compute_eri(basis));
        let t2 = Instant::now();
        let n = basis.n_basis;
        Self {
            overlap,
            kinetic,
            nuclear,
            external: Mat::zeros(n, n),
            core_hamiltonian,
            eri,
            timings: ((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64()),
        }
    }
}

/// Everything one contiguous run of integrals (ij|kl), l = 0, 1, ..., touches at fixed
/// i, j, k. All slices have the same length and are indexed by l.
struct JkRun<'a> {
    v: &'a [f64],
    /// P_kl and the J_kl accumulator, as packed triangles.
    p_kl: &'a [f64],
    j_kl: &'a mut [f64],
    p_i: &'a [f64],
    p_j: &'a [f64],
    k_i: &'a mut [f64],
    k_j: &'a mut [f64],
}

impl JkRun<'_> {
    /// J_kl += v·p_ij, K_il += v·P_jk, K_jl += v·P_ik. Returns the three sums over l:
    /// Σ v·P_kl (for J_ij), Σ v·P_jl (for K_ik) and Σ v·P_il (for K_jk).
    #[inline(always)]
    fn apply(self, p_ij: f64, p_ik: f64, p_jk: f64) -> [f64; 3] {
        let n = self.v.len();
        let (v, v_end) = self.v.as_chunks::<LANES>();
        let (p_kl, p_kl_end) = self.p_kl[..n].as_chunks::<LANES>();
        let (p_i, p_i_end) = self.p_i[..n].as_chunks::<LANES>();
        let (p_j, p_j_end) = self.p_j[..n].as_chunks::<LANES>();
        let (j_kl, j_kl_end) = self.j_kl[..n].as_chunks_mut::<LANES>();
        let (k_i, k_i_end) = self.k_i[..n].as_chunks_mut::<LANES>();
        let (k_j, k_j_end) = self.k_j[..n].as_chunks_mut::<LANES>();

        let [vij, vik, vjk] = [p_ij, p_ik, p_jk].map(F64x4::splat);
        let mut sums = [F64x4::ZERO; 3];
        for ((((((v, d), pi), pj), jk), ki), kj) in v
            .iter()
            .zip(p_kl)
            .zip(p_i)
            .zip(p_j)
            .zip(j_kl)
            .zip(k_i)
            .zip(k_j)
        {
            let v = F64x4(*v);
            sums[0] = v.mul_add(F64x4(*d), sums[0]);
            sums[1] = v.mul_add(F64x4(*pj), sums[1]);
            sums[2] = v.mul_add(F64x4(*pi), sums[2]);
            *jk = v.mul_add(vij, F64x4(*jk)).0;
            *ki = v.mul_add(vjk, F64x4(*ki)).0;
            *kj = v.mul_add(vik, F64x4(*kj)).0;
        }
        let mut out = sums.map(F64x4::sum);
        for (l, &v) in v_end.iter().enumerate() {
            out[0] += v * p_kl_end[l];
            out[1] += v * p_j_end[l];
            out[2] += v * p_i_end[l];
            j_kl_end[l] += v * p_ij;
            k_i_end[l] += v * p_jk;
            k_j_end[l] += v * p_ik;
        }
        out
    }
}

/// Coulomb and exchange matrices for a (symmetric) density P.
///
/// Streams once over the unique 8-fold-symmetric ERIs in packed storage,
/// accumulating into thread-local buffers before reducing. Each unique quartet
/// `(ij|kl)` with `i ≥ j`, `k ≥ l`, `ij ≥ kl` represents `8 / (2^[i=j] · 2^[k=l] · 2^[ij=kl])`
/// ordered quartets; weighting by the inverse stabilizer size `s_ij · s_kl · s_ijkl`
/// makes the 2 J and 4 K updates exact across all diagonal coincidences once
/// symmetrised (`M + Mᵀ`) at the end.
///
/// In packed storage the integrals with fixed i, j, k are contiguous in l, so all six
/// updates are vector operations (`JkRun`). The few entries with k = l or kl = ij, whose
/// weights differ, are handled one by one.
pub fn build_jk(eri: &EriTensor, p: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = eri.n;
    let pv: Vec<f64> = (0..n * n).map(|x| p[(x / n, x % n)]).collect();
    let n_pair = n * (n + 1) / 2;

    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let p_tri: Vec<f64> = pairs.iter().map(|&(i, j)| pv[i * n + j]).collect();

    let packed = eri.packed();
    let n_threads = if n_pair <= 128 {
        1
    } else {
        rayon::current_num_threads().min(n_pair)
    };
    // Packed J and square K, both still to be symmetrised.
    let partials: Vec<(Vec<f64>, Vec<f64>)> = (0..n_threads)
        .into_par_iter()
        .map(|tid| {
            let mut j_acc = vec![0.0f64; n_pair];
            let mut k_acc = vec![0.0f64; n * n];
            let (mut k_i, mut k_j) = (vec![0.0f64; n], vec![0.0f64; n]);
            // Striding by n_threads balances the triangular row lengths (kl = 0..=ij)
            // and allocates exactly one accumulator per worker thread.
            for ij in (tid..n_pair).step_by(n_threads) {
                let (i, j) = pairs[ij];
                let s_ij = if i == j { 0.5 } else { 1.0 };
                let row = &packed[ij * (ij + 1) / 2..][..ij + 1];
                let (p_i, p_j) = (&pv[i * n..][..n], &pv[j * n..][..n]);
                let p_ij = s_ij * p_tri[ij];
                let mut j_ij = 0.0;
                k_i.fill(0.0);
                k_j.fill(0.0);

                for k in 0..=i {
                    let first = k * (k + 1) / 2;
                    // Off-diagonal entries l < k, cut off at kl = ij in the last run.
                    let len = if k == i { j } else { k };
                    let run = JkRun {
                        v: &row[first..first + len],
                        p_kl: &p_tri[first..first + len],
                        j_kl: &mut j_acc[first..first + len],
                        p_i: &p_i[..len],
                        p_j: &p_j[..len],
                        k_i: &mut k_i[..len],
                        k_j: &mut k_j[..len],
                    };
                    let [dj, di, dk] = run.apply(p_ij, p_i[k], p_j[k]);
                    j_ij += dj;
                    k_i[k] += di;
                    k_j[k] += dk;

                    // The run's last entry: (ij|kk), or (ij|ij) when k = i.
                    let l = len;
                    let v = row[first + l];
                    let s_kl = if k == l { 0.5 } else { 1.0 };
                    let same = k == i;
                    let w = v * s_kl * if same { 0.5 } else { 1.0 };
                    j_ij += v * s_kl * p_tri[first + l];
                    if !same {
                        j_acc[first + l] += v * s_kl * p_ij;
                    }
                    k_i[k] += w * p_j[l];
                    k_i[l] += w * p_j[k];
                    k_j[k] += w * p_i[l];
                    k_j[l] += w * p_i[k];
                }

                j_acc[ij] += s_ij * j_ij;
                for (acc, v) in k_acc[i * n..][..n].iter_mut().zip(&k_i) {
                    *acc += s_ij * v;
                }
                for (acc, v) in k_acc[j * n..][..n].iter_mut().zip(&k_j) {
                    *acc += s_ij * v;
                }
            }
            (j_acc, k_acc)
        })
        .collect();

    let mut j_raw = vec![0.0f64; n_pair];
    let mut k_raw = vec![0.0f64; n * n];
    for (jb, kb) in partials {
        for (a, b) in j_raw.iter_mut().zip(&jb) {
            *a += *b;
        }
        for (a, b) in k_raw.iter_mut().zip(&kb) {
            *a += *b;
        }
    }

    let mut jm = Mat::<f64>::zeros(n, n);
    let mut km = Mat::<f64>::zeros(n, n);
    for (&(i, j), &v) in pairs.iter().zip(&j_raw) {
        // 2 (J + Jᵀ) of a lower triangle: off-diagonal 2 J_ij, diagonal 4 J_ii.
        let jv = if i == j { 4.0 * v } else { 2.0 * v };
        let kv = k_raw[i * n + j] + k_raw[j * n + i];
        jm[(i, j)] = jv;
        jm[(j, i)] = jv;
        km[(i, j)] = kv;
        km[(j, i)] = kv;
    }
    (jm, km)
}

/// Where the first density matrix comes from.
#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Diagonalise H alone (ignore electron–electron repulsion). Simple, but often poor:
    /// with no screening from other electrons, orbitals are far too contracted around
    /// the nuclei and the occupied/virtual ordering can come out wrong.
    CoreHamiltonian,
    /// Generalised Wolfsberg–Helmholz (extended-Hückel-like) guess:
    /// F_μν = ½ K (H_μμ + H_νν) S_μν with K = 1.75, F_μμ = H_μμ.
    Gwh,
    /// Start from a given density, e.g. the converged density of a nearby geometry.
    Density(Mat<f64>),
}

#[derive(Debug, Clone)]
pub struct ScfOptions {
    pub max_iterations: usize,
    /// Converged when |ΔE| is below this (hartree) ...
    pub energy_tolerance: f64,
    /// ... and max |Xᵀ(FPS − SPF)X| is below this.
    pub gradient_tolerance: f64,
    /// Use Pulay DIIS extrapolation (turn off to see plain Roothaan iterations).
    pub diis: bool,
    /// Number of previous Fock matrices DIIS may combine.
    pub diis_space: usize,
    /// Overlap eigenvalues below this are treated as linear dependencies and removed.
    pub lindep_threshold: f64,
    pub guess: InitialGuess,
    /// Print one line per iteration.
    pub verbose: bool,
}

impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            gradient_tolerance: 1e-8,
            diis: true,
            diis_space: 8,
            lindep_threshold: 1e-8,
            guess: InitialGuess::Gwh,
            verbose: false,
        }
    }
}

/// Diagnostics for one SCF iteration.
#[derive(Debug, Clone)]
pub struct ScfIteration {
    pub iteration: usize,
    pub energy: f64,
    pub delta_energy: f64,
    /// max |Xᵀ(FPS − SPF)X|, the orbital gradient (zero at convergence).
    pub orbital_gradient: f64,
    /// Number of Fock matrices DIIS combined to produce the next guess.
    pub diis_size: usize,
}

#[derive(Debug, Clone)]
pub struct RhfResult {
    pub converged: bool,
    /// Total energy E_elec + E_nn (hartree).
    pub energy: f64,
    pub electronic_energy: f64,
    /// Nuclear repulsion, plus the nuclei's interaction with any external charges.
    pub nuclear_repulsion: f64,
    /// Orbital energies ε (ascending), one per molecular orbital.
    pub orbital_energies: Vec<f64>,
    /// MO coefficients: column i holds orbital i in the AO basis.
    pub coefficients: Mat<f64>,
    pub density: Mat<f64>,
    pub fock: Mat<f64>,
    pub n_occupied: usize,
    pub iterations: Vec<ScfIteration>,
    pub scf_seconds: f64,
}

/// Single-pass variational + Harris–Foulkes energy bracket and orbital-gradient
/// diagnostics evaluated from a predicted Fock matrix `F_pred` using exactly **1**
/// Fock build `F(P₁)`.
#[derive(Debug, Clone)]
pub struct HarrisBracketResult {
    /// Strict variational energy `E[P₁] = ½ Tr[P₁(H + F₁)] + E_nn` (upper bound in RHF/DFT).
    pub energy_var: f64,
    /// Harris–Foulkes energy `E_H[P₁] = E[P₁] + Tr[(P₂ − P₁) F₁]`.
    pub energy_harris: f64,
    /// Midpoint estimate `½ (E_var + E_H)`.
    pub energy_mid: f64,
    /// Bracket width `W = E_var − E_H` (exact zero-ensemble error indicator).
    pub bracket_width: f64,
    /// Orthonormal commutator Frobenius norm `‖Xᵀ (F₁ P₁ S − S P₁ F₁) X‖_F`.
    pub commutator_frob: f64,
    /// Orthonormal commutator max abs `max |Xᵀ (F₁ P₁ S − S P₁ F₁) X|`.
    pub commutator_max: f64,
    /// Analytic leading-order orbital-rotation energy estimate `2 Σ_{a,i} |F_{ai}|² / (ε_a − ε_i)`.
    pub pt2_estimate_eh: f64,
    /// Orbitals and density obtained by diagonalising `F_pred`.
    pub orbital_energies: Vec<f64>,
    pub coefficients: Mat<f64>,
    pub density: Mat<f64>,
    /// Density `P₂` from diagonalising `F₁ = F(P₁)` (used in `E_H`).
    pub density_next: Mat<f64>,
    /// Exact Fock matrix `F₁ = F(P₁)`.
    pub fock: Mat<f64>,
    /// Wall-clock seconds for diagonalisation + 1 Fock build + diagnostics.
    pub elapsed_seconds: f64,
}

/// Output of [`Rhf::run_bracket_gated`]: either accepted after 1 Fock build
/// (`fell_back == false`) or refined to full SCF convergence from `P₁`.
#[derive(Debug, Clone)]
pub struct BracketGatedResult {
    pub energy: f64,
    pub fell_back: bool,
    pub fock_builds: usize,
    pub bracket: HarrisBracketResult,
    pub scf: Option<RhfResult>,
    pub total_seconds: f64,
}

impl RhfResult {
    /// (HOMO, LUMO) orbital energies; LUMO is `None` in a minimal basis with no virtual orbitals.
    pub fn homo_lumo(&self) -> (f64, Option<f64>) {
        (
            self.orbital_energies[self.n_occupied - 1],
            self.orbital_energies.get(self.n_occupied).copied(),
        )
    }
}

/// Pulay's Direct Inversion in the Iterative Subspace.
///
/// Find coefficients c (Σc = 1) that minimise |Σ c_i e_i|², where e_i are
/// the stored error matrices, then use F = Σ c_i F_i. With a Lagrange
/// multiplier λ this is the small linear system
///
/// ```text
/// | B   −1 | | c |   |  0 |
/// | −1   0 | | λ | = | −1 |,     B_ij = ⟨e_i, e_j⟩
/// ```
#[derive(Debug, Default)]
pub struct Diis {
    space: usize,
    focks: VecDeque<Mat<f64>>,
    errors: VecDeque<Mat<f64>>,
}

impl Diis {
    pub fn new(space: usize) -> Self {
        Self {
            space,
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.focks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.focks.is_empty()
    }

    /// Add (F, e) and return the extrapolated Fock matrix.
    #[allow(clippy::needless_range_loop)] // index loops mirror the B-matrix definition
    pub fn extrapolate(&mut self, fock: Mat<f64>, error: Mat<f64>) -> Mat<f64> {
        if self.focks.len() == self.space {
            self.focks.pop_front();
            self.errors.pop_front();
        }
        self.focks.push_back(fock);
        self.errors.push_back(error);

        loop {
            let m = self.focks.len();
            let mut b = vec![vec![0.0; m + 1]; m + 1];
            for i in 0..m {
                for j in 0..=i {
                    let v = dot(&self.errors[i], &self.errors[j]);
                    b[i][j] = v;
                    b[j][i] = v;
                }
            }
            // Near convergence B_ij ~ |e|² can be 1e-20, far below the −1 entries of the
            // constraint row, and the solver would declare B singular. Rescaling B so its
            // largest diagonal entry is 1 leaves the coefficients c unchanged.
            let scale = (0..m).map(|i| b[i][i]).fold(0.0f64, f64::max);
            if scale > 0.0 {
                for row in b.iter_mut().take(m) {
                    row.iter_mut().take(m).for_each(|v| *v /= scale);
                }
            }
            for i in 0..m {
                b[i][m] = -1.0;
                b[m][i] = -1.0;
            }
            let mut rhs = vec![0.0; m + 1];
            rhs[m] = -1.0;

            match solve_small(b, rhs) {
                Some(c) => {
                    let mut f = Mat::<f64>::zeros(self.focks[0].nrows(), self.focks[0].ncols());
                    for (ci, fi) in c.iter().zip(&self.focks) {
                        f += *ci * fi;
                    }
                    return f;
                }
                // Error vectors became linearly dependent: forget the oldest and retry.
                None if m > 1 => {
                    self.focks.pop_front();
                    self.errors.pop_front();
                }
                None => return self.focks[0].clone(),
            }
        }
    }
}

/// A closed-shell molecule with its integrals, ready to run SCF.
#[derive(Clone)]
pub struct Rhf {
    pub molecule: Molecule,
    pub basis: BasisSet,
    pub integrals: Integrals,
    pub n_occupied: usize,
    /// External point charges `(q, position in bohr)` that the electrons and nuclei
    /// feel, as in QM/MM electrostatic embedding. They have no basis functions and
    /// do not interact with each other (that constant is left out of the energy).
    pub external_charges: Vec<(f64, [f64; 3])>,
    /// Cached orthogonaliser `(lindep_threshold.to_bits(), X)`, shared across clones.
    cached_x: OnceLock<(u64, Arc<Mat<f64>>)>,
}

impl Rhf {
    /// Compute integrals and check that the system is closed-shell.
    pub fn new(mol: &Molecule, basis: &BasisSet) -> Result<Self> {
        let n_el = mol.n_electrons();
        if !n_el.is_multiple_of(2) {
            bail!("RHF needs an even number of electrons (got {n_el}); open shells need UHF/ROHF");
        }
        if n_el / 2 > basis.n_basis {
            bail!(
                "{} occupied orbitals do not fit in {} basis functions",
                n_el / 2,
                basis.n_basis
            );
        }
        Ok(Self {
            molecule: mol.clone(),
            basis: basis.clone(),
            integrals: Integrals::compute(mol, basis),
            n_occupied: n_el / 2,
            external_charges: Vec::new(),
            cached_x: OnceLock::new(),
        })
    }

    /// Like [`Rhf::new`], with the molecule embedded in a set of point charges.
    pub fn with_external_charges(
        mol: &Molecule,
        basis: &BasisSet,
        charges: &[(f64, [f64; 3])],
    ) -> Result<Self> {
        let mut rhf = Self::new(mol, basis)?;
        rhf.set_external_charges(charges);
        Ok(rhf)
    }

    /// Replace the external point charges. Only the one-electron Hamiltonian changes,
    /// so the (expensive) electron-repulsion integrals are kept.
    pub fn set_external_charges(&mut self, charges: &[(f64, [f64; 3])]) {
        let n = self.basis.n_basis;
        self.external_charges = charges.to_vec();
        self.integrals.external = if charges.is_empty() {
            Mat::zeros(n, n)
        } else {
            nuclear_matrix(&self.basis, charges)
        };
        self.integrals.core_hamiltonian =
            &self.integrals.kinetic + &self.integrals.nuclear + &self.integrals.external;
    }

    /// Set the external one-electron potential matrix directly, e.g. as a sum of
    /// precomputed unit-charge matrices Σ q_k V_k. `charges` must describe the same
    /// charges, for the nuclear–charge energy and the gradient.
    pub fn set_external_potential(&mut self, charges: &[(f64, [f64; 3])], v_ext: Mat<f64>) {
        self.external_charges = charges.to_vec();
        self.integrals.core_hamiltonian =
            &self.integrals.kinetic + &self.integrals.nuclear + &v_ext;
        self.integrals.external = v_ext;
    }

    /// Nuclear repulsion plus the interaction of the nuclei with the external charges.
    pub fn nuclear_energy(&self) -> f64 {
        self.molecule.nuclear_repulsion()
            + nuclear_external_energy(&self.molecule, &self.external_charges)
    }

    /// Solve F'C' = C'ε in the orthonormal basis and transform back: C = X C'.
    pub fn diagonalize(&self, f: &Mat<f64>, x: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
        let fp = x.transpose() * f * x;
        let (eps, cp) = sym_eigen(&fp);
        (eps, x * cp)
    }

    /// P = 2 C_occ C_occᵀ.
    pub fn density(&self, c: &Mat<f64>) -> Mat<f64> {
        let occ = c.subcols(0, self.n_occupied);
        2.0 * occ * occ.transpose()
    }

    /// The orthogonaliser X (XᵀSX = 1) that `run` uses with default options.
    pub fn orthogonalizer(&self, lindep_threshold: f64) -> Mat<f64> {
        (*self.orthogonalizer_cached(lindep_threshold)).clone()
    }

    /// Cached shared handle to X (XᵀSX = 1), avoiding repeated S eigensolves across
    /// warm-started SCF calls and cloned workers.
    fn orthogonalizer_cached(&self, lindep_threshold: f64) -> Arc<Mat<f64>> {
        let bits = lindep_threshold.to_bits();
        let (cached_bits, cached_x) = self.cached_x.get_or_init(|| {
            (
                bits,
                Arc::new(orthogonalizer(&self.integrals.overlap, lindep_threshold)),
            )
        });
        if *cached_bits == bits {
            Arc::clone(cached_x)
        } else {
            Arc::new(orthogonalizer(&self.integrals.overlap, lindep_threshold))
        }
    }

    /// RHF energy functional E[P] = ½ Tr[P(H + F(P))] + E_nn for any density P.
    /// It is an upper bound to the SCF energy when P is idempotent (PSP = 2P) with the
    /// right trace, and it is stationary at the SCF solution.
    pub fn energy_of_density(&self, p: &Mat<f64>) -> f64 {
        let f = self.fock(p);
        0.5 * dot(p, &(&self.integrals.core_hamiltonian + &f)) + self.nuclear_energy()
    }

    /// Harris–Foulkes energy of a guess density P₀: diagonalise F(P₀) once, fill the
    /// lowest orbitals to get P₁, and return
    /// E_H = Tr[P₁ F(P₀)] − ½ Tr[P₀ G(P₀)] + E_nn, together with P₁.
    ///
    /// E_H is stationary at the SCF density, so its error is second order in the error
    /// of P₀, while E[P₀] itself is first order unless P₀ is idempotent.
    pub fn harris_energy(&self, p0: &Mat<f64>, x: &Mat<f64>) -> (f64, Mat<f64>) {
        let h = &self.integrals.core_hamiltonian;
        let f0 = self.fock(p0);
        let g0 = &f0 - h;
        let p1 = self.density(&self.diagonalize(&f0, x).1);
        let e = dot(&p1, &f0) - 0.5 * dot(p0, &g0) + self.nuclear_energy();
        (e, p1)
    }

    /// Single-pass variational + Harris–Foulkes evaluation from a predicted Fock matrix
    /// `f_pred` using **1 exact Fock build** `F₁ = F(P₁)`.
    ///
    /// Diagonalises `f_pred` in the orthonormal basis `x` to obtain idempotent density `P₁`,
    /// builds `F₁ = H + J(P₁) − ½ K(P₁)`, and returns the variational upper bound `E_var`,
    /// Harris–Foulkes energy `E_H`, midpoint `½(E_var + E_H)`, bracket width `W = E_var − E_H`,
    /// orthonormal commutator norm `‖Xᵀ(F₁P₁S − SP₁F₁)X‖_F`, and analytic PT2 estimate.
    pub fn harris_bracket(&self, f_pred: &Mat<f64>, x: &Mat<f64>) -> HarrisBracketResult {
        let t0 = Instant::now();
        let h = &self.integrals.core_hamiltonian;
        let s = &self.integrals.overlap;
        let e_nuc = self.nuclear_energy();

        let (eps1, c1) = self.diagonalize(f_pred, x);
        let p1 = self.density(&c1);
        let f1 = self.fock(&p1);
        let energy_var = 0.5 * dot(&p1, &(h + &f1)) + e_nuc;

        let (_, c2) = self.diagonalize(&f1, x);
        let p2 = self.density(&c2);
        let energy_harris = energy_var + dot(&(&p2 - &p1), &f1);
        let energy_mid = 0.5 * (energy_var + energy_harris);
        let bracket_width = energy_var - energy_harris;

        let fps = &f1 * &p1 * s;
        let comm = x.transpose() * (&fps - fps.transpose()) * x;
        let commutator_frob = dot(&comm, &comm).sqrt();
        let commutator_max = max_abs(&comm);

        let n_occ = self.n_occupied;
        let n_mo = eps1.len();
        let mut pt2_estimate_eh = 0.0;
        if n_mo > n_occ {
            let c_occ = c1.subcols(0, n_occ);
            let c_vir = c1.subcols(n_occ, n_mo - n_occ);
            let f_vo = c_vir.transpose() * &f1 * c_occ;
            for a in 0..(n_mo - n_occ) {
                for i in 0..n_occ {
                    let denom = (eps1[n_occ + a] - eps1[i]).max(0.02);
                    let v = f_vo[(a, i)];
                    pt2_estimate_eh += 2.0 * v * v / denom;
                }
            }
        }

        HarrisBracketResult {
            energy_var,
            energy_harris,
            energy_mid,
            bracket_width,
            commutator_frob,
            commutator_max,
            pt2_estimate_eh,
            orbital_energies: eps1,
            coefficients: c1,
            density: p1,
            density_next: p2,
            fock: f1,
            elapsed_seconds: t0.elapsed().as_secs_f64(),
        }
    }

    /// Zero-ensemble self-verifying SCF: evaluate [`Rhf::harris_bracket`] on `f_pred` (1 Fock
    /// build) and accept `energy_mid` immediately if `|bracket_width| <= max_bracket_eh` and
    /// `commutator_frob <= max_comm_frob`; otherwise fall back to full SCF warm-started from `P₁`.
    pub fn run_bracket_gated(
        &self,
        f_pred: &Mat<f64>,
        max_bracket_eh: f64,
        max_comm_frob: f64,
        opts: &ScfOptions,
    ) -> Result<BracketGatedResult> {
        let t0 = Instant::now();
        let x = self.orthogonalizer_cached(opts.lindep_threshold);
        let bracket = self.harris_bracket(f_pred, &x);
        if bracket.bracket_width.abs() <= max_bracket_eh && bracket.commutator_frob <= max_comm_frob
        {
            return Ok(BracketGatedResult {
                energy: bracket.energy_mid,
                fell_back: false,
                fock_builds: 1,
                bracket,
                scf: None,
                total_seconds: t0.elapsed().as_secs_f64(),
            });
        }
        let mut warm_opts = opts.clone();
        warm_opts.guess = InitialGuess::Density(bracket.density.clone());
        let scf = self.run(&warm_opts)?;
        let fock_builds = 1 + scf.iterations.len();
        let energy = scf.energy;
        Ok(BracketGatedResult {
            energy,
            fell_back: true,
            fock_builds,
            bracket,
            scf: Some(scf),
            total_seconds: t0.elapsed().as_secs_f64(),
        })
    }

    /// F = H + J(P) − ½ K(P).
    pub fn fock(&self, p: &Mat<f64>) -> Mat<f64> {
        let (j, mut k) = build_jk(&self.integrals.eri, p);
        let h = &self.integrals.core_hamiltonian;
        let n = h.nrows();
        for col in 0..n {
            let hc = h.col_as_slice(col);
            let jc = j.col_as_slice(col);
            let kc = k.col_as_slice_mut(col);
            for i in 0..n {
                kc[i] = hc[i] + jc[i] - 0.5 * kc[i];
            }
        }
        k
    }

    pub fn run(&self, opts: &ScfOptions) -> Result<RhfResult> {
        let start = Instant::now();
        let ints = &self.integrals;
        let s = &ints.overlap;
        let h = &ints.core_hamiltonian;
        let x = self.orthogonalizer_cached(opts.lindep_threshold);
        if x.ncols() < self.n_occupied {
            bail!("too few linearly independent basis functions after removing near-dependencies");
        }
        let e_nuc = self.nuclear_energy();

        let mut p = match &opts.guess {
            InitialGuess::CoreHamiltonian => self.density(&self.diagonalize(h, &x).1),
            InitialGuess::Gwh => {
                let n = h.nrows();
                let f = Mat::from_fn(n, n, |i, j| {
                    if i == j {
                        h[(i, i)]
                    } else {
                        0.875 * (h[(i, i)] + h[(j, j)]) * s[(i, j)]
                    }
                });
                self.density(&self.diagonalize(&f, &x).1)
            }
            InitialGuess::Density(d) => {
                if d.nrows() != self.basis.n_basis || d.ncols() != self.basis.n_basis {
                    bail!("guess density has the wrong shape");
                }
                d.clone()
            }
        };

        let mut diis = Diis::new(opts.diis_space);
        let mut history: Vec<ScfIteration> = Vec::new();
        let mut e_old = 0.0;
        let mut converged = false;
        let mut f = h.clone();

        for iteration in 1..=opts.max_iterations {
            f = self.fock(&p);
            let e_elec = 0.5 * dot(&p, &(h + &f));
            let delta_energy = e_elec - e_old;
            e_old = e_elec;

            // Orbital gradient FPS − SPF, expressed in the orthonormal basis.
            let fps = &f * &p * s;
            let error = x.transpose() * (&fps - fps.transpose()) * x.as_ref();
            let gradient = max_abs(&error);

            let is_converged = iteration > 1
                && delta_energy.abs() < opts.energy_tolerance
                && gradient < opts.gradient_tolerance;

            let next_f = if is_converged {
                None
            } else if opts.diis {
                Some(diis.extrapolate(f.clone(), error))
            } else {
                Some(f.clone())
            };
            history.push(ScfIteration {
                iteration,
                energy: e_elec + e_nuc,
                delta_energy,
                orbital_gradient: gradient,
                diis_size: if opts.diis { diis.len() } else { 0 },
            });
            if opts.verbose {
                println!(
                    "  iter {iteration:3}  E = {:18.12}  ΔE = {delta_energy:10.3e}  |FPS−SPF| = {gradient:9.3e}",
                    e_elec + e_nuc
                );
            }

            if is_converged {
                converged = true;
                break;
            }
            p = self.density(&self.diagonalize(next_f.as_ref().unwrap(), &x).1);
        }

        // Orbitals of the final (un-extrapolated) Fock matrix.
        let (orbital_energies, coefficients) = self.diagonalize(&f, &x);
        Ok(RhfResult {
            converged,
            energy: e_old + e_nuc,
            electronic_energy: e_old,
            nuclear_repulsion: e_nuc,
            orbital_energies,
            coefficients,
            density: p,
            fock: f,
            n_occupied: self.n_occupied,
            iterations: history,
            scf_seconds: start.elapsed().as_secs_f64(),
        })
    }
}

/// Σ_A Σ_k Z_A q_k / |R_A − r_k|: nuclei interacting with external point charges.
pub fn nuclear_external_energy(mol: &Molecule, charges: &[(f64, [f64; 3])]) -> f64 {
    let mut e = 0.0;
    for a in &mol.atoms {
        for &(q, r) in charges {
            e += a.z as f64 * q / distance(a.position, r);
        }
    }
    e
}

/// Mulliken partial charges q_A = Z_A − Σ_{μ ∈ A} (PS)_μμ.
///
/// Easy to compute, but strongly basis-set dependent, so treat them as qualitative.
pub fn mulliken_charges(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Mat<f64>,
    overlap: &Mat<f64>,
) -> Vec<f64> {
    let ps = density * overlap;
    let mut q: Vec<f64> = mol.atoms.iter().map(|a| a.z as f64).collect();
    for (mu, atom) in basis.function_atoms().into_iter().enumerate() {
        q[atom] -= ps[(mu, mu)];
    }
    q
}
