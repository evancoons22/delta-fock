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
use std::time::Instant;

use faer::Mat;
use rayon::prelude::*;

use crate::basis::BasisSet;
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
    pub eri: EriTensor,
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
        let eri = compute_eri(basis);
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

/// Coulomb and exchange matrices for a (symmetric) density P.
///
/// This is the O(N⁴) heart of Hartree–Fock. This version loops over every
/// index with the packed ERI lookup. It is simple and correct, but it is the
/// first thing to optimise (loop over unique quartets only, screen on P, use
/// density fitting, ...).
pub fn build_jk(eri: &EriTensor, p: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = eri.n;
    let pv: Vec<f64> = (0..n * n).map(|x| p[(x / n, x % n)]).collect();

    // Rows of the lower triangle, computed in parallel.
    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut jrow = vec![0.0; i + 1];
            let mut krow = vec![0.0; i + 1];
            for j in 0..=i {
                let (mut jsum, mut ksum) = (0.0, 0.0);
                for k in 0..n {
                    for l in 0..n {
                        let pkl = pv[k * n + l];
                        jsum += pkl * eri.get(i, j, k, l);
                        ksum += pkl * eri.get(i, k, j, l);
                    }
                }
                jrow[j] = jsum;
                krow[j] = ksum;
            }
            (jrow, krow)
        })
        .collect();

    let mut jm = Mat::<f64>::zeros(n, n);
    let mut km = Mat::<f64>::zeros(n, n);
    for (i, (jrow, krow)) in rows.iter().enumerate() {
        for j in 0..=i {
            jm[(i, j)] = jrow[j];
            jm[(j, i)] = jrow[j];
            km[(i, j)] = krow[j];
            km[(j, i)] = krow[j];
        }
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
        orthogonalizer(&self.integrals.overlap, lindep_threshold)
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

    /// F = H + J(P) − ½ K(P).
    pub fn fock(&self, p: &Mat<f64>) -> Mat<f64> {
        let (j, k) = build_jk(&self.integrals.eri, p);
        &self.integrals.core_hamiltonian + j - 0.5 * k
    }

    pub fn run(&self, opts: &ScfOptions) -> Result<RhfResult> {
        let start = Instant::now();
        let ints = &self.integrals;
        let s = &ints.overlap;
        let h = &ints.core_hamiltonian;
        let x = orthogonalizer(s, opts.lindep_threshold);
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
            let error = x.transpose() * (&fps - fps.transpose()) * &x;
            let gradient = max_abs(&error);

            let next_f = if opts.diis {
                diis.extrapolate(f.clone(), error)
            } else {
                f.clone()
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

            if iteration > 1
                && delta_energy.abs() < opts.energy_tolerance
                && gradient < opts.gradient_tolerance
            {
                converged = true;
                break;
            }
            p = self.density(&self.diagonalize(&next_f, &x).1);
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
