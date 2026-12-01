//! Linear response of a converged RHF solution.
//!
//! Everything here comes from one object, the **orbital Hessian**: the second
//! derivative of the energy with respect to rotating occupied orbital i into virtual
//! orbital a. For real rotations of a closed-shell determinant it is
//!
//! ```text
//! A_ai,bj = δ_ab δ_ij (ε_a − ε_i) + 4(ai|bj) − (ab|ij) − (aj|ib)        (singlet)
//! T_ai,bj = δ_ab δ_ij (ε_a − ε_i)           − (ab|ij) − (aj|ib)        (triplet)
//! ```
//!
//! Three uses:
//!
//! * **Stability.** The SCF solution is a local minimum among RHF determinants only if
//!   A is positive definite. If T has a negative eigenvalue the energy goes down by
//!   letting α and β orbitals differ (an RHF → UHF instability, as in stretched H₂).
//!   This is the check that the aufbau "electron configuration" SCF found is the right one.
//! * **Coupled-perturbed HF (CPHF).** A one-electron perturbation V rotates the orbitals
//!   by U = −A⁻¹ v, with v_ai = (C_vᵀ V C_o)_ai, and changes the density by
//!   P¹ = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ).
//! * **Polarization by point charges.** For charges q_k at points r_k, the energy to
//!   second order is
//!
//!   ```text
//!   E(q) = E₀ + Σ_k q_k φ_k + ½ Σ_kl q_k Π_kl q_l + O(q³)
//!   φ_k  = electrostatic potential of the molecule at r_k  (Hellmann–Feynman: ∂E/∂q_k)
//!   Π_kl = Tr(V_k P¹_l) = −4 v_kᵀ A⁻¹ v_l                   (negative semidefinite)
//!   ```
//!
//!   where V_k is the potential-energy matrix of a unit charge at r_k. Once φ and Π are
//!   known, the energy of *any* arrangement of charges on those points costs O(K²)
//!   instead of an SCF. This is the cheap model of an electrostatic environment that the
//!   theozyme experiments in `ml/theozyme` build on.

use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef, Side};
use rayon::prelude::*;

use crate::integrals::{EriTensor, nuclear_matrix};
use crate::linalg::{dot, sym_eigenvalues};
use crate::molecule::distance;
use crate::scf::{Rhf, RhfResult};
use crate::{Result, bail};

/// Dense MO-basis ERIs (pq|rs) over all molecular orbitals, from the four successive
/// one-index transforms (each O(N⁵)). Memory is N⁴ doubles, so this is for small molecules.
pub struct MoEri {
    pub n: usize,
    data: Vec<f64>,
}

impl MoEri {
    pub fn new(eri: &EriTensor, c: &Mat<f64>) -> Result<Self> {
        let n_ao = eri.n;
        let m = c.ncols();
        if n_ao > 160 {
            bail!("dense MO transform of {n_ao} functions would need too much memory");
        }
        // Dense AO tensor, index p + n(q + n(r + n s)).
        let mut t = vec![0.0; n_ao.pow(4)];
        t.par_chunks_mut(n_ao.pow(3))
            .enumerate()
            .for_each(|(s, chunk)| {
                for r in 0..n_ao {
                    for q in 0..n_ao {
                        for p in 0..n_ao {
                            chunk[p + n_ao * (q + n_ao * r)] = eri.get(p, q, r, s);
                        }
                    }
                }
            });
        // Each step transforms the leading (fastest) index and rotates it to the back:
        // with T viewed as an (n0 × rest) column-major matrix, the result is Tᵀ C.
        let mut dims = [n_ao; 4];
        for _ in 0..4 {
            let rest = dims[1] * dims[2] * dims[3];
            let view = MatRef::from_column_major_slice(&t, dims[0], rest);
            let prod: Mat<f64> = view.transpose() * c;
            let mut next = Vec::with_capacity(rest * m);
            for j in 0..m {
                next.extend_from_slice(prod.col_as_slice(j));
            }
            t = next;
            dims = [dims[1], dims[2], dims[3], m];
        }
        Ok(Self { n: m, data: t })
    }

    #[inline]
    pub fn get(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n;
        self.data[p + n * (q + n * (r + n * s))]
    }
}

/// Which spin symmetry of orbital rotation to build the Hessian for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Same rotation for α and β electrons: stays within RHF.
    Singlet,
    /// Opposite rotations for α and β: breaks RHF towards UHF.
    Triplet,
}

/// The orbital Hessian of a converged RHF solution, in the basis of (virtual a,
/// occupied i) pairs with compound index `a * n_occ + i`.
pub struct OrbitalHessian {
    pub matrix: Mat<f64>,
    pub n_occ: usize,
    pub n_vir: usize,
    /// Occupied and virtual MO coefficients (AO × MO).
    pub c_occ: Mat<f64>,
    pub c_vir: Mat<f64>,
}

impl OrbitalHessian {
    pub fn new(rhf: &Rhf, result: &RhfResult, spin: Spin) -> Result<Self> {
        let c = &result.coefficients;
        let n_occ = result.n_occupied;
        let n_mo = c.ncols();
        if n_mo <= n_occ {
            bail!("no virtual orbitals: the orbital Hessian is empty");
        }
        let mo = MoEri::new(&rhf.integrals.eri, c)?;
        Self::from_mo_eri(&mo, result, spin)
    }

    /// Build the orbital Hessian from a precomputed MO-basis ERI tensor.
    pub fn from_mo_eri(mo: &MoEri, result: &RhfResult, spin: Spin) -> Result<Self> {
        let c = &result.coefficients;
        let n_occ = result.n_occupied;
        let n_mo = c.ncols();
        let n_vir = n_mo - n_occ;
        if n_vir == 0 {
            bail!("no virtual orbitals: the orbital Hessian is empty");
        }
        let matrix = Self::build_matrix(mo, result, spin);
        Ok(Self {
            matrix,
            n_occ,
            n_vir,
            c_occ: c.subcols(0, n_occ).to_owned(),
            c_vir: c.subcols(n_occ, n_vir).to_owned(),
        })
    }

    fn build_matrix(mo: &MoEri, result: &RhfResult, spin: Spin) -> Mat<f64> {
        let n_occ = result.n_occupied;
        let n_vir = result.coefficients.ncols() - n_occ;
        let eps = &result.orbital_energies;
        let dim = n_occ * n_vir;
        let coulomb = if spin == Spin::Singlet { 4.0 } else { 0.0 };
        let mut matrix = Mat::<f64>::zeros(dim, dim);
        for va in 0..n_vir {
            let a = va + n_occ;
            for i in 0..n_occ {
                let x = va * n_occ + i;
                for vb in 0..=va {
                    let b = vb + n_occ;
                    let j_end = if vb == va { i + 1 } else { n_occ };
                    for j in 0..j_end {
                        let y = vb * n_occ + j;
                        let mut v =
                            coulomb * mo.get(a, i, b, j) - mo.get(a, b, i, j) - mo.get(a, j, i, b);
                        if x == y {
                            v += eps[a] - eps[i];
                        }
                        matrix[(x, y)] = v;
                        matrix[(y, x)] = v;
                    }
                }
            }
        }
        matrix
    }

    /// Eigenvalues, ascending. A negative one means the SCF solution is a saddle point
    /// in orbital space: a lower-energy determinant exists nearby.
    pub fn eigenvalues(&self) -> Vec<f64> {
        sym_eigenvalues(&self.matrix)
    }

    /// v_ai = (C_vᵀ V C_o)_ai for a one-electron operator V, as a column.
    pub fn project(&self, v: &Mat<f64>) -> Vec<f64> {
        let block: Mat<f64> = self.c_vir.transpose() * v * &self.c_occ;
        (0..self.n_vir * self.n_occ)
            .map(|x| block[(x / self.n_occ, x % self.n_occ)])
            .collect()
    }

    /// First-order density P¹ = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ) from rotation amplitudes U.
    pub fn density_from_rotation(&self, u: &[f64]) -> Mat<f64> {
        let um = Mat::from_fn(self.n_vir, self.n_occ, |a, i| u[a * self.n_occ + i]);
        let half: Mat<f64> = &self.c_vir * &um * self.c_occ.transpose();
        2.0 * (&half + half.transpose())
    }
}

/// The second-order model of a molecule's energy in a field of point charges placed
/// on a fixed set of points. See the module documentation.
#[derive(Debug, Clone)]
pub struct ChargeResponse {
    pub points: Vec<[f64; 3]>,
    /// φ_k, the electrostatic potential (hartree per unit charge) at each point.
    pub potential: Vec<f64>,
    /// Π_kl = ∂²E/∂q_k∂q_l (hartree per unit charge²), symmetric negative semidefinite.
    pub polarization: Mat<f64>,
    /// Lowest eigenvalue of the singlet orbital Hessian (must be > 0 for CPHF to apply).
    pub lowest_orbital_hessian_eigenvalue: f64,
}

impl ChargeResponse {
    /// E(q) − E₀ to second order, without the charge–charge interaction (which is the
    /// same for every molecular state and cancels in reaction energies and barriers).
    pub fn energy_change(&self, charges: &[f64]) -> f64 {
        let mut e = 0.0;
        for (k, &qk) in charges.iter().enumerate() {
            if qk == 0.0 {
                continue;
            }
            e += qk * self.potential[k];
            for (l, &ql) in charges.iter().enumerate() {
                e += 0.5 * qk * ql * self.polarization[(k, l)];
            }
        }
        e
    }
}

/// ⟨μ| −1/|r − r_k| |ν⟩: the potential-energy matrix of a unit positive charge at each point.
pub fn unit_charge_matrices(rhf: &Rhf, points: &[[f64; 3]]) -> Vec<Mat<f64>> {
    points
        .par_iter()
        .map(|&r| nuclear_matrix(&rhf.basis, &[(1.0, r)]))
        .collect()
}

/// Electrostatic potential of the nuclei and the electrons (density P) at each point,
/// given the unit-charge matrices for those points.
pub fn electrostatic_potential(
    rhf: &Rhf,
    density: &Mat<f64>,
    points: &[[f64; 3]],
    unit_matrices: &[Mat<f64>],
) -> Vec<f64> {
    points
        .iter()
        .zip(unit_matrices)
        .map(|(&r, v)| {
            let nuclear: f64 = rhf
                .molecule
                .atoms
                .iter()
                .map(|a| a.z as f64 / distance(a.position, r))
                .sum();
            nuclear + dot(density, v)
        })
        .collect()
}

/// φ and Π for point charges on `points`, by coupled-perturbed Hartree–Fock.
///
/// `result` must be a converged SCF of `rhf` (with or without its own external charges;
/// the response is then that of the embedded molecule).
pub fn charge_response(
    rhf: &Rhf,
    result: &RhfResult,
    points: &[[f64; 3]],
) -> Result<ChargeResponse> {
    Ok(charge_response_with_densities(rhf, result, points)?.0)
}

/// [`charge_response`] plus the first-order density change ∂P/∂q_k for each point, so that
/// P(q) ≈ P₀ + Σ_k q_k ∂P/∂q_k (a linear-response guess for the embedded SCF).
pub fn charge_response_with_densities(
    rhf: &Rhf,
    result: &RhfResult,
    points: &[[f64; 3]],
) -> Result<(ChargeResponse, Vec<Mat<f64>>)> {
    let hess = OrbitalHessian::new(rhf, result, Spin::Singlet)?;
    let lowest = hess.eigenvalues()[0];
    if lowest <= 0.0 {
        bail!("RHF solution is unstable (lowest orbital Hessian eigenvalue {lowest:.3e})");
    }
    let unit = unit_charge_matrices(rhf, points);
    let potential = electrostatic_potential(rhf, &result.density, points, &unit);

    let dim = hess.n_occ * hess.n_vir;
    let cols: Vec<Vec<f64>> = unit.par_iter().map(|v| hess.project(v)).collect();
    let v = Mat::from_fn(dim, points.len(), |x, k| cols[k][x]);
    let llt = hess
        .matrix
        .llt(Side::Lower)
        .map_err(|e| crate::Error(format!("orbital Hessian Cholesky failed: {e:?}")))?;
    let u = llt.solve(&v); // A⁻¹ v
    let polarization: Mat<f64> = -4.0 * v.transpose() * &u;
    let k = points.len();
    let polarization = Mat::from_fn(k, k, |i, j| {
        0.5 * (polarization[(i, j)] + polarization[(j, i)])
    });
    // U_k = −A⁻¹ v_k.
    let densities: Vec<Mat<f64>> = (0..k)
        .into_par_iter()
        .map(|c| {
            let uk: Vec<f64> = (0..dim).map(|x| -u[(x, c)]).collect();
            hess.density_from_rotation(&uk)
        })
        .collect();
    Ok((
        ChargeResponse {
            points: points.to_vec(),
            potential,
            polarization,
            lowest_orbital_hessian_eigenvalue: lowest,
        },
        densities,
    ))
}

/// Lowest singlet (RHF → RHF) and triplet (RHF → UHF) orbital-Hessian eigenvalues.
pub fn stability(rhf: &Rhf, result: &RhfResult) -> Result<(f64, f64)> {
    let c = &result.coefficients;
    let n_occ = result.n_occupied;
    let n_vir = c.ncols().saturating_sub(n_occ);
    if n_vir == 0 {
        bail!("no virtual orbitals: the orbital Hessian is empty");
    }
    let mo = MoEri::new(&rhf.integrals.eri, c)?;
    let eps = &result.orbital_energies;
    let dim = n_occ * n_vir;
    let mut singlet = Mat::<f64>::zeros(dim, dim);
    let mut triplet = Mat::<f64>::zeros(dim, dim);
    for va in 0..n_vir {
        let a = va + n_occ;
        for i in 0..n_occ {
            let x = va * n_occ + i;
            for vb in 0..=va {
                let b = vb + n_occ;
                let j_end = if vb == va { i + 1 } else { n_occ };
                for j in 0..j_end {
                    let y = vb * n_occ + j;
                    let mut t_val = -mo.get(a, b, i, j) - mo.get(a, j, i, b);
                    if x == y {
                        t_val += eps[a] - eps[i];
                    }
                    let s_val = t_val + 4.0 * mo.get(a, i, b, j);
                    triplet[(x, y)] = t_val;
                    singlet[(x, y)] = s_val;
                }
            }
        }
    }
    let s = sym_eigenvalues(&singlet)[0];
    let t = sym_eigenvalues(&triplet)[0];
    Ok((s, t))
}
