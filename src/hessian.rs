//! Nuclear Hessians, harmonic frequencies, and rigid-body projection.
//!
//! The Hessian ∂²E/∂X∂Y is built by central differences of the analytic gradient,
//!
//! ```text
//! H[:, c] = [g(X + h e_c) − g(X − h e_c)] / 2h
//! ```
//!
//! which costs 6N gradients (run in parallel) and is accurate to O(h²) plus the SCF
//! noise divided by h. Symmetrising removes most of the noise.
//!
//! **Rigid-body motion.** A free molecule's energy does not change under translation
//! or rotation, so its Hessian has 6 (5 if linear) zero modes. In an external field it
//! does change: a molecule surrounded by fixed point charges feels a net force and
//! torque. The theozyme experiments model a substrate held in a binding pocket by
//! *freezing* those modes: gradients and Hessians are projected onto the internal
//! (vibrational) subspace with [`internal_projector`].

use faer::Mat;
use rayon::prelude::*;

use crate::Result;
use crate::basis::BasisSet;
use crate::gradient::Gradient;
use crate::linalg::sym_eigen;
use crate::molecule::Molecule;
use crate::optimize::single_point_embedded;
use crate::scf::ScfOptions;

/// Mass of the most abundant isotope (amu), as PySCF uses for frequencies.
pub fn atomic_mass(z: u32) -> f64 {
    const MASSES: [f64; 11] = [
        0.0,
        1.007_825_032_23,
        4.002_603_254_13,
        7.016_003_436_6,
        9.012_183_065,
        11.009_305_36,
        12.0,
        14.003_074_004_43,
        15.994_914_619_57,
        18.998_403_162_73,
        19.992_440_176_2,
    ];
    MASSES.get(z as usize).copied().unwrap_or(2.0 * z as f64)
}

/// Orthonormal basis (each of length 3N) for translations and infinitesimal rotations
/// about the centre of mass, optionally in mass-weighted coordinates. Has 5 vectors for
/// a linear molecule, 6 otherwise (3 for a single atom).
pub fn rigid_body_basis(mol: &Molecule, mass_weighted: bool) -> Vec<Vec<f64>> {
    let n = mol.atoms.len();
    let w: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| {
            if mass_weighted {
                atomic_mass(a.z).sqrt()
            } else {
                1.0
            }
        })
        .collect();
    let total: f64 = mol.atoms.iter().map(|a| atomic_mass(a.z)).sum();
    let com: [f64; 3] = [0, 1, 2].map(|k| {
        mol.atoms
            .iter()
            .map(|a| atomic_mass(a.z) * a.position[k])
            .sum::<f64>()
            / total
    });
    let mut raw: Vec<Vec<f64>> = Vec::new();
    for k in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for i in 0..n {
            v[3 * i + k] = w[i];
        }
        raw.push(v);
    }
    for axis in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for (i, a) in mol.atoms.iter().enumerate() {
            let r = [0, 1, 2].map(|k| a.position[k] - com[k]);
            // e_axis × r
            let c = match axis {
                0 => [0.0, -r[2], r[1]],
                1 => [r[2], 0.0, -r[0]],
                _ => [-r[1], r[0], 0.0],
            };
            for k in 0..3 {
                v[3 * i + k] = w[i] * c[k];
            }
        }
        raw.push(v);
    }
    // Gram–Schmidt, dropping vectors that are (numerically) dependent.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut v in raw {
        for b in &basis {
            let d: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
            v.iter_mut().zip(b).for_each(|(x, y)| *x -= d * y);
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 {
            v.iter_mut().for_each(|x| *x /= norm);
            basis.push(v);
        }
    }
    basis
}

/// P = 1 − Σ_b b bᵀ over the rigid-body basis: projects onto internal motions.
pub fn internal_projector(mol: &Molecule) -> Mat<f64> {
    let n = 3 * mol.atoms.len();
    let basis = rigid_body_basis(mol, false);
    Mat::from_fn(n, n, |i, j| {
        f64::from(i == j) - basis.iter().map(|b| b[i] * b[j]).sum::<f64>()
    })
}

/// Rigidly rotate and translate `mobile` onto `reference` (same atoms) to minimise the
/// unweighted RMSD, by Horn's quaternion method.
///
/// Projecting rigid-body motion out of a gradient only freezes it to first order: a
/// finite internal step still rotates the molecule slightly, and in a strong field that
/// second-order rotation can cost more energy than the step gains. Re-aligning every
/// trial geometry onto the reference removes it exactly, which turns "rigid body
/// frozen" into a proper constraint (the Eckart frame of the reference).
pub fn align_to(mobile: &Molecule, reference: &Molecule) -> Molecule {
    let n = mobile.atoms.len() as f64;
    let centroid =
        |m: &Molecule| [0, 1, 2].map(|k| m.atoms.iter().map(|a| a.position[k]).sum::<f64>() / n);
    let (ca, cb) = (centroid(mobile), centroid(reference));
    let mut s = [[0.0; 3]; 3];
    for (a, b) in mobile.atoms.iter().zip(&reference.atoms) {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += (a.position[i] - ca[i]) * (b.position[j] - cb[j]);
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let rows = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (vals, vecs) = sym_eigen(&Mat::from_fn(4, 4, |i, j| rows[i][j]));
    // The best quaternion is the eigenvector of the largest eigenvalue. If that eigenvalue
    // is degenerate (a linear reference: spinning about its axis changes nothing), take
    // the optimal rotation closest to no rotation: project the identity quaternion
    // (1, 0, 0, 0) onto the degenerate eigenspace.
    let top = vals[3];
    let tol = 1e-6 * (top.abs() + 1e-12);
    let mut q = [0.0; 4];
    for k in (0..4).filter(|&k| top - vals[k] <= tol) {
        let w = vecs[(0, k)];
        for (i, qi) in q.iter_mut().enumerate() {
            *qi += w * vecs[(i, k)];
        }
    }
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm < 1e-8 {
        q = [0, 1, 2, 3].map(|i| vecs[(i, 3)]);
    } else {
        q.iter_mut().for_each(|x| *x /= norm);
    }
    let [q0, q1, q2, q3] = q;
    let r = [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ];
    let mut out = mobile.clone();
    for a in out.atoms.iter_mut() {
        let d = [0, 1, 2].map(|k| a.position[k] - ca[k]);
        a.position = [0, 1, 2].map(|i| cb[i] + (0..3).map(|j| r[i][j] * d[j]).sum::<f64>());
    }
    out
}

/// Add a harmonic position restraint ½κ Σ_i |r_i − r_i⁰|² to an energy and gradient.
///
/// This models a binding pocket that holds the substrate near a reference geometry: it
/// bounds the response of very soft modes (an NH₂ wag, a loose ion–dipole complex) to a
/// strong field, which a free molecule would follow far outside the harmonic regime.
pub fn add_restraint(
    mol: &Molecule,
    reference: &Molecule,
    kappa: f64,
    energy: &mut f64,
    g: &mut Gradient,
) {
    for ((a, b), gi) in mol.atoms.iter().zip(&reference.atoms).zip(g.iter_mut()) {
        for (k, gik) in gi.iter_mut().enumerate() {
            let d = a.position[k] - b.position[k];
            *energy += 0.5 * kappa * d * d;
            *gik += kappa * d;
        }
    }
}

/// Remove the rigid-body (net force and torque) components of a gradient.
pub fn project_gradient(mol: &Molecule, g: &Gradient) -> Gradient {
    let mut flat: Vec<f64> = g.iter().flatten().copied().collect();
    for b in rigid_body_basis(mol, false) {
        let d: f64 = flat.iter().zip(&b).map(|(x, y)| x * y).sum();
        flat.iter_mut().zip(&b).for_each(|(x, y)| *x -= d * y);
    }
    flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// Cartesian Hessian (3N × 3N, hartree/bohr²) by central differences of analytic
/// gradients, for the molecule embedded in `charges` (may be empty).
pub fn numerical_hessian(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    charges: &[(f64, [f64; 3])],
    step: f64,
) -> Result<Mat<f64>> {
    numerical_hessian_with_guess(mol, basis, scf, charges, step, None)
}

/// Like [`numerical_hessian`], reusing a converged reference density `guess_density`
/// when the caller already ran SCF at `mol` (avoiding a redundant cold reference SCF).
pub fn numerical_hessian_with_guess(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    charges: &[(f64, [f64; 3])],
    step: f64,
    guess_density: Option<&Mat<f64>>,
) -> Result<Mat<f64>> {
    let n = 3 * mol.atoms.len();
    let owned_reference;
    let ref_density = match guess_density {
        Some(d) => d,
        None => {
            owned_reference = single_point_embedded(mol, basis, scf, None, charges)?;
            &owned_reference.density
        }
    };
    let tight = ScfOptions {
        energy_tolerance: scf.energy_tolerance.min(1e-11),
        gradient_tolerance: scf.gradient_tolerance.min(1e-9),
        ..scf.clone()
    };
    let columns: Vec<Result<Vec<f64>>> = (0..n)
        .into_par_iter()
        .map(|c| {
            let mut g = [vec![], vec![]];
            for (gs, sign) in g.iter_mut().zip([1.0, -1.0]) {
                let mut m = mol.clone();
                m.atoms[c / 3].position[c % 3] += sign * step;
                let sp = single_point_embedded(&m, basis, &tight, Some(ref_density), charges)?;
                *gs = sp.gradient.iter().flatten().copied().collect();
            }
            Ok((0..n).map(|r| (g[0][r] - g[1][r]) / (2.0 * step)).collect())
        })
        .collect();
    let mut h = Mat::<f64>::zeros(n, n);
    for (c, col) in columns.into_iter().enumerate() {
        let col = col?;
        for r in 0..n {
            h[(r, c)] = col[r];
        }
    }
    Ok(Mat::from_fn(n, n, |i, j| 0.5 * (h[(i, j)] + h[(j, i)])))
}

/// Conversion from √(hartree / (bohr² · amu)) to cm⁻¹: 1 Eh = 219474.63 cm⁻¹ and
/// 1 amu = 1822.888486 electron masses.
const FREQ_AU_TO_CM: f64 = 5_140.487_143;

/// Harmonic vibrational frequencies (cm⁻¹, ascending; imaginary ones reported as
/// negative numbers) and the matching Cartesian normal-mode displacement vectors.
/// Translations and rotations are projected out in mass-weighted coordinates.
pub fn harmonic_frequencies(mol: &Molecule, hessian: &Mat<f64>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = 3 * mol.atoms.len();
    let inv_sqrt_m: Vec<f64> = (0..n)
        .map(|i| 1.0 / atomic_mass(mol.atoms[i / 3].z).sqrt())
        .collect();
    let rb = rigid_body_basis(mol, true);
    let p = Mat::from_fn(n, n, |i, j| {
        f64::from(i == j) - rb.iter().map(|b| b[i] * b[j]).sum::<f64>()
    });
    let hm = Mat::from_fn(n, n, |i, j| hessian[(i, j)] * inv_sqrt_m[i] * inv_sqrt_m[j]);
    let hp: Mat<f64> = &p * &hm * &p;
    let (vals, vecs) = sym_eigen(&hp);
    // Drop the eigenvectors that live in the rigid-body space.
    let mut modes: Vec<(f64, Vec<f64>)> = (0..n)
        .filter_map(|k| {
            let v: Vec<f64> = (0..n).map(|i| vecs[(i, k)]).collect();
            let rigid: f64 = rb
                .iter()
                .map(|b| b.iter().zip(&v).map(|(x, y)| x * y).sum::<f64>().powi(2))
                .sum();
            if rigid > 0.5 {
                return None;
            }
            let freq = vals[k].signum() * vals[k].abs().sqrt() * FREQ_AU_TO_CM;
            let cart: Vec<f64> = v.iter().zip(&inv_sqrt_m).map(|(x, w)| x * w).collect();
            Some((freq, cart))
        })
        .collect();
    modes.sort_by(|a, b| a.0.total_cmp(&b.0));
    modes.into_iter().unzip()
}
