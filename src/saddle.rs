//! Transition-state search: partitioned rational-function optimisation (P-RFO).
//!
//! A transition state is a first-order saddle point: the gradient vanishes and the
//! Hessian has exactly one negative eigenvalue (internal coordinates only). P-RFO
//! (Baker, J. Comput. Chem. 7, 385 (1986)) works in the Hessian eigenbasis
//! H v_i = b_i v_i with gradient components F_i = v_iᵀ g. It *maximises* along one chosen
//! mode k and *minimises* along all the others:
//!
//! ```text
//! along k:      λ_p = ½ b_k + ½ √(b_k² + 4F_k²),        s_k = −F_k / (b_k − λ_p)
//! other modes:  λ_n = lowest root of λ = Σ_{i≠k} F_i² / (λ − b_i),  s_i = −F_i / (b_i − λ_n)
//! ```
//!
//! λ_p > b_k and λ_n < min(b_i, 0) guarantee uphill motion along k and downhill motion
//! along the rest, whatever the signs of the eigenvalues. Steps are scaled to a trust
//! radius that adapts to how well the quadratic model predicted the energy change. The
//! Hessian starts exact (finite differences of gradients) and is updated with
//! Bofill's formula, which, unlike BFGS, does not force it positive definite.
//!
//! Rigid-body motion is always projected out (see [`crate::hessian`]), which makes the
//! same routine work for a molecule held in a field of external charges.

use faer::Mat;

use crate::basis::BasisSet;
use crate::gradient::{Gradient, max_component};
use crate::hessian::{
    add_restraint, align_to, harmonic_frequencies, internal_projector,
    numerical_hessian_with_guess, project_gradient,
};
use crate::linalg::sym_eigen;
use crate::molecule::Molecule;
use crate::optimize::{SinglePoint, single_point_embedded};
use crate::scf::ScfOptions;
use crate::{Result, bail};

#[derive(Debug, Clone)]
pub struct SaddleOptions {
    pub max_steps: usize,
    /// Converged when the largest internal gradient component is below this.
    pub gradient_tolerance: f64,
    /// Initial, largest and smallest step norm (bohr).
    pub trust_radius: f64,
    pub max_trust: f64,
    pub min_trust: f64,
    /// Finite-difference step for exact Hessians (bohr).
    pub hessian_step: f64,
    /// Recompute the exact Hessian every this many steps (0: only at the start).
    pub recompute_hessian_every: usize,
    /// Compute the exact Hessian at the end and report frequencies.
    pub final_hessian: bool,
    pub external_charges: Vec<(f64, [f64; 3])>,
    /// Displacement vector (3N) of the mode to climb along; the Hessian mode that
    /// overlaps most with it is followed. `None`: the lowest mode.
    pub follow: Option<Vec<f64>>,
    /// Harmonic restraint κ towards the starting geometry (as in `OptimizeOptions`).
    pub restraint: f64,
    pub verbose: bool,
}

impl Default for SaddleOptions {
    fn default() -> Self {
        Self {
            max_steps: 60,
            gradient_tolerance: 1e-5,
            trust_radius: 0.1,
            max_trust: 0.3,
            min_trust: 0.005,
            hessian_step: 1e-3,
            recompute_hessian_every: 0,
            final_hessian: true,
            external_charges: Vec::new(),
            follow: None,
            restraint: 0.0,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SaddleResult {
    pub converged: bool,
    pub molecule: Molecule,
    pub energy: f64,
    /// Internal (rigid-body-projected) gradient at the final geometry.
    pub gradient: Gradient,
    /// Final Hessian (exact if `final_hessian`, else the updated model), 3N × 3N.
    pub hessian: Mat<f64>,
    /// Harmonic frequencies (cm⁻¹, imaginary as negative) when the exact Hessian was computed.
    pub frequencies: Vec<f64>,
    /// Normal mode of the imaginary frequency (Cartesian), when available.
    pub reaction_mode: Option<Vec<f64>>,
    pub steps: usize,
    /// Gradient evaluations, including the 6N per exact Hessian.
    pub evaluations: usize,
    pub density: faer::Mat<f64>,
}

fn flat(g: &Gradient) -> Vec<f64> {
    g.iter().flatten().copied().collect()
}

fn displaced(mol: &Molecule, dx: &[f64]) -> Molecule {
    let mut m = mol.clone();
    for (i, atom) in m.atoms.iter_mut().enumerate() {
        for k in 0..3 {
            atom.position[k] += dx[3 * i + k];
        }
    }
    m
}

fn dotv(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Lowest root of λ = Σ F_i² / (λ − b_i) (it lies below min(b_i, 0)).
fn lowest_secular_root(b: &[f64], f: &[f64]) -> f64 {
    if b.is_empty() {
        return 0.0;
    }
    let bmin = b.iter().copied().fold(f64::INFINITY, f64::min).min(0.0);
    let func = |l: f64| {
        l - b
            .iter()
            .zip(f)
            .map(|(bi, fi)| fi * fi / (l - bi))
            .sum::<f64>()
    };
    let mut hi = bmin - 1e-12;
    let mut lo = bmin - 1.0;
    while func(lo) > 0.0 {
        lo = bmin - 2.0 * (bmin - lo);
    }
    if func(hi) < 0.0 {
        return hi; // F along the lowest mode is ~0: the root sits at the pole.
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if func(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Bofill update of a Hessian from step s and gradient change y.
fn bofill_update(h: &mut Mat<f64>, s: &[f64], y: &[f64]) {
    let n = s.len();
    let hs: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| h[(i, j)] * s[j]).sum())
        .collect();
    let xi: Vec<f64> = (0..n).map(|i| y[i] - hs[i]).collect();
    let xs = dotv(&xi, s);
    let ss = dotv(s, s);
    let xx = dotv(&xi, &xi);
    if ss < 1e-16 || xx < 1e-24 {
        return;
    }
    let phi = if xs.abs() > 1e-14 {
        xs * xs / (xx * ss)
    } else {
        0.0
    };
    for i in 0..n {
        for j in 0..n {
            let ms = if xs.abs() > 1e-14 {
                xi[i] * xi[j] / xs
            } else {
                0.0
            };
            let psb = (xi[i] * s[j] + s[i] * xi[j]) / ss - xs * s[i] * s[j] / (ss * ss);
            h[(i, j)] += phi * ms + (1.0 - phi) * psb;
        }
    }
}

/// Find a first-order saddle point starting from `mol` (a guess near the transition state).
pub fn optimize_saddle(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    opts: &SaddleOptions,
    initial_hessian: Option<Mat<f64>>,
) -> Result<SaddleResult> {
    let n = 3 * mol.atoms.len();
    let charges = &opts.external_charges;
    let evaluate = |m: &Molecule, guess: Option<&faer::Mat<f64>>| -> Result<SinglePoint> {
        let mut sp = single_point_embedded(m, basis, scf, guess, charges)?;
        if opts.restraint > 0.0 {
            add_restraint(
                &sp.mol,
                mol,
                opts.restraint,
                &mut sp.energy,
                &mut sp.gradient,
            );
        }
        sp.gradient = project_gradient(&sp.mol, &sp.gradient);
        Ok(sp)
    };
    let mut current = evaluate(mol, None)?;
    let mut evaluations = 1;
    let mut h = match initial_hessian {
        Some(h) if h.nrows() == n => h,
        Some(_) => bail!("initial Hessian must be 3N × 3N"),
        None => {
            evaluations += 2 * n;
            numerical_hessian_with_guess(
                &current.mol,
                basis,
                scf,
                charges,
                opts.hessian_step,
                Some(&current.density),
            )?
        }
    };
    let mut follow = opts.follow.clone();
    let mut trust = opts.trust_radius;
    let mut steps = 0;
    let mut converged = false;

    for step in 1..=opts.max_steps {
        let g = flat(&current.gradient);
        if max_component(&current.gradient) < opts.gradient_tolerance {
            converged = true;
            break;
        }
        steps = step;
        let p = internal_projector(&current.mol);
        let hp: Mat<f64> = &p * &h * &p;
        let (vals, vecs) = sym_eigen(&hp);
        // Internal modes only: discard eigenvectors in the rigid-body space.
        let modes: Vec<(f64, Vec<f64>)> = (0..n)
            .filter_map(|k| {
                let v: Vec<f64> = (0..n).map(|i| vecs[(i, k)]).collect();
                let pv: f64 = (0..n)
                    .map(|i| (0..n).map(|j| p[(i, j)] * v[j]).sum::<f64>().powi(2))
                    .sum();
                (pv > 0.5).then_some((vals[k], v))
            })
            .collect();
        let k = match &follow {
            Some(f) => (0..modes.len())
                .max_by(|&a, &b| {
                    dotv(&modes[a].1, f)
                        .abs()
                        .total_cmp(&dotv(&modes[b].1, f).abs())
                })
                .unwrap(),
            None => 0,
        };
        let forces: Vec<f64> = modes.iter().map(|(_, v)| dotv(v, &g)).collect();
        let (bk, fk) = (modes[k].0, forces[k]);
        let lp = 0.5 * bk + 0.5 * (bk * bk + 4.0 * fk * fk).sqrt();
        let mut s = vec![0.0; n];
        if (bk - lp).abs() > 1e-14 {
            let c = -fk / (bk - lp);
            s.iter_mut()
                .zip(&modes[k].1)
                .for_each(|(si, vi)| *si += c * vi);
        }
        let (others_b, others_f): (Vec<f64>, Vec<f64>) = (0..modes.len())
            .filter(|&i| i != k)
            .map(|i| (modes[i].0, forces[i]))
            .unzip();
        let ln = lowest_secular_root(&others_b, &others_f);
        for i in (0..modes.len()).filter(|&i| i != k) {
            let denom = modes[i].0 - ln;
            if denom.abs() > 1e-12 {
                let c = -forces[i] / denom;
                s.iter_mut()
                    .zip(&modes[i].1)
                    .for_each(|(si, vi)| *si += c * vi);
            }
        }
        let norm = dotv(&s, &s).sqrt();
        if norm > trust {
            s.iter_mut().for_each(|x| *x *= trust / norm);
        }
        let mut geometry = displaced(&current.mol, &s);
        if !charges.is_empty() {
            // In a field, hold the frame exactly (see `align_to`).
            geometry = align_to(&geometry, mol);
            for (i, (a, b)) in geometry.atoms.iter().zip(&current.mol.atoms).enumerate() {
                for k in 0..3 {
                    s[3 * i + k] = a.position[k] - b.position[k];
                }
            }
        }
        let hs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| hp[(i, j)] * s[j]).sum())
            .collect();
        let predicted = dotv(&g, &s) + 0.5 * dotv(&s, &hs);
        let next = evaluate(&geometry, Some(&current.density))?;
        evaluations += 1;
        let actual = next.energy - current.energy;
        let ratio = if predicted.abs() > 1e-12 {
            actual / predicted
        } else {
            1.0
        };
        let snorm = dotv(&s, &s).sqrt();
        if (0.75..1.33).contains(&ratio) && snorm > 0.9 * trust {
            trust = (2.0 * trust).min(opts.max_trust);
        } else if !(0.25..4.0).contains(&ratio) {
            trust = (0.5 * trust).max(opts.min_trust);
        }
        let y: Vec<f64> = flat(&next.gradient)
            .iter()
            .zip(&g)
            .map(|(a, b)| a - b)
            .collect();
        follow = Some(modes[k].1.clone());
        if opts.verbose {
            println!(
                "  TS step {step:3}  E = {:18.12}  max|g| = {:9.2e}  |s| = {:6.4}  b_k = {:9.2e}  ratio = {:6.2}",
                next.energy,
                max_component(&next.gradient),
                snorm,
                bk,
                ratio
            );
        }
        current = next;
        if opts.recompute_hessian_every > 0 && step % opts.recompute_hessian_every == 0 {
            evaluations += 2 * n;
            h = numerical_hessian_with_guess(
                &current.mol,
                basis,
                scf,
                charges,
                opts.hessian_step,
                Some(&current.density),
            )?;
        } else {
            bofill_update(&mut h, &s, &y);
        }
    }
    if !converged {
        converged = max_component(&current.gradient) < opts.gradient_tolerance;
    }

    let (frequencies, reaction_mode) = if opts.final_hessian {
        evaluations += 2 * n;
        h = numerical_hessian_with_guess(
            &current.mol,
            basis,
            scf,
            charges,
            opts.hessian_step,
            Some(&current.density),
        )?;
        let (f, modes) = harmonic_frequencies(&current.mol, &h);
        let rm = (f.first().copied().unwrap_or(0.0) < 0.0).then(|| modes[0].clone());
        (f, rm)
    } else {
        (Vec::new(), None)
    };
    Ok(SaddleResult {
        converged,
        energy: current.energy,
        gradient: current.gradient,
        molecule: current.mol,
        hessian: h,
        frequencies,
        reaction_mode,
        steps,
        evaluations,
        density: current.density,
    })
}
