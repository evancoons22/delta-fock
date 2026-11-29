//! Geometry optimisation: find the nuclear positions where all forces vanish.
//!
//! This uses the **BFGS** quasi-Newton method in Cartesian coordinates. Newton's
//! method would step Δx = −H⁻¹g with the exact Hessian H = ∂²E/∂x². That is
//! expensive, so BFGS instead *learns* an approximate inverse Hessian M from the
//! gradients it has already seen. After a step s = Δx that changed the gradient
//! by y = Δg, it updates
//!
//! ```text
//! M ← (1 − ρ s yᵀ) M (1 − ρ y sᵀ) + ρ s sᵀ,      ρ = 1 / (yᵀs)
//! ```
//!
//! This makes M satisfy the "secant condition" M y = s, i.e. it reproduces the
//! curvature along the last step. Two safeguards keep it robust:
//! * Steps are capped so no atom moves more than `max_step` bohr (a trust radius).
//! * If the energy goes up, the step is halved and retried.
//!
//! Each new geometry starts its SCF from the previous converged density, so
//! later steps converge in only a few iterations.

use crate::basis::BasisSet;
use crate::gradient::{Gradient, max_component, rhf_gradient, rms};
use crate::hessian::{add_restraint, align_to, project_gradient};
use crate::molecule::Molecule;
use crate::scf::{InitialGuess, Rhf, ScfOptions};
use crate::{Result, bail};

#[derive(Debug, Clone)]
pub struct OptimizeOptions {
    pub max_steps: usize,
    /// Converged when the largest gradient component is below this (hartree/bohr).
    pub gradient_tolerance: f64,
    /// Largest displacement of any atom in one step (bohr).
    pub max_step: f64,
    /// The initial Hessian guess is `initial_force_constant` × identity (hartree/bohr²).
    /// Typical bond-stretch force constants are 0.3–0.6.
    pub initial_force_constant: f64,
    /// Optional starting inverse Hessian (row-major 3N × 3N, bohr²/hartree), e.g. from
    /// a cheaper model of the surface. Replaces the scaled identity for the first steps;
    /// if it ever yields an uphill direction the optimiser falls back to the identity.
    pub initial_inverse_hessian: Option<Vec<f64>>,
    /// External point charges `(q, position)` the molecule is embedded in (bohr).
    pub external_charges: Vec<(f64, [f64; 3])>,
    /// Project net force and torque out of every gradient, so the molecule only
    /// relaxes internally (a substrate held in place by a binding pocket). Needed in
    /// an external field, where rigid-body motion is otherwise not free.
    pub freeze_rigid_body: bool,
    /// Harmonic restraint of stiffness κ (hartree/bohr²) on every atom towards the
    /// starting geometry (see [`crate::hessian::add_restraint`]); 0 disables it. The
    /// reported energy includes the restraint energy.
    pub restraint: f64,
    pub verbose: bool,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            max_steps: 100,
            gradient_tolerance: 1e-5,
            max_step: 0.3,
            initial_force_constant: 0.5,
            initial_inverse_hessian: None,
            external_charges: Vec::new(),
            freeze_rigid_body: false,
            restraint: 0.0,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OptimizationStep {
    pub step: usize,
    pub energy: f64,
    pub max_gradient: f64,
    pub rms_gradient: f64,
    /// Largest atomic displacement taken to reach this geometry (bohr).
    pub displacement: f64,
    pub scf_iterations: usize,
}

#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub converged: bool,
    pub molecule: Molecule,
    pub energy: f64,
    pub gradient: Gradient,
    pub history: Vec<OptimizationStep>,
    /// Total energy+gradient evaluations, including rejected line-search trials.
    /// This is the cost that learned optimisers are compared against.
    pub evaluations: usize,
}

/// One converged RHF energy + analytic gradient at a fixed geometry.
#[derive(Debug, Clone)]
pub struct SinglePoint {
    pub mol: Molecule,
    pub energy: f64,
    pub gradient: Gradient,
    pub density: faer::Mat<f64>,
    pub scf_iterations: usize,
}

/// Energy and gradient of `mol`, optionally warm-starting the SCF from `guess`
/// (the density of a nearby geometry). Errors if the SCF does not converge.
pub fn single_point(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    guess: Option<&faer::Mat<f64>>,
) -> Result<SinglePoint> {
    single_point_embedded(mol, basis, scf, guess, &[])
}

/// [`single_point`] for a molecule embedded in external point charges. The gradient is
/// with respect to the molecule's nuclei only (the charges stay fixed).
pub fn single_point_embedded(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    guess: Option<&faer::Mat<f64>>,
    charges: &[(f64, [f64; 3])],
) -> Result<SinglePoint> {
    let rhf = Rhf::with_external_charges(mol, &basis.with_geometry(mol), charges)?;
    let opts = ScfOptions {
        guess: guess.map_or(scf.guess.clone(), |d| InitialGuess::Density(d.clone())),
        ..scf.clone()
    };
    let result = rhf.run(&opts)?;
    if !result.converged {
        bail!("SCF did not converge during geometry optimisation");
    }
    Ok(SinglePoint {
        mol: mol.clone(),
        energy: result.energy,
        gradient: rhf_gradient(&rhf, &result),
        scf_iterations: result.iterations.len(),
        density: result.density,
    })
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

fn max_atom_displacement(dx: &[f64]) -> f64 {
    dx.chunks(3)
        .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
        .fold(0.0, f64::max)
}

/// Minimise the RHF energy of `mol` with respect to all nuclear coordinates.
///
/// `basis` is any basis built for `mol`; it is re-centred on each new geometry.
pub fn optimize_geometry(
    mol: &Molecule,
    basis: &BasisSet,
    scf: &ScfOptions,
    opts: &OptimizeOptions,
) -> Result<OptimizationResult> {
    let n = 3 * mol.atoms.len();
    let flat = |g: &Gradient| g.iter().flatten().copied().collect::<Vec<f64>>();

    // Inverse Hessian approximation, row-major n × n.
    let reset = || {
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0 / opts.initial_force_constant;
        }
        m
    };
    let mut hinv = match &opts.initial_inverse_hessian {
        Some(m) if m.len() == n * n => m.clone(),
        Some(_) => bail!("initial_inverse_hessian must have (3N)² entries"),
        None => reset(),
    };

    let evaluate = |m: &Molecule, guess: Option<&faer::Mat<f64>>| -> Result<SinglePoint> {
        let mut sp = single_point_embedded(m, basis, scf, guess, &opts.external_charges)?;
        if opts.restraint > 0.0 {
            add_restraint(
                &sp.mol,
                mol,
                opts.restraint,
                &mut sp.energy,
                &mut sp.gradient,
            );
        }
        if opts.freeze_rigid_body {
            sp.gradient = project_gradient(&sp.mol, &sp.gradient);
        }
        Ok(sp)
    };
    let mut current = evaluate(mol, None)?;
    let mut evaluations = 1;
    let mut history = vec![OptimizationStep {
        step: 0,
        energy: current.energy,
        max_gradient: max_component(&current.gradient),
        rms_gradient: rms(&current.gradient),
        displacement: 0.0,
        scf_iterations: current.scf_iterations,
    }];
    let report = |s: &OptimizationStep| {
        if opts.verbose {
            println!(
                "  step {:3}  E = {:18.12}  max|g| = {:9.2e}  rms|g| = {:9.2e}  step = {:7.4} bohr  SCF iter = {}",
                s.step, s.energy, s.max_gradient, s.rms_gradient, s.displacement, s.scf_iterations
            );
        }
    };
    report(&history[0]);

    for step in 1..=opts.max_steps {
        if max_component(&current.gradient) < opts.gradient_tolerance {
            return Ok(OptimizationResult {
                converged: true,
                molecule: current.mol,
                energy: current.energy,
                gradient: current.gradient,
                history,
                evaluations,
            });
        }
        let g = flat(&current.gradient);

        // Quasi-Newton step Δx = −M g, capped by the trust radius.
        let mut dx: Vec<f64> = (0..n)
            .map(|i| -(0..n).map(|j| hinv[i * n + j] * g[j]).sum::<f64>())
            .collect();
        // If M has lost positive-definiteness the step may point uphill: fall back to steepest descent.
        if dx.iter().zip(&g).map(|(d, gi)| d * gi).sum::<f64>() >= 0.0 {
            hinv = reset();
            dx = g
                .iter()
                .map(|gi| -gi / opts.initial_force_constant)
                .collect();
        }
        let biggest = max_atom_displacement(&dx);
        if biggest > opts.max_step {
            dx.iter_mut().for_each(|d| *d *= opts.max_step / biggest);
        }

        // Accept the step if the energy does not rise; otherwise backtrack.
        let mut next = None;
        for _ in 0..8 {
            evaluations += 1;
            let mut geometry = displaced(&current.mol, &dx);
            if opts.freeze_rigid_body {
                geometry = align_to(&geometry, mol);
            }
            let trial = evaluate(&geometry, Some(&current.density))?;
            if trial.energy <= current.energy + 1e-10 {
                next = Some(trial);
                break;
            }
            dx.iter_mut().for_each(|d| *d *= 0.5);
        }
        let Some(next) = next else {
            // Close to a minimum, energy changes of ~1e-10 are lost in SCF noise and the
            // line search cannot succeed: stop there (unconverged) rather than fail.
            if max_component(&current.gradient) < 1e-3 {
                return Ok(OptimizationResult {
                    converged: false,
                    molecule: current.mol,
                    energy: current.energy,
                    gradient: current.gradient,
                    history,
                    evaluations,
                });
            }
            bail!("geometry optimisation could not lower the energy at step {step}");
        };
        if opts.freeze_rigid_body {
            // The step actually taken, after re-alignment.
            for (i, (a, b)) in next.mol.atoms.iter().zip(&current.mol.atoms).enumerate() {
                for k in 0..3 {
                    dx[3 * i + k] = a.position[k] - b.position[k];
                }
            }
        }

        // BFGS update of the inverse Hessian.
        let y: Vec<f64> = flat(&next.gradient)
            .iter()
            .zip(&g)
            .map(|(a, b)| a - b)
            .collect();
        let sy: f64 = dx.iter().zip(&y).map(|(s, y)| s * y).sum();
        if sy > 1e-12 {
            let rho = 1.0 / sy;
            // A = 1 − ρ s yᵀ, and M ← A M Aᵀ + ρ s sᵀ.
            let a = |i: usize, j: usize| f64::from(i == j) - rho * dx[i] * y[j];
            let mut am = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    am[i * n + j] = (0..n).map(|k| a(i, k) * hinv[k * n + j]).sum();
                }
            }
            for i in 0..n {
                for j in 0..n {
                    hinv[i * n + j] =
                        (0..n).map(|k| am[i * n + k] * a(j, k)).sum::<f64>() + rho * dx[i] * dx[j];
                }
            }
        }

        current = next;
        history.push(OptimizationStep {
            step,
            energy: current.energy,
            max_gradient: max_component(&current.gradient),
            rms_gradient: rms(&current.gradient),
            displacement: max_atom_displacement(&dx),
            scf_iterations: current.scf_iterations,
        });
        report(history.last().unwrap());
    }

    let converged = max_component(&current.gradient) < opts.gradient_tolerance;
    Ok(OptimizationResult {
        converged,
        molecule: current.mol,
        energy: current.energy,
        gradient: current.gradient,
        history,
        evaluations,
    })
}
