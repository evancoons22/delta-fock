//! Milestone M5: analytic RHF gradients and geometry optimisation.
mod common;

use delta_fock::gradient::{Gradient, numerical_gradient, rhf_gradient};
use delta_fock::molecule::distance;
use delta_fock::optimize::{OptimizeOptions, optimize_geometry};
use delta_fock::units::BOHR_IN_ANGSTROM;
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};

fn tight() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        gradient_tolerance: 1e-10,
        ..Default::default()
    }
}

fn gradient_of(mol: &Molecule, basis: &BasisSet) -> Gradient {
    let rhf = Rhf::new(mol, basis).unwrap();
    let result = rhf.run(&tight()).unwrap();
    rhf_gradient(&rhf, &result)
}

fn max_diff(a: &Gradient, b: &Gradient) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn gradients_match_pyscf() {
    let refs = common::reference("rhf_gradients.json");
    for case in refs["gradients"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        let ours = gradient_of(&mol, &basis);
        let theirs: Gradient = common::matrix(&case["gradient"])
            .iter()
            .map(|r| [r[0], r[1], r[2]])
            .collect();
        let d = max_diff(&ours, &theirs);
        println!("{label:28} max |Δg| = {d:.1e} hartree/bohr");
        assert!(
            d < 1e-7,
            "{label}: gradient differs from PySCF by {d:.2e}\nours   {ours:?}\nPySCF {theirs:?}"
        );
    }
}

#[test]
fn gradients_match_finite_differences() {
    // A deliberately asymmetric geometry, so that no component vanishes by symmetry.
    let mol = Molecule::from_angstrom(
        &[
            ("O", [0.05, -0.02, 0.11]),
            ("H", [0.0, 0.80, -0.45]),
            ("H", [0.1, -0.74, -0.50]),
        ],
        0,
    )
    .unwrap();
    for (name, form) in [
        ("6-31g*", AngularForm::Cartesian),
        ("cc-pvdz", AngularForm::Spherical),
    ] {
        let basis = BasisSet::new(&mol, name, form).unwrap();
        let analytic = gradient_of(&mol, &basis);
        let numeric = numerical_gradient(&mol, &basis, &tight(), 1e-4).unwrap();
        let d = max_diff(&analytic, &numeric);
        println!("{name}: max |analytic − numerical| = {d:.1e}");
        assert!(d < 1e-6, "{name}: {d:.2e}");
    }
}

/// Moving or rotating the whole molecule cannot change the energy, so the
/// total force and the total torque must both vanish.
#[test]
fn net_force_and_torque_vanish() {
    let mol = Molecule::from_angstrom(
        &[
            ("C", [0.03, 0.0, 0.0]),
            ("O", [0.0, 0.1, 1.22]),
            ("H", [0.0, 0.9, -0.6]),
            ("H", [0.2, -0.95, -0.55]),
        ],
        0,
    )
    .unwrap();
    let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical).unwrap();
    let g = gradient_of(&mol, &basis);
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for (atom, gi) in mol.atoms.iter().zip(&g) {
        let r = atom.position;
        for k in 0..3 {
            force[k] += gi[k];
        }
        torque[0] += r[1] * gi[2] - r[2] * gi[1];
        torque[1] += r[2] * gi[0] - r[0] * gi[2];
        torque[2] += r[0] * gi[1] - r[1] * gi[0];
    }
    println!("net force {force:?}, net torque {torque:?}");
    assert!(force.iter().chain(&torque).all(|x| x.abs() < 1e-9));
}

fn interatomic_distances(mol: &Molecule) -> Vec<f64> {
    let mut d = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        for b in &mol.atoms[..i] {
            d.push(distance(a.position, b.position) * BOHR_IN_ANGSTROM);
        }
    }
    d
}

/// The optimised geometry is compared through all interatomic distances,
/// which do not depend on how the molecule is oriented.
#[test]
fn optimized_geometries_match_pyscf() {
    let refs = common::reference("rhf_gradients.json");
    let opts = OptimizeOptions {
        gradient_tolerance: 3e-6,
        ..Default::default()
    };
    for case in refs["optimized"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        let result = optimize_geometry(&mol, &basis, &ScfOptions::default(), &opts).unwrap();
        assert!(result.converged, "{label}: optimisation did not converge");

        let mut reference = mol.clone();
        for (atom, r) in reference
            .atoms
            .iter_mut()
            .zip(common::matrix(&case["coordinates_bohr"]))
        {
            atom.position = [r[0], r[1], r[2]];
        }
        let worst = interatomic_distances(&result.molecule)
            .iter()
            .zip(interatomic_distances(&reference))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let de = result.energy - case["e_tot"].as_f64().unwrap();
        println!(
            "{label:22} {} steps, max |Δr| = {worst:.1e} Å, ΔE = {de:.1e}",
            result.history.len() - 1
        );
        assert!(worst < 1e-4, "{label}: distances differ by {worst:.2e} Å");
        assert!(de.abs() < 1e-8, "{label}: energy differs by {de:.2e}");
    }
}

/// Start far from the minimum (stretched, opened-up water) and still find it.
#[test]
fn optimizer_recovers_from_a_distorted_start() {
    let reference = common::molecule("h2o");
    let basis_ref = BasisSet::new(&reference, "sto-3g", AngularForm::Spherical).unwrap();
    let opts = OptimizeOptions::default();
    let from_reference =
        optimize_geometry(&reference, &basis_ref, &ScfOptions::default(), &opts).unwrap();

    let distorted = Molecule::from_angstrom(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.15, 0.3]),
            ("H", [0.0, -1.15, 0.3]),
        ],
        0,
    )
    .unwrap();
    let basis = BasisSet::new(&distorted, "sto-3g", AngularForm::Spherical).unwrap();
    let result = optimize_geometry(&distorted, &basis, &ScfOptions::default(), &opts).unwrap();
    assert!(result.converged);
    assert!((result.energy - from_reference.energy).abs() < 1e-8);
    // The energy must go down monotonically.
    assert!(
        result
            .history
            .windows(2)
            .all(|w| w[1].energy <= w[0].energy + 1e-10)
    );
}

/// A good starting inverse Hessian (here: finite differences of the analytic gradient
/// at the start geometry) must cut the number of energy+gradient evaluations. This is
/// the hook a learned potential uses to hand its curvature to BFGS.
#[test]
fn seeded_inverse_hessian_saves_evaluations() {
    let mol = common::molecule("h2o");
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical).unwrap();
    let scf = ScfOptions::default();
    let plain = optimize_geometry(&mol, &basis, &scf, &OptimizeOptions::default()).unwrap();
    assert!(plain.evaluations >= plain.history.len());

    // Hessian by central differences. Its six translation/rotation modes have zero
    // curvature, so invert it mode by mode and give those the default force constant.
    let n = 3 * mol.atoms.len();
    let h = 1e-3;
    let grad_at = |i: usize, d: f64| {
        let mut m = mol.clone();
        m.atoms[i / 3].position[i % 3] += d;
        let p = delta_fock::optimize::single_point(&m, &basis, &scf, None).unwrap();
        p.gradient.iter().flatten().copied().collect::<Vec<f64>>()
    };
    let mut hess = faer::Mat::<f64>::zeros(n, n);
    for i in 0..n {
        let (gp, gm) = (grad_at(i, h), grad_at(i, -h));
        for j in 0..n {
            hess[(j, i)] = (gp[j] - gm[j]) / (2.0 * h);
        }
    }
    let sym = faer::Mat::from_fn(n, n, |i, j| 0.5 * (hess[(i, j)] + hess[(j, i)]));
    let (lambda, v) = delta_fock::linalg::sym_eigen(&sym);
    let mut hinv = vec![0.0; n * n];
    for (k, &l) in lambda.iter().enumerate() {
        let l = if l < 0.02 { 0.5 } else { l };
        for i in 0..n {
            for j in 0..n {
                hinv[i * n + j] += v[(i, k)] * v[(j, k)] / l;
            }
        }
    }

    let seeded = optimize_geometry(
        &mol,
        &basis,
        &scf,
        &OptimizeOptions {
            initial_inverse_hessian: Some(hinv),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(seeded.converged);
    assert!((seeded.energy - plain.energy).abs() < 1e-8);
    assert!(
        seeded.evaluations < plain.evaluations,
        "seeded {} vs plain {}",
        seeded.evaluations,
        plain.evaluations
    );
}
