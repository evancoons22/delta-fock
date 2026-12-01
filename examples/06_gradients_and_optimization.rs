//! Forces on nuclei and geometry optimisation (milestone M5).
//!
//! 1. Break the water gradient into its physical contributions.
//! 2. Check it against finite differences, and compare the cost of both.
//! 3. Optimise water and formaldehyde from distorted starting geometries.
//!
//! ```text
//! cargo run --release --example 06_gradients_and_optimization
//! ```

use std::time::Instant;

use delta_fock::gradient::{Gradient, numerical_gradient, rhf_gradient_terms};
use delta_fock::molecule::{Molecule, distance, element_symbol};
use delta_fock::optimize::{OptimizeOptions, optimize_geometry};
use delta_fock::units::BOHR_IN_ANGSTROM;
use delta_fock::{AngularForm, BasisSet, Rhf, ScfOptions};

fn print_gradient(name: &str, mol: &Molecule, g: &Gradient) {
    println!("  {name}");
    for (atom, gi) in mol.atoms.iter().zip(g) {
        println!(
            "    {:2} {:13.8} {:13.8} {:13.8}",
            element_symbol(atom.z),
            gi[0],
            gi[1],
            gi[2]
        );
    }
}

/// Angle a–b–c in degrees.
fn angle(mol: &Molecule, a: usize, b: usize, c: usize) -> f64 {
    let (pa, pb, pc) = (
        mol.atoms[a].position,
        mol.atoms[b].position,
        mol.atoms[c].position,
    );
    let u = [0, 1, 2].map(|k| pa[k] - pb[k]);
    let v = [0, 1, 2].map(|k| pc[k] - pb[k]);
    let dot: f64 = (0..3).map(|k| u[k] * v[k]).sum();
    (dot / (distance(pa, pb) * distance(pc, pb)))
        .acos()
        .to_degrees()
}

fn bond(mol: &Molecule, a: usize, b: usize) -> f64 {
    distance(mol.atoms[a].position, mol.atoms[b].position) * BOHR_IN_ANGSTROM
}

fn main() -> delta_fock::Result<()> {
    // ---------------------------------------------------------------- 1. terms
    let mol = Molecule::from_xyz_file("data/molecules/h2o.xyz")?;
    let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical)?;
    let rhf = Rhf::new(&mol, &basis)?;
    let scf = ScfOptions {
        energy_tolerance: 1e-12,
        gradient_tolerance: 1e-10,
        ..Default::default()
    };
    let result = rhf.run(&scf)?;

    let t = Instant::now();
    let terms = rhf_gradient_terms(&rhf, &result);
    let t_analytic = t.elapsed().as_secs_f64();
    let total = terms.total();

    println!("== 1. Water/cc-pVDZ gradient dE/dR (hartree/bohr), term by term ==\n");
    print_gradient(
        "nuclear repulsion  ∂E_nn/∂R",
        &mol,
        &terms.nuclear_repulsion,
    );
    print_gradient(
        "core Hamiltonian   Σ P ∂H/∂R",
        &mol,
        &terms.core_hamiltonian,
    );
    print_gradient(
        "two-electron       ½ Σ Γ ∂(μν|λσ)/∂R",
        &mol,
        &terms.two_electron,
    );
    print_gradient("overlap (Pulay)    −Σ W ∂S/∂R", &mol, &terms.overlap);
    print_gradient("TOTAL", &mol, &total);
    println!(
        "\n  The individual terms are ~1–10 hartree/bohr and cancel to ~0.01: the molecule is\n  \
         close to, but not at, the RHF/cc-pVDZ minimum. Gradients need very accurate terms!\n  \
         Water lies in the yz plane, so every x component is zero by symmetry.\n"
    );

    // ---------------------------------------------------- 2. finite differences
    println!("== 2. Analytic vs. finite-difference gradient ==\n");
    let t = Instant::now();
    let numeric = numerical_gradient(&mol, &basis, &scf, 1e-4)?;
    let t_numeric = t.elapsed().as_secs_f64();
    let diff = total
        .iter()
        .flatten()
        .zip(numeric.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("  max |analytic − numerical| = {diff:.1e} hartree/bohr");
    println!(
        "  analytic: {t_analytic:.3} s;  numerical (18 extra SCF runs): {t_numeric:.3} s, {:.0}× slower",
        t_numeric / t_analytic
    );
    let (t1e, t2e) = rhf.integrals.timings;
    println!(
        "  one SCF energy (integrals + iterations): {:.3} s, so the analytic gradient costs {:.0}× an energy here.",
        t1e + t2e + result.scf_seconds,
        t_analytic / (t1e + t2e + result.scf_seconds)
    );
    println!(
        "  That ratio stays roughly constant with molecule size, while finite differences need"
    );
    println!(
        "  6 × N_atoms energies, so the analytic advantage grows with N. (The ERI-derivative loop has"
    );
    println!(
        "  no screening or permutational symmetry yet; making it cheaper is a good optimisation exercise.)\n"
    );

    // --------------------------------------------------------- 3. optimisation
    println!("== 3. Geometry optimisation (BFGS) ==\n");
    let distorted = Molecule::from_angstrom(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.10, 0.25]),
            ("H", [0.0, -1.05, 0.35]),
        ],
        0,
    )?;
    println!(
        "water start: r(OH) = {:.4} / {:.4} Å, angle = {:.2}°",
        bond(&distorted, 0, 1),
        bond(&distorted, 0, 2),
        angle(&distorted, 1, 0, 2)
    );
    let opts = OptimizeOptions {
        verbose: true,
        ..Default::default()
    };
    for name in ["sto-3g", "cc-pvdz"] {
        println!("\n  {name}:");
        let basis = BasisSet::new(&distorted, name, AngularForm::Spherical)?;
        let t = Instant::now();
        let r = optimize_geometry(&distorted, &basis, &ScfOptions::default(), &opts)?;
        println!(
            "  → r(OH) = {:.4} Å, angle = {:.2}°, E = {:.10} Eh  ({} steps, {:.2} s)",
            bond(&r.molecule, 0, 1),
            angle(&r.molecule, 1, 0, 2),
            r.energy,
            r.history.len() - 1,
            t.elapsed().as_secs_f64()
        );
    }
    println!("  experiment: r(OH) = 0.9578 Å, angle = 104.48°");
    println!(
        "  RHF bonds come out systematically too short (by ~0.01–0.02 Å) because a single determinant\n  \
         lacks electron correlation; adding correlation (MP2, DFT, ...) lengthens them.\n"
    );

    let formaldehyde = Molecule::from_angstrom(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 1.30]),
            ("H", [0.0, 1.0, -0.5]),
            ("H", [0.0, -0.9, -0.7]),
        ],
        0,
    )?;
    println!("formaldehyde/6-31G* from a distorted start:");
    let basis = BasisSet::new(&formaldehyde, "6-31g*", AngularForm::Cartesian)?;
    let r = optimize_geometry(&formaldehyde, &basis, &ScfOptions::default(), &opts)?;
    println!(
        "  → r(CO) = {:.4} Å, r(CH) = {:.4} Å, angle HCH = {:.2}°",
        bond(&r.molecule, 0, 1),
        bond(&r.molecule, 0, 2),
        angle(&r.molecule, 2, 0, 3)
    );
    println!("  experiment: r(CO) = 1.205 Å, r(CH) = 1.111 Å, angle HCH = 116.1°");
    println!(
        "\n  Each geometry's SCF starts from the previous density, which trims the iteration count"
    );
    println!("  (e.g. 14 → 7 for water) but far less than you might hope at tight convergence.");
    println!(
        "  Reusing electronic structure between nearby geometries more cleverly is the research"
    );
    println!("  direction in docs/DESIGN.md §8.");
    Ok(())
}
