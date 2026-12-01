//! How the initial guess and DIIS affect SCF convergence.
//!
//! SCF is a nonlinear fixed-point iteration P → F(P) → P'. Two things matter:
//! * **Where you start** (the guess) can decide *which* solution you converge to.
//!   SCF solutions are stationary points, not necessarily the global minimum.
//! * **How you step** (plain diagonalisation vs. DIIS extrapolation) decides
//!   how fast you get there, or whether you get there at all.
//!
//! ```text
//! cargo run --release --example 03_scf_convergence
//! ```

use delta_fock::{AngularForm, BasisSet, InitialGuess, Molecule, Rhf, ScfOptions};

fn main() -> delta_fock::Result<()> {
    let cases = [
        ("h2o", "6-31g*"),
        ("nh3", "6-31g"),
        ("n2", "sto-3g"),
        ("co", "sto-3g"),
        ("formaldehyde", "cc-pvdz"),
        ("ethylene", "sto-3g"),
    ];

    println!(
        "Iterations to converge (ΔE < 1e-10, |FPS−SPF| < 1e-8); '—' = not converged in 200.\n"
    );
    println!(
        "{:22} {:>11} {:>11} {:>11} {:>11}   energies found",
        "system", "core", "core+DIIS", "GWH", "GWH+DIIS"
    );
    for (name, basis_name) in cases {
        let mol = Molecule::from_xyz_file(format!("data/molecules/{name}.xyz"))?;
        let basis = BasisSet::new(&mol, basis_name, AngularForm::Spherical)?;
        let rhf = Rhf::new(&mol, &basis)?;

        let mut cells = Vec::new();
        let mut energies: Vec<f64> = Vec::new();
        for guess in [InitialGuess::CoreHamiltonian, InitialGuess::Gwh] {
            for diis in [false, true] {
                let r = rhf.run(&ScfOptions {
                    guess: guess.clone(),
                    diis,
                    max_iterations: 200,
                    ..Default::default()
                })?;
                cells.push(if r.converged {
                    r.iterations.len().to_string()
                } else {
                    "—".into()
                });
                if r.converged && !energies.iter().any(|e| (e - r.energy).abs() < 1e-6) {
                    energies.push(r.energy);
                }
            }
        }
        let found: Vec<String> = energies.iter().map(|e| format!("{e:.6}")).collect();
        println!(
            "{:22} {:>11} {:>11} {:>11} {:>11}   {}",
            format!("{name}/{basis_name}"),
            cells[0],
            cells[1],
            cells[2],
            cells[3],
            found.join(", ")
        );
    }

    println!("\nN₂/STO-3G has two different self-consistent solutions. Let's look at both:\n");
    let mol = Molecule::from_xyz_file("data/molecules/n2.xyz")?;
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical)?;
    let rhf = Rhf::new(&mol, &basis)?;
    for (label, guess) in [
        ("core guess", InitialGuess::CoreHamiltonian),
        ("GWH guess", InitialGuess::Gwh),
    ] {
        let r = rhf.run(&ScfOptions {
            guess,
            ..Default::default()
        })?;
        println!("{label}: E = {:.8} Eh", r.energy);
        println!("  occupied ε: {:.4?}", &r.orbital_energies[..r.n_occupied]);
        println!("  virtual  ε: {:.4?}", &r.orbital_energies[r.n_occupied..]);
    }
    println!(
        "\nBoth are self-consistent (FPS = SPF) and both fill the lowest orbitals of their own Fock matrix,\n\
         yet one is 0.73 Eh higher. Look at the orbital energies: in the low-energy solution the two π\n\
         orbitals are degenerate (−0.5728 twice), as N₂'s cylindrical symmetry requires. The core-guess\n\
         solution has broken that symmetry, and its LUMO even lies below zero.\n\
         Checking for this needs a stability analysis (the orbital Hessian), which is a good next project."
    );

    println!("\nConvergence history for formaldehyde/cc-pVDZ (GWH guess):");
    let mol = Molecule::from_xyz_file("data/molecules/formaldehyde.xyz")?;
    let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical)?;
    let rhf = Rhf::new(&mol, &basis)?;
    let with = rhf.run(&ScfOptions::default())?;
    let without = rhf.run(&ScfOptions {
        diis: false,
        max_iterations: 60,
        ..Default::default()
    })?;
    println!("{:>5} {:>14} {:>14}", "iter", "|FPS−SPF| DIIS", "plain");
    for i in 0..with.iterations.len().max(without.iterations.len()).min(40) {
        let fmt = |v: Option<&delta_fock::scf::ScfIteration>| {
            v.map(|x| format!("{:.2e}", x.orbital_gradient))
                .unwrap_or_default()
        };
        println!(
            "{:5} {:>14} {:>14}",
            i + 1,
            fmt(with.iterations.get(i)),
            fmt(without.iterations.get(i))
        );
    }
    println!(
        "\nPlain iteration converges linearly (constant ratio per step); DIIS is much faster."
    );
    Ok(())
}
