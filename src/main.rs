//! Command-line RHF driver.
//!
//! ```text
//! cargo run --release -- data/molecules/h2o.xyz cc-pvdz
//! cargo run --release -- data/molecules/h2o.xyz 6-31g* --cartesian
//! ```

use std::process::ExitCode;

use chem_rs::basis::builtin_basis_names;
use chem_rs::molecule::element_symbol;
use chem_rs::scf::mulliken_charges;
use chem_rs::units::{BOHR_IN_ANGSTROM, HARTREE_TO_EV};
use chem_rs::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if positional.len() != 2 {
        eprintln!("usage: chem-rs <molecule.xyz> <basis> [--cartesian]");
        eprintln!("built-in basis sets: {}", builtin_basis_names().join(", "));
        return ExitCode::FAILURE;
    }
    let form = if args.iter().any(|a| a == "--cartesian") {
        AngularForm::Cartesian
    } else {
        AngularForm::Spherical
    };
    match run(positional[0], positional[1], form) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(path: &str, basis_name: &str, form: AngularForm) -> chem_rs::Result<()> {
    let mol = Molecule::from_xyz_file(path)?;
    let basis = BasisSet::new(&mol, basis_name, form)?;

    println!("Geometry (Å):");
    for a in &mol.atoms {
        let r = a.position.map(|x| x * BOHR_IN_ANGSTROM);
        println!(
            "  {:2} {:12.6} {:12.6} {:12.6}",
            element_symbol(a.z),
            r[0],
            r[1],
            r[2]
        );
    }
    println!(
        "charge {}, {} electrons, basis {} ({:?}): {} shells, {} functions\n",
        mol.charge,
        mol.n_electrons(),
        basis.name,
        form,
        basis.shells.len(),
        basis.n_basis
    );

    let rhf = Rhf::new(&mol, &basis)?;
    let (t1, t2) = rhf.integrals.timings;
    println!(
        "integrals: one-electron {:.3} s, two-electron {:.3} s ({} unique ERIs)\n",
        t1,
        t2,
        rhf.integrals.eri.n_unique()
    );

    let r = rhf.run(&ScfOptions {
        verbose: true,
        ..Default::default()
    })?;
    println!();
    if !r.converged {
        println!("WARNING: SCF did not converge");
    }
    println!("SCF time            {:.3} s", r.scf_seconds);
    println!("nuclear repulsion   {:20.12} Eh", r.nuclear_repulsion);
    println!("electronic energy   {:20.12} Eh", r.electronic_energy);
    println!("total RHF energy    {:20.12} Eh", r.energy);

    println!("\norbital energies (Eh / eV):");
    for (i, e) in r.orbital_energies.iter().enumerate() {
        let tag = if i < r.n_occupied { "occ" } else { "vir" };
        println!("  {:3} {tag} {:14.6} {:12.4}", i + 1, e, e * HARTREE_TO_EV);
    }
    let (homo, lumo) = r.homo_lumo();
    println!(
        "\nKoopmans ionisation energy −ε_HOMO = {:.3} eV",
        -homo * HARTREE_TO_EV
    );
    if let Some(l) = lumo {
        println!("HOMO–LUMO gap = {:.3} eV", (l - homo) * HARTREE_TO_EV);
    }

    println!("\nMulliken charges:");
    for (a, q) in mol.atoms.iter().zip(mulliken_charges(
        &mol,
        &basis,
        &r.density,
        &rhf.integrals.overlap,
    )) {
        println!("  {:2} {:+.4}", element_symbol(a.z), q);
    }
    Ok(())
}
