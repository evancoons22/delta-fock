//! Command-line RHF driver.
//!
//! ```text
//! cargo run --release -- data/molecules/h2o.xyz cc-pvdz
//! cargo run --release -- data/molecules/h2o.xyz 6-31g* --cartesian
//! cargo run --release -- data/molecules/h2o.xyz cc-pvdz --gradient
//! cargo run --release -- data/molecules/h2o.xyz cc-pvdz --optimize
//! ```

use std::process::ExitCode;

use delta_fock::basis::builtin_basis_names;
use delta_fock::gradient::rhf_gradient;
use delta_fock::molecule::element_symbol;
use delta_fock::optimize::{OptimizeOptions, optimize_geometry};
use delta_fock::scf::mulliken_charges;
use delta_fock::units::{BOHR_IN_ANGSTROM, HARTREE_TO_EV};
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if positional.len() != 2 {
        eprintln!(
            "usage: delta-fock <molecule.xyz> <basis> [--cartesian] [--gradient] [--optimize]"
        );
        eprintln!("built-in basis sets: {}", builtin_basis_names().join(", "));
        return ExitCode::FAILURE;
    }
    let form = if args.iter().any(|a| a == "--cartesian") {
        AngularForm::Cartesian
    } else {
        AngularForm::Spherical
    };
    let flag = |f: &str| args.iter().any(|a| a == f);
    let result = if flag("--optimize") {
        optimize(positional[0], positional[1], form)
    } else {
        run(positional[0], positional[1], form, flag("--gradient"))
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_geometry(mol: &Molecule) {
    for a in &mol.atoms {
        let r = a.position.map(|x| x * BOHR_IN_ANGSTROM);
        println!(
            "  {:2} {:14.8} {:14.8} {:14.8}",
            element_symbol(a.z),
            r[0],
            r[1],
            r[2]
        );
    }
}

fn optimize(path: &str, basis_name: &str, form: AngularForm) -> delta_fock::Result<()> {
    let mol = Molecule::from_xyz_file(path)?;
    let basis = BasisSet::new(&mol, basis_name, form)?;
    println!(
        "Optimising {} atoms with {} ({} functions)\n",
        mol.atoms.len(),
        basis.name,
        basis.n_basis
    );
    let opts = OptimizeOptions {
        verbose: true,
        ..Default::default()
    };
    let r = optimize_geometry(&mol, &basis, &ScfOptions::default(), &opts)?;
    if !r.converged {
        println!("\nWARNING: optimisation did not converge");
    }
    println!(
        "\nfinal RHF energy {:.12} Eh\noptimised geometry (Å), XYZ format:\n",
        r.energy
    );
    println!("{}\ncharge={}", mol.atoms.len(), mol.charge);
    print_geometry(&r.molecule);
    Ok(())
}

fn run(path: &str, basis_name: &str, form: AngularForm, gradient: bool) -> delta_fock::Result<()> {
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

    if gradient {
        println!("\nnuclear gradient dE/dR (hartree/bohr):");
        for (a, g) in mol.atoms.iter().zip(rhf_gradient(&rhf, &r)) {
            println!(
                "  {:2} {:14.8} {:14.8} {:14.8}",
                element_symbol(a.z),
                g[0],
                g[1],
                g[2]
            );
        }
    }
    Ok(())
}
