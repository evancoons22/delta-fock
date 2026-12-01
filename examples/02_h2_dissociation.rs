//! The H₂ potential energy curve, and why restricted Hartree–Fock fails to dissociate it.
//!
//! RHF forces both electrons into the same spatial orbital σ_g = (1s_A + 1s_B)/√2.
//! Expanding |σ_g σ_g| gives 50% "covalent" H·H· and 50% "ionic" H⁺H⁻ character
//! at *every* bond length. At large R the true ground state is two neutral H atoms,
//! so the RHF energy ends up far too high. That missing energy is **static
//! correlation**, and fixing it needs UHF, CI, or multireference methods.
//!
//! ```text
//! cargo run --release --example 02_h2_dissociation
//! ```

use delta_fock::integrals::{kinetic_matrix, nuclear_matrix, overlap_matrix};
use delta_fock::linalg::{orthogonalizer, sym_eigen};
use delta_fock::units::{BOHR_IN_ANGSTROM, HARTREE_TO_KCAL_MOL};
use delta_fock::{AngularForm, BasisSet, InitialGuess, Molecule, Rhf, ScfOptions};

/// A hydrogen atom has one electron, so there is no electron repulsion: its
/// energy in a basis is just the lowest eigenvalue of H_core (in the S metric).
fn hydrogen_atom_energy(basis_name: &str) -> delta_fock::Result<f64> {
    let atom = Molecule::from_angstrom(&[("H", [0.0; 3])], 0)?;
    let basis = BasisSet::new(&atom, basis_name, AngularForm::Spherical)?;
    let h = kinetic_matrix(&basis) + nuclear_matrix(&basis, &atom.point_charges());
    let x = orthogonalizer(&overlap_matrix(&basis), 1e-10);
    let (eps, _) = sym_eigen(&(x.transpose() * h * &x));
    Ok(eps[0])
}

fn main() -> delta_fock::Result<()> {
    for basis_name in ["sto-3g", "cc-pvdz"] {
        let e_atom = hydrogen_atom_energy(basis_name)?;
        let limit = 2.0 * e_atom;
        println!("== H₂ / {basis_name} ==");
        println!("H atom energy in this basis: {e_atom:.6} Eh (exact: −0.5)");
        println!("correct dissociation limit 2·E(H) = {limit:.6} Eh\n");
        println!(
            "{:>8} {:>16} {:>18} {:>6}",
            "R (Å)", "E_RHF (Eh)", "E − 2E(H) (kcal/mol)", "iter"
        );

        let mut previous_density = None;
        let mut minimum = (0.0, f64::INFINITY);
        let mut r = 0.4;
        while r <= 6.0 + 1e-9 {
            let mol = Molecule::from_angstrom(&[("H", [0.0; 3]), ("H", [0.0, 0.0, r])], 0)?;
            let basis = BasisSet::new(&mol, basis_name, AngularForm::Spherical)?;
            let rhf = Rhf::new(&mol, &basis)?;
            // Reusing the previous geometry's density is a cheap, effective guess along a scan.
            let guess = previous_density
                .map(InitialGuess::Density)
                .unwrap_or(InitialGuess::Gwh);
            let res = rhf.run(&ScfOptions {
                guess,
                ..Default::default()
            })?;
            println!(
                "{r:8.2} {:16.8} {:18.2} {:6}",
                res.energy,
                (res.energy - limit) * HARTREE_TO_KCAL_MOL,
                res.iterations.len()
            );
            if res.energy < minimum.1 {
                minimum = (r, res.energy);
            }
            previous_density = Some(res.density);
            r += if r < 1.2 { 0.05 } else { 0.4 };
        }
        println!(
            "\nminimum near R = {:.2} Å ({:.3} bohr), E = {:.6} Eh; experiment: R_e = 0.741 Å",
            minimum.0,
            minimum.0 / BOHR_IN_ANGSTROM,
            minimum.1
        );
        println!(
            "binding energy relative to 2 H atoms: {:.1} kcal/mol (experiment D_e ≈ 109.5 kcal/mol)",
            (limit - minimum.1) * HARTREE_TO_KCAL_MOL
        );
        println!(
            "note how E − 2E(H) keeps rising at large R instead of going to 0: that's the RHF dissociation error.\n"
        );
    }
    Ok(())
}
