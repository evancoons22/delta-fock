//! Basis-set convergence for water.
//!
//! The variational principle guarantees that a bigger (more flexible) basis can
//! only lower the HF energy, approaching the *Hartree–Fock limit*
//! (≈ −76.067 Eh for water near this geometry). Polarisation functions
//! (the d functions in 6-31G* and cc-pVDZ) let the electron density bend
//! towards bonds, and they matter far more than adding extra s and p functions.
//!
//! ```text
//! cargo run --release --example 04_basis_sets
//! ```

use delta_fock::units::{HARTREE_TO_EV, HARTREE_TO_KCAL_MOL};
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};

fn main() -> delta_fock::Result<()> {
    let mol = Molecule::from_xyz_file("data/molecules/h2o.xyz")?;
    let hf_limit = -76.0675;
    println!("Water RHF energy versus basis set (HF limit ≈ {hf_limit} Eh)\n");
    println!(
        "{:22} {:>4} {:>16} {:>18} {:>12} {:>8}",
        "basis", "N", "E (Eh)", "E − HF limit (kcal)", "−ε_HOMO (eV)", "time (s)"
    );
    for (name, form) in [
        ("sto-3g", AngularForm::Spherical),
        ("6-31g", AngularForm::Spherical),
        ("6-31g*", AngularForm::Spherical),
        ("6-31g*", AngularForm::Cartesian),
        ("cc-pvdz", AngularForm::Spherical),
        ("cc-pvdz", AngularForm::Cartesian),
    ] {
        let basis = BasisSet::new(&mol, name, form)?;
        let t = std::time::Instant::now();
        let r = Rhf::new(&mol, &basis)?.run(&ScfOptions::default())?;
        println!(
            "{:22} {:4} {:16.8} {:18.1} {:12.2} {:8.3}",
            format!("{name} ({form:?})"),
            basis.n_basis,
            r.energy,
            (r.energy - hf_limit) * HARTREE_TO_KCAL_MOL,
            -r.homo_lumo().0 * HARTREE_TO_EV,
            t.elapsed().as_secs_f64()
        );
    }
    println!("\nThings to notice:");
    println!(" * Each step down the table lowers E (variational principle).");
    println!(" * Cartesian d shells have 6 functions instead of 5. The extra one is an s-type");
    println!("   function (x²+y²+z²)·e^(−αr²), so the energy differs slightly.");
    println!(
        " * Even cc-pVDZ is still ~25 kcal/mol above the HF limit; chemistry needs ~1 kcal/mol."
    );
    println!(
        " * Koopmans' theorem: −ε_HOMO approximates the ionisation energy (experiment: 12.62 eV)."
    );
    Ok(())
}
