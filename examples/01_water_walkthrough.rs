//! Hartree–Fock for water, one step at a time.
//!
//! This follows the structure of Crawford's programming project #3 (same
//! geometry, STO-3G basis), printing every intermediate quantity so you can
//! check each step by hand. Run with:
//!
//! ```text
//! cargo run --release --example 01_water_walkthrough
//! ```

use delta_fock::linalg::{dot, max_abs, orthogonalizer, sym_eigen};
use delta_fock::molecule::element_symbol;
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};
use faer::Mat;

fn print_matrix(name: &str, m: &Mat<f64>) {
    println!("{name}:");
    for i in 0..m.nrows() {
        let row: Vec<String> = (0..m.ncols())
            .map(|j| format!("{:9.5}", m[(i, j)]))
            .collect();
        println!("  {}", row.join(" "));
    }
    println!();
}

fn main() -> delta_fock::Result<()> {
    // Step 1: geometry (Crawford's water, given in bohr; the file stores it in Å).
    let mol = Molecule::from_xyz_file("data/molecules/h2o_crawford.xyz")?;
    println!("== Step 1: geometry (bohr) ==");
    for a in &mol.atoms {
        println!(
            "  {:2} Z={}  {:10.6} {:10.6} {:10.6}",
            element_symbol(a.z),
            a.z,
            a.position[0],
            a.position[1],
            a.position[2]
        );
    }
    println!("  electrons: {}", mol.n_electrons());
    println!(
        "  nuclear repulsion E_nn = Σ Z_A Z_B / R_AB = {:.12} Eh\n",
        mol.nuclear_repulsion()
    );

    // Step 2: basis set. STO-3G puts 1s on H and 1s, 2s, 2p on O: 7 functions.
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical)?;
    println!("== Step 2: basis ({} functions) ==", basis.n_basis);
    for (i, label) in basis.function_labels(&mol).iter().enumerate() {
        println!("  χ_{i}: {label}");
    }
    println!();

    // Step 3: one-electron integrals.
    let rhf = Rhf::new(&mol, &basis)?;
    let ints = &rhf.integrals;
    println!("== Step 3: one-electron integrals ==");
    print_matrix(
        "S (overlap): diagonal = 1 because functions are normalised",
        &ints.overlap,
    );
    print_matrix("T (kinetic energy)", &ints.kinetic);
    print_matrix("V (nuclear attraction)", &ints.nuclear);
    print_matrix("H = T + V (core Hamiltonian)", &ints.core_hamiltonian);

    // Step 4: two-electron integrals.
    println!("== Step 4: two-electron integrals ==");
    println!(
        "  {} unique values out of {}^4 = {}",
        ints.eri.n_unique(),
        basis.n_basis,
        basis.n_basis.pow(4)
    );
    for (i, j, k, l) in [
        (0, 0, 0, 0),
        (0, 0, 1, 1),
        (1, 1, 1, 1),
        (0, 1, 0, 1),
        (5, 5, 6, 6),
    ] {
        println!("  ({i}{j}|{k}{l}) = {:.8}", ints.eri.get(i, j, k, l));
    }
    println!(
        "  (00|00) is the self-repulsion of an O 1s electron pair: large because 1s is compact.\n"
    );

    // Step 5: orthogonalisation matrix X = S^{-1/2}.
    let x = orthogonalizer(&ints.overlap, 1e-8);
    println!("== Step 5: orthogonaliser ==");
    print_matrix("X = S^(-1/2)", &x);
    let (svals, _) = sym_eigen(&ints.overlap);
    println!("  eigenvalues of S: {svals:.4?}  (all ≫ 0: no linear dependence)\n");

    // Step 6: initial guess from the core Hamiltonian.
    let fp = x.transpose() * &ints.core_hamiltonian * &x;
    let (eps0, cp) = sym_eigen(&fp);
    let c0 = &x * cp;
    let p0 = rhf.density(&c0);
    println!("== Step 6: core-Hamiltonian guess ==");
    println!("  orbital energies: {eps0:.4?}");
    print_matrix("initial density P0 = 2 C_occ C_occᵀ", &p0);
    let e0 = 0.5 * dot(&p0, &(&ints.core_hamiltonian + rhf.fock(&p0))) + mol.nuclear_repulsion();
    println!("  E(P0) = {e0:.10} Eh\n");

    // Step 7: SCF iterations. First plain Roothaan iterations, then with DIIS.
    println!("== Step 7a: SCF without DIIS ==");
    let plain = rhf.run(&ScfOptions {
        diis: false,
        verbose: true,
        ..Default::default()
    })?;
    println!("\n== Step 7b: SCF with DIIS ==");
    let r = rhf.run(&ScfOptions {
        verbose: true,
        ..Default::default()
    })?;
    println!(
        "\n  DIIS: {} iterations, plain: {} iterations",
        r.iterations.len(),
        plain.iterations.len()
    );

    // Step 8: results.
    println!("\n== Step 8: results ==");
    println!("  E(RHF)  = {:.12} Eh", r.energy);
    println!("  PySCF   = -74.942079954043 Eh (same BSE STO-3G basis)");
    println!("  Crawford= -74.942079928192 Eh (slightly different STO-3G coefficients)");
    println!("  orbital energies: {:.5?}", r.orbital_energies);
    println!(
        "  5 occupied orbitals (10 electrons): O 1s, 2s-like, then three bonding/lone-pair orbitals."
    );
    let fps = &r.fock * &r.density * &ints.overlap;
    println!(
        "  final max|FPS − SPF| = {:.2e}  (zero ⇔ self-consistent)",
        max_abs(&(&fps - fps.transpose()))
    );
    Ok(())
}
