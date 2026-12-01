//! RHF total energies and orbital energies against PySCF for every reference case
//! (STO-3G, 6-31G, 6-31G* Cartesian and spherical, cc-pVDZ).
mod common;

use delta_fock::{Rhf, ScfOptions};

#[test]
fn rhf_energies_match_pyscf() {
    let refs = common::reference("rhf_energies.json");
    println!(
        "{:28} {:>4} {:>20} {:>10} {:>5}",
        "case", "nao", "E (hartree)", "ΔE", "iter"
    );
    for case in refs["cases"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        assert_eq!(
            basis.n_basis,
            case["nao"].as_u64().unwrap() as usize,
            "{label}: basis size"
        );
        assert!(
            (mol.nuclear_repulsion() - case["e_nuc"].as_f64().unwrap()).abs() < 1e-10,
            "{label}: E_nn"
        );

        let result = Rhf::new(&mol, &basis)
            .unwrap()
            .run(&ScfOptions::default())
            .unwrap();
        assert!(result.converged, "{label}: SCF did not converge");

        let expected = case["e_tot"].as_f64().unwrap();
        let de = result.energy - expected;
        println!(
            "{label:28} {:4} {:20.12} {de:10.1e} {:5}",
            basis.n_basis,
            result.energy,
            result.iterations.len()
        );
        assert!(
            de.abs() < 1e-8,
            "{label}: E = {:.12}, PySCF {expected:.12}",
            result.energy
        );

        // Orbital energies are less tightly determined than the energy (error ∝ gradient, not gradient²).
        for (i, (a, b)) in result
            .orbital_energies
            .iter()
            .zip(common::f64s(&case["mo_energy"]))
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-6,
                "{label}: ε_{i} = {a:.9} vs PySCF {b:.9}"
            );
        }
    }
}

/// The classic Crawford programming-project water molecule. Crawford's published
/// value (−74.942079928192) used slightly different STO-3G coefficients; with the
/// Basis Set Exchange STO-3G both PySCF and delta-fock get −74.942079954.
#[test]
fn crawford_water_sto3g() {
    let mol = common::molecule("h2o_crawford");
    let basis =
        delta_fock::BasisSet::new(&mol, "sto-3g", delta_fock::AngularForm::Spherical).unwrap();
    assert!((mol.nuclear_repulsion() - 8.002_367_061_810_45).abs() < 1e-9);
    let r = Rhf::new(&mol, &basis)
        .unwrap()
        .run(&ScfOptions::default())
        .unwrap();
    assert!((r.energy - -74.942079928192).abs() < 1e-7);
}

/// SCF finds *a* self-consistent solution, not necessarily the lowest one.
/// From the core-Hamiltonian guess, N₂/STO-3G converges to a solution 0.73 Eh
/// above the ground state; the GWH guess (the default) finds the right one.
/// `examples/03_scf_convergence.rs` explores this.
#[test]
fn core_guess_lands_on_the_wrong_n2_solution() {
    let mol = common::molecule("n2");
    let basis =
        delta_fock::BasisSet::new(&mol, "sto-3g", delta_fock::AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let core = rhf
        .run(&ScfOptions {
            guess: delta_fock::InitialGuess::CoreHamiltonian,
            ..Default::default()
        })
        .unwrap();
    let gwh = rhf.run(&ScfOptions::default()).unwrap();
    assert!(core.converged && gwh.converged);
    assert!((gwh.energy - -107.495975081357).abs() < 1e-8);
    assert!(
        core.energy - gwh.energy > 0.5,
        "core {} vs gwh {}",
        core.energy,
        gwh.energy
    );
}
