//! Physical and mathematical properties every correct RHF solution must satisfy,
//! independent of any reference program.
mod common;

use delta_fock::linalg::max_abs;
use delta_fock::scf::{build_jk, mulliken_charges};
use delta_fock::{AngularForm, BasisSet, InitialGuess, Molecule, Rhf, ScfOptions};

fn energy(mol: &Molecule, basis: &str, form: AngularForm) -> f64 {
    let b = BasisSet::new(mol, basis, form).unwrap();
    Rhf::new(mol, &b)
        .unwrap()
        .run(&ScfOptions::default())
        .unwrap()
        .energy
}

fn transformed(mol: &Molecule, f: impl Fn([f64; 3]) -> [f64; 3]) -> Molecule {
    let mut m = mol.clone();
    for a in &mut m.atoms {
        a.position = f(a.position);
    }
    m
}

/// Space is isotropic and homogeneous, so the energy cannot depend on where the
/// molecule is or how it is oriented. This catches sign/ordering bugs in p and d integrals.
#[test]
fn energy_is_invariant_under_rotation_and_translation() {
    let mol = common::molecule("formaldehyde");
    for (basis, form) in [
        ("6-31g*", AngularForm::Cartesian),
        ("cc-pvdz", AngularForm::Spherical),
    ] {
        let e0 = energy(&mol, basis, form);
        let (c, s) = (0.37f64.cos(), 0.37f64.sin());
        let (c2, s2) = (1.1f64.cos(), 1.1f64.sin());
        let moved = transformed(&mol, |r| {
            // rotate about z, then about x, then translate
            let r = [c * r[0] - s * r[1], s * r[0] + c * r[1], r[2]];
            let r = [r[0], c2 * r[1] - s2 * r[2], s2 * r[1] + c2 * r[2]];
            [r[0] + 1.3, r[1] - 0.4, r[2] + 2.2]
        });
        let e1 = energy(&moved, basis, form);
        assert!(
            (e0 - e1).abs() < 1e-9,
            "{basis}: {e0} vs {e1} after rotation"
        );
    }
}

#[test]
fn density_matrix_properties() {
    let mol = common::molecule("nh3");
    let basis = BasisSet::new(&mol, "6-31g", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let r = rhf.run(&ScfOptions::default()).unwrap();
    let s = &rhf.integrals.overlap;
    let p = &r.density;

    // Tr(PS) counts the electrons.
    let ps = p * s;
    let n_el: f64 = (0..ps.nrows()).map(|i| ps[(i, i)]).sum();
    assert!((n_el - 10.0).abs() < 1e-10, "Tr(PS) = {n_el}");

    // P S P = 2P: the density is a projector onto the occupied space (times 2 for spin).
    let psp = p * s * p;
    assert!(max_abs(&(psp - 2.0 * p)) < 1e-7);

    // Orbitals are orthonormal in the S metric: Cᵀ S C = 1.
    let ctsc = r.coefficients.transpose() * s * &r.coefficients;
    for i in 0..ctsc.nrows() {
        for j in 0..ctsc.ncols() {
            assert!((ctsc[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
        }
    }

    // Mulliken charges sum to the molecular charge; N is negative, H positive.
    let q = mulliken_charges(&mol, &basis, p, s);
    assert!(q.iter().sum::<f64>().abs() < 1e-10);
    assert!(q[0] < 0.0 && q[1..].iter().all(|&x| x > 0.0));
}

/// DIIS changes how fast we get there, not where we end up.
#[test]
fn diis_accelerates_but_does_not_change_the_answer() {
    let mol = common::molecule("co");
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let with = rhf.run(&ScfOptions::default()).unwrap();
    let without = rhf
        .run(&ScfOptions {
            diis: false,
            max_iterations: 500,
            ..Default::default()
        })
        .unwrap();
    assert!(with.converged && without.converged);
    assert!((with.energy - without.energy).abs() < 1e-9);
    assert!(with.iterations.len() < without.iterations.len());
    println!(
        "CO/STO-3G iterations: DIIS {}, plain {}",
        with.iterations.len(),
        without.iterations.len()
    );
}

/// Restarting from a converged density should converge immediately.
#[test]
fn converged_density_is_a_fixed_point() {
    let mol = common::molecule("h2o");
    let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let first = rhf.run(&ScfOptions::default()).unwrap();
    let again = rhf
        .run(&ScfOptions {
            guess: InitialGuess::Density(first.density.clone()),
            ..Default::default()
        })
        .unwrap();
    assert!(
        again.iterations.len() <= 2,
        "took {} iterations",
        again.iterations.len()
    );
    assert!((again.energy - first.energy).abs() < 1e-10);
}

/// H₂ in STO-3G at R = 1.4 bohr: Szabo & Ostlund (Modern Quantum Chemistry, §3.5.2)
/// report E = −1.1167 hartree. The ζ = 1.24 STO-3G used there is the standard one.
#[test]
fn szabo_ostlund_h2() {
    let mol = Molecule::from_angstrom(
        &[
            ("H", [0.0; 3]),
            ("H", [0.0, 0.0, 1.4 * delta_fock::units::BOHR_IN_ANGSTROM]),
        ],
        0,
    )
    .unwrap();
    let e = energy(&mol, "sto-3g", AngularForm::Spherical);
    assert!((e - -1.1167).abs() < 1e-4, "E = {e}");
}

#[test]
fn rejects_open_shell_molecules() {
    let mol = Molecule::from_angstrom(&[("H", [0.0; 3])], 0).unwrap();
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical).unwrap();
    assert!(Rhf::new(&mol, &basis).is_err());
}

/// Unique-quartet `build_jk` must match the explicit O(N⁴) definition element-by-element.
#[test]
fn build_jk_matches_explicit_n4_contraction() {
    let mol = common::molecule("h2o");
    let basis = BasisSet::new(&mol, "6-31g*", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let res = rhf.run(&ScfOptions::default()).unwrap();
    let eri = &rhf.integrals.eri;
    let p = &res.density;
    let (j_fast, k_fast) = build_jk(eri, p);

    let n = eri.n;
    let mut j_ref = faer::Mat::<f64>::zeros(n, n);
    let mut k_ref = faer::Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (mut js, mut ks) = (0.0, 0.0);
            for k in 0..n {
                for l in 0..n {
                    let pkl = p[(k, l)];
                    js += pkl * eri.get(i, j, k, l);
                    ks += pkl * eri.get(i, k, j, l);
                }
            }
            j_ref[(i, j)] = js;
            k_ref[(i, j)] = ks;
        }
    }
    assert!(max_abs(&(j_fast - j_ref)) < 1e-13);
    assert!(max_abs(&(k_fast - k_ref)) < 1e-13);
}
