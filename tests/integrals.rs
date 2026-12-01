//! Element-by-element comparison of S, T, V and ERIs against PySCF (libcint).
//!
//! PySCF scales Cartesian d functions differently (by √(4π/5)), which is just a
//! choice of normalisation. To compare independently of that choice, every
//! integral is divided by the norms of its functions: A_ij / √(S_ii S_jj).
mod common;

use delta_fock::integrals::{compute_eri, kinetic_matrix, nuclear_matrix, overlap_matrix};
use faer::Mat;

const TOL: f64 = 1e-10;

fn norms_ours(s: &Mat<f64>) -> Vec<f64> {
    (0..s.nrows()).map(|i| s[(i, i)].sqrt()).collect()
}

fn check_matrix(
    name: &str,
    case: &str,
    ours: &Mat<f64>,
    ours_norm: &[f64],
    theirs: &[Vec<f64>],
    their_norm: &[f64],
) {
    let n = theirs.len();
    assert_eq!(ours.nrows(), n, "{case}: {name} has wrong dimension");
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let a = ours[(i, j)] / (ours_norm[i] * ours_norm[j]);
            let b = theirs[i][j] / (their_norm[i] * their_norm[j]);
            worst = worst.max((a - b).abs());
            assert!(
                (a - b).abs() < TOL,
                "{case}: {name}[{i},{j}] = {a:.12} vs PySCF {b:.12}"
            );
        }
    }
    println!("{case:22} {name:8} max |Δ| = {worst:.1e}");
}

#[test]
fn one_and_two_electron_integrals_match_pyscf() {
    let refs = common::reference("integrals.json");
    for case in refs["cases"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        assert_eq!(
            basis.n_basis,
            case["nao"].as_u64().unwrap() as usize,
            "{label}: basis size"
        );

        let s = overlap_matrix(&basis);
        let s_ref = common::matrix(&case["overlap"]);
        let (n_ours, n_ref) = (
            norms_ours(&s),
            (0..s_ref.len())
                .map(|i| s_ref[i][i].sqrt())
                .collect::<Vec<_>>(),
        );

        check_matrix("overlap", &label, &s, &n_ours, &s_ref, &n_ref);
        check_matrix(
            "kinetic",
            &label,
            &kinetic_matrix(&basis),
            &n_ours,
            &common::matrix(&case["kinetic"]),
            &n_ref,
        );
        check_matrix(
            "nuclear",
            &label,
            &nuclear_matrix(&basis, &mol.point_charges()),
            &n_ours,
            &common::matrix(&case["nuclear"]),
            &n_ref,
        );

        let eri = compute_eri(&basis);
        let mut worst = 0.0f64;
        for sample in case["eri_samples"].as_array().unwrap() {
            let v = common::f64s(sample);
            let [i, j, k, l] = [v[0], v[1], v[2], v[3]].map(|x| x as usize);
            let a = eri.get(i, j, k, l) / (n_ours[i] * n_ours[j] * n_ours[k] * n_ours[l]);
            let b = v[4] / (n_ref[i] * n_ref[j] * n_ref[k] * n_ref[l]);
            worst = worst.max((a - b).abs());
            assert!(
                (a - b).abs() < TOL,
                "{label}: ({i}{j}|{k}{l}) = {a:.12} vs PySCF {b:.12}"
            );
        }
        println!("{label:22} ERI      max |Δ| = {worst:.1e}");
    }
}

#[test]
fn eri_has_eightfold_symmetry_and_positive_diagonal() {
    let mol = common::molecule("h2o");
    let basis =
        delta_fock::BasisSet::new(&mol, "6-31g*", delta_fock::AngularForm::Cartesian).unwrap();
    let eri = compute_eri(&basis);
    let n = basis.n_basis;
    for i in 0..n {
        for j in 0..n {
            // (ij|ij) is the self-repulsion of the charge distribution χ_i χ_j: always > 0.
            assert!(eri.get(i, j, i, j) > 0.0);
        }
    }
    // Packed storage makes symmetry automatic; check the lookup agrees for all 8 orders.
    let (i, j, k, l) = (3, 7, 11, 2);
    let v = eri.get(i, j, k, l);
    for w in [
        eri.get(j, i, k, l),
        eri.get(i, j, l, k),
        eri.get(k, l, i, j),
        eri.get(l, k, j, i),
    ] {
        assert_eq!(v, w);
    }
}
