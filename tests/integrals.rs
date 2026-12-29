//! Element-by-element comparison of S, T, V and ERIs against PySCF (libcint).
//!
//! PySCF scales Cartesian d functions differently (by √(4π/5)), which is just a
//! choice of normalisation. To compare independently of that choice, every
//! integral is divided by the norms of its functions: A_ij / √(S_ii S_jj).
mod common;

use delta_fock::basis::{Shell, cartesian_components};
use delta_fock::integrals::hermite::{HermiteE, HermiteR};
use delta_fock::integrals::two_electron::eri_gradient;
use delta_fock::integrals::{compute_eri, kinetic_matrix, nuclear_matrix, overlap_matrix};
use delta_fock::scf::build_jk;
use delta_fock::{AngularForm, BasisSet, Molecule};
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

/// Shells that the built-in basis sets do not have: f functions, and contractions that
/// share exponents fully or partly on both elements.
const AWKWARD_BASIS: &str = r#"{"name": "awkward", "elements": {
  "1": {"electron_shells": [
    {"angular_momentum": [0], "exponents": ["13.0", "1.96", "0.44"],
     "coefficients": [["0.03", "0.24", "0.80"], ["0.0", "0.3", "-0.9"], ["0.0", "0.0", "1.0"]]},
    {"angular_momentum": [1], "exponents": ["0.73"], "coefficients": [["1.0"]]}]},
  "8": {"electron_shells": [
    {"angular_momentum": [0], "exponents": ["130.7", "23.8", "6.44", "0.9"],
     "coefficients": [["0.15", "0.53", "0.44", "0.0"], ["-0.1", "0.0", "0.4", "0.7"]]},
    {"angular_momentum": [0, 1], "exponents": ["5.03", "1.17"],
     "coefficients": [["-0.1", "1.0"], ["0.16", "0.6"]]},
    {"angular_momentum": [2], "exponents": ["1.19", "0.4"],
     "coefficients": [["1.0", "0.2"], ["0.0", "1.0"]]},
    {"angular_momentum": [3], "exponents": ["1.43"], "coefficients": [["1.0"]]}]}}}"#;

fn awkward_system() -> (Molecule, BasisSet) {
    let mol = Molecule::from_angstrom(
        &[
            ("O", [0.0, 0.1, 0.0]),
            ("H", [0.3, -0.7, 0.6]),
            ("H", [-0.2, 0.8, 0.5]),
        ],
        0,
    )
    .unwrap();
    let basis = BasisSet::from_bse_json(&mol, AWKWARD_BASIS, AngularForm::Cartesian).unwrap();
    (mol, basis)
}

/// One ERI straight from the McMurchie–Davidson formula, with no batching or screening.
fn direct_eri(basis: &BasisSet, functions: [usize; 4]) -> f64 {
    let [a, b, c, d] = functions.map(|f| {
        let s = basis.offsets.iter().rposition(|&o| o <= f).unwrap();
        let shell = &basis.shells[s];
        (shell, cartesian_components(shell.l)[f - basis.offsets[s]])
    });
    type Function<'a> = (&'a Shell, [usize; 3]);
    // (exponent, centre, weight × E_tuv as a list) of each primitive pair.
    let expand = |(x, lx): Function, (y, ly): Function| {
        let mut out = Vec::new();
        for (&ex, &cx) in x.exponents.iter().zip(&x.coefficients) {
            for (&ey, &cy) in y.exponents.iter().zip(&y.coefficients) {
                let e =
                    [0, 1, 2].map(|k| HermiteE::new(x.l, y.l, ex, ey, x.center[k] - y.center[k]));
                let center = [0, 1, 2].map(|k| (ex * x.center[k] + ey * y.center[k]) / (ex + ey));
                let mut terms = Vec::new();
                for t in 0..=lx[0] + ly[0] {
                    for u in 0..=lx[1] + ly[1] {
                        for v in 0..=lx[2] + ly[2] {
                            let w = e[0].get(lx[0], ly[0], t)
                                * e[1].get(lx[1], ly[1], u)
                                * e[2].get(lx[2], ly[2], v);
                            terms.push(([t, u, v], cx * cy * w));
                        }
                    }
                }
                out.push((ex + ey, center, terms));
            }
        }
        out
    };
    let mut r = HermiteR::default();
    let mut sum = 0.0;
    let kets = expand(c, d);
    for (p, pc, bra) in expand(a, b) {
        for (q, qc, ket) in &kets {
            r.compute(
                a.0.l + b.0.l + c.0.l + d.0.l,
                p * q / (p + q),
                [0, 1, 2].map(|k| pc[k] - qc[k]),
            );
            let pref = 2.0 * std::f64::consts::PI.powf(2.5) / (p * q * (p + q).sqrt());
            for (h, wh) in &bra {
                for (g, wg) in ket {
                    let sign = if g.iter().sum::<usize>() % 2 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    sum += pref * sign * wh * wg * r.get(h[0] + g[0], h[1] + g[1], h[2] + g[2]);
                }
            }
        }
    }
    sum
}

#[test]
fn batched_eris_match_the_direct_formula() {
    let (_, basis) = awkward_system();
    let eri = compute_eri(&basis);
    let n = basis.n_basis;
    let mut checked = 0;
    // A stride coprime to n visits all kinds of quartets.
    for x in (0..n.pow(4)).step_by(211) {
        let f = [x / n.pow(3), x / n.pow(2) % n, x / n % n, x % n];
        let (fast, slow) = (eri.get(f[0], f[1], f[2], f[3]), direct_eri(&basis, f));
        assert!((fast - slow).abs() < 1e-12, "{f:?}: {fast} vs {slow}");
        checked += 1;
    }
    assert!(checked > 5000);
}

#[test]
fn eri_gradient_matches_finite_differences_for_any_density() {
    let (mol, basis) = awkward_system();
    let n = basis.n_basis;
    // Not an SCF density: every element is large, so every quartet counts.
    let p = Mat::from_fn(n, n, |i, j| ((i * j + i + j) as f64).sin() * 0.3);
    let energy = |mol: &Molecule| {
        let (j, k) = build_jk(&compute_eri(&basis.with_geometry(mol)), &p);
        let mut e = 0.0;
        for a in 0..n {
            for b in 0..n {
                e += 0.5 * p[(a, b)] * (j[(a, b)] - 0.5 * k[(a, b)]);
            }
        }
        e
    };
    let analytic = eri_gradient(&basis, &p, mol.atoms.len());
    let h = 5e-3;
    for (atom, g) in analytic.iter().enumerate() {
        for (k, g) in g.iter().enumerate() {
            let at = |steps: f64| {
                let mut m = mol.clone();
                m.atoms[atom].position[k] += steps * h;
                energy(&m)
            };
            let numeric = (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * h);
            assert!(
                (g - numeric).abs() < 1e-6,
                "atom {atom} axis {k}: {g} vs {numeric}"
            );
        }
    }
}
