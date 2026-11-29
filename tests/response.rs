//! Embedding in point charges, linear response (CPHF), SCF stability, Hessians,
//! frequencies and transition-state search.
mod common;

use chem_rs::gradient::{Gradient, external_charge_gradient, rhf_gradient};
use chem_rs::hessian::{harmonic_frequencies, numerical_hessian};
use chem_rs::molecule::distance;
use chem_rs::optimize::{OptimizeOptions, optimize_geometry};
use chem_rs::response::{
    charge_response, electrostatic_potential, stability, unit_charge_matrices,
};
use chem_rs::saddle::{SaddleOptions, optimize_saddle};
use chem_rs::{AngularForm, BasisSet, InitialGuess, Molecule, Rhf, ScfOptions};

fn tight() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        gradient_tolerance: 1e-10,
        ..Default::default()
    }
}

fn charges_of(v: &serde_json::Value) -> Vec<(f64, [f64; 3])> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let p = common::f64s(&c[1]);
            (c[0].as_f64().unwrap(), [p[0], p[1], p[2]])
        })
        .collect()
}

fn as_gradient(v: &serde_json::Value) -> Gradient {
    common::matrix(v)
        .iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect()
}

fn max_diff(a: &Gradient, b: &Gradient) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn embedded_energy_and_gradients_match_pyscf_qmmm() {
    let refs = common::reference("embedding.json");
    for case in refs["embedded"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        let charges = charges_of(&case["charges"]);
        let rhf = Rhf::with_external_charges(&mol, &basis, &charges).unwrap();
        let result = rhf.run(&tight()).unwrap();
        let de = (result.energy - case["energy"].as_f64().unwrap()).abs();
        let dg = max_diff(
            &rhf_gradient(&rhf, &result),
            &as_gradient(&case["gradient"]),
        );
        let dq = max_diff(
            &external_charge_gradient(&rhf, &result),
            &as_gradient(&case["charge_gradient"]),
        );
        println!("{label:20} |ΔE| = {de:.1e}  max|Δg| = {dg:.1e}  max|Δg_charges| = {dq:.1e}");
        assert!(de < 1e-8, "{label}: embedded energy off by {de:.2e}");
        assert!(dg < 1e-7, "{label}: QM gradient off by {dg:.2e}");
        assert!(
            dq < 1e-7,
            "{label}: gradient on the charges off by {dq:.2e}"
        );
    }
}

fn water() -> (Molecule, BasisSet) {
    let mol = common::molecule("h2o");
    let basis = BasisSet::new(&mol, "6-31g", AngularForm::Spherical).unwrap();
    (mol, basis)
}

fn energy_with(
    rhf: &mut Rhf,
    charges: &[(f64, [f64; 3])],
    guess: &faer::Mat<f64>,
) -> (f64, faer::Mat<f64>) {
    rhf.set_external_charges(charges);
    let r = rhf
        .run(&ScfOptions {
            guess: InitialGuess::Density(guess.clone()),
            ..tight()
        })
        .unwrap();
    (r.energy, r.density)
}

#[test]
fn potential_is_the_charge_derivative_and_cphf_matches_finite_fields() {
    let (mol, basis) = water();
    let points = [
        [3.0, 0.5, 1.0],
        [-2.0, 2.5, -0.5],
        [0.4, -3.2, 2.0],
        [0.0, 0.0, -3.5],
    ];
    let mut rhf = Rhf::new(&mol, &basis).unwrap();
    let base = rhf.run(&tight()).unwrap();
    let model = charge_response(&rhf, &base, &points).unwrap();
    let h = 1e-3;
    for (k, &pk) in points.iter().enumerate() {
        // dE/dq_k by central differences.
        let (ep, dp) = energy_with(&mut rhf, &[(h, pk)], &base.density);
        let (em, dm) = energy_with(&mut rhf, &[(-h, pk)], &base.density);
        let fd = (ep - em) / (2.0 * h);
        assert!(
            (fd - model.potential[k]).abs() < 1e-8,
            "point {k}: dE/dq = {fd:.10} but φ = {:.10}",
            model.potential[k]
        );
        // Column k of Π from the change in the potential at every point.
        let unit = unit_charge_matrices(&rhf, &points);
        rhf.set_external_charges(&[]);
        let phi_p = electrostatic_potential(&rhf, &dp, &points, &unit);
        let phi_m = electrostatic_potential(&rhf, &dm, &points, &unit);
        for l in 0..points.len() {
            let fd = (phi_p[l] - phi_m[l]) / (2.0 * h);
            let an = model.polarization[(l, k)];
            println!("Π[{l},{k}]  CPHF {an:12.8}  finite field {fd:12.8}");
            assert!(
                (fd - an).abs() < 1e-7 * an.abs().max(1.0),
                "Π[{l},{k}]: {an} vs {fd}"
            );
        }
    }
    // The quadratic model predicts the energy of a real (strong) arrangement of charges.
    let design = [(0.5, points[0]), (-0.5, points[2]), (0.3, points[3])];
    let (exact, _) = energy_with(&mut rhf, &design, &base.density);
    let mut q = vec![0.0; points.len()];
    q[0] = 0.5;
    q[2] = -0.5;
    q[3] = 0.3;
    let second_order = base.energy + model.energy_change(&q);
    let first_order = base.energy
        + q.iter()
            .zip(&model.potential)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    let (e2, e1) = ((second_order - exact).abs(), (first_order - exact).abs());
    println!("model error: first order {e1:.2e}, second order {e2:.2e} Eh");
    assert!(
        e2 < 0.1 * e1,
        "second order should be much better than first order"
    );
}

#[test]
fn embedded_gradient_matches_finite_differences() {
    let (mol, basis) = water();
    let charges = [(0.7, [2.8, 0.3, -1.0]), (-0.9, [-1.5, -2.6, 1.8])];
    let rhf = Rhf::with_external_charges(&mol, &basis, &charges).unwrap();
    let res = rhf.run(&tight()).unwrap();
    let g = rhf_gradient(&rhf, &res);
    let h = 1e-4;
    for atom in 0..mol.atoms.len() {
        for k in 0..3 {
            let mut e = [0.0; 2];
            for (ei, s) in e.iter_mut().zip([1.0, -1.0]) {
                let mut m = mol.clone();
                m.atoms[atom].position[k] += s * h;
                let r = Rhf::with_external_charges(&m, &basis.with_geometry(&m), &charges).unwrap();
                *ei = r
                    .run(&ScfOptions {
                        guess: InitialGuess::Density(res.density.clone()),
                        ..tight()
                    })
                    .unwrap()
                    .energy;
            }
            let fd = (e[0] - e[1]) / (2.0 * h);
            assert!(
                (fd - g[atom][k]).abs() < 1e-6,
                "atom {atom} {k}: {fd} vs {}",
                g[atom][k]
            );
        }
    }
}

#[test]
fn stability_detects_the_wrong_electronic_state() {
    // N2/STO-3G: the core-Hamiltonian guess converges to a broken-symmetry solution
    // 0.73 Eh too high (example 03). It must show up as a negative orbital-Hessian eigenvalue.
    let mol = common::molecule("n2");
    let basis = BasisSet::new(&mol, "sto-3g", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let good = rhf.run(&tight()).unwrap();
    let bad = rhf
        .run(&ScfOptions {
            guess: InitialGuess::CoreHamiltonian,
            ..tight()
        })
        .unwrap();
    assert!(bad.energy > good.energy + 0.5);
    let (s_good, _) = stability(&rhf, &good).unwrap();
    let (s_bad, _) = stability(&rhf, &bad).unwrap();
    println!("N2 lowest singlet eigenvalue: ground {s_good:.4}, core-guess state {s_bad:.4}");
    assert!(s_good > 0.0 && s_bad < 0.0);

    // H2: stable at equilibrium, triplet (RHF → UHF) unstable when stretched past the
    // Coulson–Fischer point.
    for (r, unstable) in [(0.74, false), (2.5, true)] {
        let mol = Molecule::from_angstrom(&[("H", [0.0; 3]), ("H", [0.0, 0.0, r])], 0).unwrap();
        let basis = BasisSet::new(&mol, "6-31g", AngularForm::Spherical).unwrap();
        let rhf = Rhf::new(&mol, &basis).unwrap();
        let res = rhf.run(&tight()).unwrap();
        let (s, t) = stability(&rhf, &res).unwrap();
        println!("H2 r = {r} Å: singlet {s:.4}, triplet {t:.4}");
        assert!(s > 0.0);
        assert_eq!(t < 0.0, unstable);
    }
}

#[test]
fn harmonic_frequencies_match_pyscf() {
    let refs = common::reference("embedding.json");
    for case in refs["frequencies"].as_array().unwrap() {
        let label = common::label(case);
        let (mol, basis) = common::system(case);
        let h = numerical_hessian(&mol, &basis, &tight(), &[], 1e-3).unwrap();
        let reference = common::matrix(&case["hessian"]);
        let dh = (0..h.nrows())
            .flat_map(|i| (0..h.ncols()).map(move |j| (i, j)))
            .map(|(i, j)| (h[(i, j)] - reference[i][j]).abs())
            .fold(0.0, f64::max);
        // Central differences with h = 1e-3 bohr: O(h²) truncation is ~1e-6 for stiff bonds.
        assert!(
            dh < 1e-5,
            "{label}: Hessian differs from PySCF's analytic one by {dh:.2e}"
        );
        let (freqs, _) = harmonic_frequencies(&mol, &h);
        let theirs = common::f64s(&case["frequencies"]);
        assert_eq!(freqs.len(), theirs.len(), "{label}: mode count");
        let d = freqs
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("{label:16} freqs {freqs:.2?}  max |ΔH| = {dh:.1e}  max |Δν| = {d:.3} cm⁻¹");
        assert!(d < 0.05, "{label}: frequencies differ by {d:.3} cm⁻¹");
    }
}

fn hcn_basis(mol: &Molecule) -> BasisSet {
    BasisSet::new(mol, "6-31g", AngularForm::Spherical).unwrap()
}

#[test]
fn finds_the_hcn_isomerisation_transition_state_and_its_endpoints() {
    // A rough guess: H bridging C and N.
    let guess = Molecule::from_angstrom(
        &[
            ("H", [1.1, 0.0, 0.5]),
            ("C", [0.0, 0.0, 0.0]),
            ("N", [0.0, 0.0, 1.17]),
        ],
        0,
    )
    .unwrap();
    let basis = hcn_basis(&guess);
    let ts = optimize_saddle(&guess, &basis, &tight(), &SaddleOptions::default(), None).unwrap();
    println!(
        "TS: E = {:.8}, {} steps, {} gradient evaluations, frequencies {:.1?}",
        ts.energy, ts.steps, ts.evaluations, ts.frequencies
    );
    assert!(ts.converged);
    assert!(
        ts.frequencies[0] < -500.0,
        "need one large imaginary frequency"
    );
    assert!(ts.frequencies[1] > 0.0, "only one imaginary frequency");

    // Downhill along ± the reaction mode: one side must give HCN, the other HNC.
    let mode = ts.reaction_mode.clone().unwrap();
    let norm = mode.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut ends = Vec::new();
    for sign in [1.0, -1.0] {
        let mut m = ts.molecule.clone();
        for (i, a) in m.atoms.iter_mut().enumerate() {
            for k in 0..3 {
                a.position[k] += sign * 0.3 * mode[3 * i + k] / norm;
            }
        }
        let opt = optimize_geometry(&m, &basis, &tight(), &OptimizeOptions::default()).unwrap();
        assert!(opt.converged);
        let (h, c, n) = (
            opt.molecule.atoms[0].position,
            opt.molecule.atoms[1].position,
            opt.molecule.atoms[2].position,
        );
        let bonded_to_c = distance(h, c) < distance(h, n);
        ends.push((bonded_to_c, opt.energy));
    }
    assert_ne!(
        ends[0].0, ends[1].0,
        "both sides relaxed to the same isomer"
    );
    let (e_hcn, e_hnc) = if ends[0].0 {
        (ends[0].1, ends[1].1)
    } else {
        (ends[1].1, ends[0].1)
    };
    let kcal = 627.509_474;
    println!(
        "barrier {:.2} kcal/mol, HNC − HCN {:.2} kcal/mol",
        (ts.energy - e_hcn) * kcal,
        (e_hnc - e_hcn) * kcal
    );
    assert!(e_hnc > e_hcn, "HCN is the more stable isomer");
    assert!(ts.energy > e_hnc);
}

#[test]
fn relaxes_inside_a_field_with_rigid_body_motion_frozen() {
    let (mol, basis) = water();
    let charges = vec![(1.0, [0.0, 0.0, 5.0]), (-1.0, [0.0, 0.0, -5.0])];
    let opts = OptimizeOptions {
        external_charges: charges.clone(),
        freeze_rigid_body: true,
        ..Default::default()
    };
    let opt = optimize_geometry(&mol, &basis, &tight(), &opts).unwrap();
    assert!(opt.converged);
    // Steps have no translational component, so the centroid stays put ...
    let centroid = |m: &Molecule| {
        let n = m.atoms.len() as f64;
        [0, 1, 2].map(|k| m.atoms.iter().map(|a| a.position[k]).sum::<f64>() / n)
    };
    let (c0, c1) = (centroid(&mol), centroid(&opt.molecule));
    let drift =
        ((c0[0] - c1[0]).powi(2) + (c0[1] - c1[1]).powi(2) + (c0[2] - c1[2]).powi(2)).sqrt();
    // ... and relaxing lowered the energy below the vertical (unrelaxed) value.
    let vertical = Rhf::with_external_charges(&mol, &basis, &charges)
        .unwrap()
        .run(&tight())
        .unwrap();
    println!(
        "COM drift {drift:.2e} bohr; relaxation energy {:.3e} Eh",
        opt.energy - vertical.energy
    );
    assert!(drift < 1e-10);
    assert!(opt.energy < vertical.energy);
}

#[test]
fn harris_energy_is_second_order_in_the_density_error() {
    let (mol, basis) = water();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let exact = rhf.run(&tight()).unwrap();
    let x = rhf.orthogonalizer(1e-8);
    // A density from a nearby geometry: a realistic, first-order-wrong guess.
    let mut moved = mol.clone();
    moved.atoms[1].position[1] += 0.05;
    let other = Rhf::new(&moved, &basis.with_geometry(&moved))
        .unwrap()
        .run(&tight())
        .unwrap();
    let mut errs = Vec::new();
    for t in [1.0, 0.5, 0.25] {
        let p0 = &exact.density + t * (&other.density - &exact.density);
        let (eh, _) = rhf.harris_energy(&p0, &x);
        let e0 = rhf.energy_of_density(&p0);
        errs.push(((eh - exact.energy).abs(), (e0 - exact.energy).abs()));
        println!(
            "t = {t}: |E_Harris − E| = {:.2e}, |E[P0] − E| = {:.2e}",
            errs.last().unwrap().0,
            errs.last().unwrap().1
        );
    }
    // Halving the density error divides the Harris error by ~4 (second order).
    let ratio = errs[1].0 / errs[2].0;
    assert!((3.0..5.5).contains(&ratio), "Harris error ratio {ratio}");
    assert!(errs[0].0 < errs[0].1);
}

#[test]
fn alignment_undoes_a_rigid_motion() {
    let (mol, _) = water();
    let (c, s) = (0.6f64.cos(), 0.6f64.sin());
    let mut moved = mol.clone();
    for a in moved.atoms.iter_mut() {
        let [x, y, z] = a.position;
        // Rotate about z, then about x, then translate.
        let (x1, y1) = (c * x - s * y, s * x + c * y);
        let (y2, z2) = (c * y1 - s * z, s * y1 + c * z);
        a.position = [x1 + 1.3, y2 - 0.7, z2 + 2.1];
    }
    let back = chem_rs::hessian::align_to(&moved, &mol);
    let err = back
        .atoms
        .iter()
        .zip(&mol.atoms)
        .map(|(a, b)| distance(a.position, b.position))
        .fold(0.0, f64::max);
    assert!(err < 1e-12, "alignment error {err:.2e}");
}

#[test]
fn alignment_onto_a_linear_reference_does_not_spin_the_molecule() {
    // Bent HCN aligned onto linear HCN: any spin about the axis fits equally well, and
    // the minimal rotation (none) must be chosen so the bend plane stays put.
    let linear = Molecule::from_angstrom(
        &[
            ("H", [0.0, 0.0, -1.06]),
            ("C", [0.0; 3]),
            ("N", [0.0, 0.0, 1.15]),
        ],
        0,
    )
    .unwrap();
    let mut bent = linear.clone();
    bent.atoms[0].position[0] += 0.05;
    bent.atoms[2].position[0] -= 0.01;
    let out = chem_rs::hessian::align_to(&bent, &linear);
    let rmsd = |m: &Molecule| {
        m.atoms
            .iter()
            .zip(&linear.atoms)
            .map(|(a, b)| distance(a.position, b.position).powi(2))
            .sum::<f64>()
    };
    for a in &out.atoms {
        assert!(
            a.position[1].abs() < 1e-10,
            "bend plane rotated out of xz: {:?}",
            a.position
        );
    }
    assert!(rmsd(&out) <= rmsd(&bent) + 1e-14);
}
