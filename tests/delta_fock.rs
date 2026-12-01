//! Tests for native Harris–Foulkes bracketing (`Rhf::harris_bracket`,
//! `Rhf::run_bracket_gated`) and pure-Rust `DeltaFockModel` inference parity.

use std::path::Path;

use delta_fock::{AngularForm, BasisSet, DeltaFockModel, Molecule, Rhf, ScfOptions};
use faer::Mat;
use serde::Deserialize;

#[test]
fn harris_bracket_invariants_and_exact_stationary_point() {
    let mol = Molecule::from_xyz_file("data/molecules/h2o.xyz").unwrap();
    let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let opts = ScfOptions {
        gradient_tolerance: 1e-10,
        ..Default::default()
    };
    let scf = rhf.run(&opts).unwrap();
    let x = rhf.orthogonalizer(opts.lindep_threshold);

    // 1. At the exact converged Fock matrix, E_var == E_H == E_mid == E_SCF and commutator ~ 0.
    let br_exact = rhf.harris_bracket(&scf.fock, &x);
    assert!((br_exact.energy_var - scf.energy).abs() < 1e-11);
    assert!((br_exact.energy_harris - scf.energy).abs() < 1e-11);
    assert!((br_exact.energy_mid - scf.energy).abs() < 1e-11);
    assert!(br_exact.bracket_width.abs() < 1e-11);
    assert!(br_exact.commutator_frob < 1e-8);
    assert!(br_exact.pt2_estimate_eh < 1e-15);

    // 2. At a non-converged GWH guess Fock, E_var >= E_SCF (variational bound) and
    //    commutator + PT2 estimate are strictly positive.
    let h = &rhf.integrals.core_hamiltonian;
    let s = &rhf.integrals.overlap;
    let n = h.nrows();
    let f_gwh = Mat::from_fn(n, n, |i, j| {
        if i == j {
            h[(i, i)]
        } else {
            0.875 * (h[(i, i)] + h[(j, j)]) * s[(i, j)]
        }
    });
    let br_gwh = rhf.harris_bracket(&f_gwh, &x);
    assert!(br_gwh.energy_var >= scf.energy - 1e-12);
    assert!(br_gwh.commutator_frob > 1e-2);
    assert!(br_gwh.pt2_estimate_eh > 1e-3);

    // 3. run_bracket_gated accepts converged Fock in 1 Fock build and falls back on GWH.
    let gated_ok = rhf.run_bracket_gated(&scf.fock, 1e-3, 1e-2, &opts).unwrap();
    assert!(!gated_ok.fell_back);
    assert_eq!(gated_ok.fock_builds, 1);
    assert!((gated_ok.energy - scf.energy).abs() < 1e-11);

    let gated_fb = rhf.run_bracket_gated(&f_gwh, 1e-4, 1e-4, &opts).unwrap();
    assert!(gated_fb.fell_back);
    assert!(gated_fb.fock_builds > 1);
    assert!((gated_fb.energy - scf.energy).abs() < 1e-10);
}

#[derive(Deserialize)]
struct ParityFile {
    cases: Vec<ParityCase>,
}

#[derive(Deserialize)]
struct ParityCase {
    name: String,
    z: Vec<u8>,
    pos_bohr: Vec<[f64; 3]>,
    f_base: Vec<Vec<f64>>,
    s_mat: Vec<Vec<f64>>,
    df_ref: Vec<Vec<f64>>,
}

fn vec2d_to_mat(v: &[Vec<f64>]) -> Mat<f64> {
    let n = v.len();
    Mat::from_fn(n, n, |i, j| v[i][j])
}

fn check_parity(model_path: &Path, fixture_path: &Path) {
    let model = DeltaFockModel::load(model_path).unwrap();
    let pf: ParityFile =
        serde_json::from_str(&std::fs::read_to_string(fixture_path).unwrap()).unwrap();

    for case in &pf.cases {
        let fb = vec2d_to_mat(&case.f_base);
        let sm = vec2d_to_mat(&case.s_mat);
        let df_rs = model
            .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
            .unwrap();
        let n = df_rs.nrows();
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let d = (df_rs[(i, j)] - case.df_ref[i][j]).abs();
                if d > max_diff {
                    max_diff = d;
                }
                // Check exact symmetry
                assert!((df_rs[(i, j)] - df_rs[(j, i)]).abs() < 1e-12);
            }
        }
        assert!(
            max_diff < 5e-5,
            "Rust vs PyTorch mismatch on {} (n_ao={n}): max_diff={max_diff:.3e}",
            case.name
        );
    }
}

#[test]
fn rust_delta_fock_matches_pytorch_checkpoint() {
    // Always verify against the committed motif-trained B3LYP/def2-SVP DF-JXC0 checkpoint.
    check_parity(
        Path::new("ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet"),
        Path::new("ml/results/delta_fock/parity_b3lyp_motifs_dme.json"),
    );

    // Also verify against the optional 7-molecule (up to 246-AO caffeine) local fixture when present.
    let extra_model = Path::new("ml/runs/delta_fock_b3lyp_rings_dfjxc0.dfnet");
    let extra_fix = Path::new("ml/runs/parity_b3lyp_dfjxc0.json");
    if extra_model.exists() && extra_fix.exists() {
        check_parity(extra_model, extra_fix);
    }
}

#[test]
fn disconnected_molecules_cross_an_edge_batch() {
    let dir = Path::new("ml/results/delta_fock");
    let model = DeltaFockModel::load(dir.join("delta_fock_b3lyp_motifs_dfjxc0.dfnet")).unwrap();
    let fixture: ParityFile =
        serde_json::from_slice(&std::fs::read(dir.join("parity_b3lyp_motifs_dme.json")).unwrap())
            .unwrap();
    let case = &fixture.cases[0];
    // Three copies exceed one radial batch. Their separation makes each
    // diagonal block an independent PyTorch reference.
    let z = case.z.repeat(3);
    let mut positions = Vec::new();
    for copy in 0..3 {
        positions.extend(
            case.pos_bohr
                .iter()
                .map(|&[x, y, z]| [x + 32.0 * copy as f64, y, z]),
        );
    }
    let block = case.df_ref.len();
    let repeat_blocks = |values: &[Vec<f64>]| {
        Mat::from_fn(3 * block, 3 * block, |i, j| {
            if i / block == j / block {
                values[i % block][j % block]
            } else {
                0.0
            }
        })
    };
    let result = model
        .predict(
            &z,
            &positions,
            Some(&repeat_blocks(&case.f_base)),
            Some(&repeat_blocks(&case.s_mat)),
        )
        .unwrap();
    let reference = repeat_blocks(&case.df_ref);
    for j in 0..result.ncols() {
        for i in 0..result.nrows() {
            assert!((result[(i, j)] - reference[(i, j)]).abs() < 5e-5);
        }
    }
}

#[test]
fn message_passing_without_neighbors_matches_isolated_atoms() {
    let model =
        DeltaFockModel::load("ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet").unwrap();
    let predict = |z: &[u8], pos: &[[f64; 3]]| {
        let n = 5 * z.len(); // def2-SVP hydrogen
        model
            .predict(z, pos, Some(&Mat::zeros(n, n)), Some(&Mat::identity(n, n)))
            .unwrap()
    };
    let atom = predict(&[1], &[[0.; 3]]);
    let pair = predict(&[1, 1], &[[0.; 3], [20., 0., 0.]]);
    for j in 0..pair.ncols() {
        for i in 0..pair.nrows() {
            let expected = if i / 5 == j / 5 {
                atom[(i % 5, j % 5)]
            } else {
                0.
            };
            assert!((pair[(i, j)] - expected).abs() < 1e-6);
        }
    }
}
