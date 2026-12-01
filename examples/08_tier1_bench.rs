//! Reproducible before/after benchmark for the Tier 1 Rust optimizations.
//!
//! Run with:
//!     cargo run --release --example 08_tier1_bench -- before
//!     cargo run --release --example 08_tier1_bench -- after

use std::fs;
use std::path::Path;
use std::time::Instant;

use delta_fock::integrals::compute_eri;
use delta_fock::response::{charge_response_with_densities, stability};
use delta_fock::saddle::{SaddleOptions, optimize_saddle};
use delta_fock::{AngularForm, BasisSet, DeltaFockModel, InitialGuess, Molecule, Rhf, ScfOptions};
use faer::Mat;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct ParityFile {
    cases: Vec<ParityCase>,
}

#[derive(Deserialize)]
struct ParityCase {
    #[allow(dead_code)]
    name: String,
    z: Vec<u8>,
    pos_bohr: Vec<[f64; 3]>,
    f_base: Vec<Vec<f64>>,
    s_mat: Vec<Vec<f64>>,
    df_ref: Vec<Vec<f64>>,
}

fn median_ms(iters: usize, mut f: impl FnMut()) -> f64 {
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[iters / 2]
}

fn vec2d_to_mat(v: &[Vec<f64>]) -> Mat<f64> {
    let n = v.len();
    Mat::from_fn(n, n, |i, j| v[i][j])
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let tag = std::env::args().nth(1).unwrap_or_else(|| "run".to_string());
    let out_path = format!("ml/results/performance/tier1_rust_{tag}.json");

    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let n_threads = rayon::current_num_threads();

    // 1. ERI evaluation (HermiteR + x86-64-v3)
    let form = Molecule::from_xyz_file("data/molecules/formaldehyde.xyz")?;
    let form_basis = BasisSet::new(&form, "6-31g*", AngularForm::Spherical)?;
    let _ = compute_eri(&form_basis); // warm-up
    let eri_form_1t_ms = pool_1t.install(|| {
        median_ms(5, || {
            let _ = compute_eri(&form_basis);
        })
    });
    let eri_form_mt_ms = median_ms(5, || {
        let _ = compute_eri(&form_basis);
    });

    let benz = Molecule::from_xyz_file("data/molecules/benzene.xyz")?;
    let benz_basis = BasisSet::new(&benz, "6-31g*", AngularForm::Spherical)?;
    let eri_benz_mt_ms = median_ms(3, || {
        let _ = compute_eri(&benz_basis);
    });

    // 2. Response: stability() and charge_response_with_densities() (shared MoEri + sym_eigenvalues)
    let rhf_form = Rhf::new(&form, &form_basis)?;
    let scf_tight = ScfOptions {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-9,
        ..Default::default()
    };
    let res_form = rhf_form.run(&scf_tight)?;
    let (s_eig, t_eig) = stability(&rhf_form, &res_form)?;
    let stability_form_1t_ms = pool_1t.install(|| {
        median_ms(5, || {
            let _ = stability(&rhf_form, &res_form).unwrap();
        })
    });
    let stability_form_mt_ms = median_ms(5, || {
        let _ = stability(&rhf_form, &res_form).unwrap();
    });

    let pts: Vec<[f64; 3]> = (0..12)
        .map(|k| {
            let th = (k as f64) * std::f64::consts::TAU / 12.0;
            [5.0 * th.cos(), 5.0 * th.sin(), 1.5]
        })
        .collect();
    let (resp0, _) = charge_response_with_densities(&rhf_form, &res_form, &pts)?;
    let charge_resp_form_1t_ms = pool_1t.install(|| {
        median_ms(5, || {
            let _ = charge_response_with_densities(&rhf_form, &res_form, &pts).unwrap();
        })
    });

    // 3. Rhf::clone() (Arc<EriTensor>) + repeated warm SCF (cached orthogonalizer X)
    let rhf_benz = Rhf::new(&benz, &benz_basis)?;
    let res_benz = rhf_benz.run(&ScfOptions::default())?;
    let rhf_clone_benz_8x_ms = median_ms(5, || {
        let clones: Vec<Rhf> = (0..8).map(|_| rhf_benz.clone()).collect();
        std::hint::black_box(&clones);
    });

    let warm_opts = ScfOptions {
        guess: InitialGuess::Density(res_form.density.clone()),
        energy_tolerance: 1e-10,
        gradient_tolerance: 1e-8,
        ..Default::default()
    };
    let warm_scf_form_20x_1t_ms = pool_1t.install(|| {
        median_ms(5, || {
            for _ in 0..20 {
                let r = rhf_form.run(&warm_opts).unwrap();
                std::hint::black_box(r.energy);
            }
        })
    });

    // 4. Saddle search (HCN/6-31G, uses initial + final numerical_hessian)
    let hcn_guess = Molecule::from_angstrom(
        &[
            ("H", [1.1, 0.0, 0.5]),
            ("C", [0.0, 0.0, 0.0]),
            ("N", [0.0, 0.0, 1.17]),
        ],
        0,
    )?;
    let hcn_basis = BasisSet::new(&hcn_guess, "6-31g", AngularForm::Spherical)?;
    let mut ts_energy = 0.0;
    let mut ts_steps = 0;
    let mut ts_evals = 0;
    let mut ts_freq0 = 0.0;
    let saddle_hcn_mt_ms = median_ms(3, || {
        let ts = optimize_saddle(
            &hcn_guess,
            &hcn_basis,
            &scf_tight,
            &SaddleOptions::default(),
            None,
        )
        .unwrap();
        assert!(ts.converged);
        ts_energy = ts.energy;
        ts_steps = ts.steps;
        ts_evals = ts.evaluations;
        ts_freq0 = ts.frequencies[0];
    });

    // Embedded HCN saddle search (exercises align_to + predicted step)
    let emb_opts = SaddleOptions {
        external_charges: vec![(0.25, [0.0, 0.0, 6.0]), (-0.25, [0.0, 0.0, -5.0])],
        ..Default::default()
    };
    let mut emb_energy = 0.0;
    let mut emb_steps = 0;
    let mut emb_evals = 0;
    let saddle_hcn_emb_mt_ms = median_ms(3, || {
        let ts = optimize_saddle(&hcn_guess, &hcn_basis, &scf_tight, &emb_opts, None).unwrap();
        assert!(ts.converged);
        emb_energy = ts.energy;
        emb_steps = ts.steps;
        emb_evals = ts.evaluations;
    });

    // 5. DeltaFockModel inference (parity_b3lyp_motifs_dme.json)
    let model = DeltaFockModel::load("ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet")?;
    let pf: ParityFile = serde_json::from_str(&fs::read_to_string(
        "ml/results/delta_fock/parity_b3lyp_motifs_dme.json",
    )?)?;
    let case = &pf.cases[0];
    let fb = vec2d_to_mat(&case.f_base);
    let sm = vec2d_to_mat(&case.s_mat);
    let df_rs = model.predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))?;
    let mut df_max_diff = 0.0f64;
    for i in 0..df_rs.nrows() {
        for j in 0..df_rs.ncols() {
            df_max_diff = df_max_diff.max((df_rs[(i, j)] - case.df_ref[i][j]).abs());
        }
    }
    let delta_fock_dme_1t_ms = pool_1t.install(|| {
        median_ms(11, || {
            let _ = model
                .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
                .unwrap();
        })
    });
    let delta_fock_dme_mt_ms = median_ms(11, || {
        let _ = model
            .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
            .unwrap();
    });

    let payload = json!({
        "tag": tag,
        "rayon_threads": n_threads,
        "eri_formaldehyde_631gs_1t_ms": eri_form_1t_ms,
        "eri_formaldehyde_631gs_mt_ms": eri_form_mt_ms,
        "eri_benzene_631gs_mt_ms": eri_benz_mt_ms,
        "stability_formaldehyde_631gs_1t_ms": stability_form_1t_ms,
        "stability_formaldehyde_631gs_mt_ms": stability_form_mt_ms,
        "stability_singlet_eig": s_eig,
        "stability_triplet_eig": t_eig,
        "charge_response_formaldehyde_631gs_1t_ms": charge_resp_form_1t_ms,
        "charge_response_lowest_eig": resp0.lowest_orbital_hessian_eigenvalue,
        "rhf_clone_benzene_8x_ms": rhf_clone_benz_8x_ms,
        "warm_scf_formaldehyde_20x_1t_ms": warm_scf_form_20x_1t_ms,
        "saddle_hcn_631g_mt_ms": saddle_hcn_mt_ms,
        "saddle_hcn_energy": ts_energy,
        "saddle_hcn_steps": ts_steps,
        "saddle_hcn_evals": ts_evals,
        "saddle_hcn_freq0": ts_freq0,
        "saddle_hcn_embedded_mt_ms": saddle_hcn_emb_mt_ms,
        "saddle_hcn_embedded_energy": emb_energy,
        "saddle_hcn_embedded_steps": emb_steps,
        "saddle_hcn_embedded_evals": emb_evals,
        "delta_fock_dme_1t_ms": delta_fock_dme_1t_ms,
        "delta_fock_dme_mt_ms": delta_fock_dme_mt_ms,
        "delta_fock_dme_max_diff_eh": df_max_diff,
        "benzene_energy_eh": res_benz.energy,
    });

    if let Some(parent) = Path::new(&out_path).parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&payload)?)?;
    println!("{}", serde_json::to_string_pretty(&payload)?);
    println!("Wrote {out_path}");
    Ok(())
}
