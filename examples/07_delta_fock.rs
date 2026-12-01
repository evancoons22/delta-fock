//! Benchmark pure-Rust `DeltaFockModel` inference latency & PyTorch numerical parity,
//! plus native `Rhf::harris_bracket` and `Rhf::run_bracket_gated` on `delta-fock`.
//!
//! Run with:
//!     cargo run --release --example 07_delta_fock

use std::fs;
use std::path::Path;
use std::time::Instant;

use delta_fock::{AngularForm, BasisSet, DeltaFockModel, Molecule, Rhf, ScfOptions};
use faer::Mat;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct ParityFile {
    cases: Vec<ParityCase>,
}

#[derive(Deserialize)]
struct ParityCase {
    name: String,
    n_atoms: usize,
    n_ao: usize,
    pytorch_ms: f64,
    z: Vec<u8>,
    pos_bohr: Vec<[f64; 3]>,
    f_base: Vec<Vec<f64>>,
    s_mat: Vec<Vec<f64>>,
    df_ref: Vec<Vec<f64>>,
}

#[derive(Serialize)]
struct BenchRow {
    name: String,
    n_atoms: usize,
    n_ao: usize,
    pytorch_ms: f64,
    rust_1t_ms: f64,
    rust_mt_ms: f64,
    speedup_1t: f64,
    speedup_mt: f64,
    max_abs_diff_eh: f64,
    rms_diff_eh: f64,
}

fn vec2d_to_mat(v: &[Vec<f64>]) -> Mat<f64> {
    let n = v.len();
    Mat::from_fn(n, n, |i, j| v[i][j])
}

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| {
        "ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet".to_string()
    });
    let fixture_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "ml/results/delta_fock/parity_b3lyp_motifs_dme.json".to_string());
    let out_json = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "ml/results/delta_fock/exp5_rust_inference_bench.json".to_string());

    println!("=== Native Rust DeltaFockNet Inference Benchmark ===");
    let t_load = Instant::now();
    let model = DeltaFockModel::load(&model_path).expect("load .dfnet model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    println!(
        "Loaded {} ({}/{}, use_phys_in={}, cutoff={:.1} bohr) in {:.2} ms\n",
        model_path,
        model.config.method,
        model.config.basis,
        model.config.use_phys_in,
        model.config.cutoff,
        load_ms
    );

    if Path::new(&fixture_path).exists() {
        let pf: ParityFile =
            serde_json::from_str(&fs::read_to_string(&fixture_path).unwrap()).unwrap();
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let n_threads = rayon::current_num_threads();
        println!(
            "{:<18} | {:>3} | {:>3} | {:>10} | {:>10} | {:>10} | {:>8} | {:>10}",
            "Molecule",
            "At",
            "AO",
            "PyTorch ms",
            "Rust 1T ms",
            format!("Rust {n_threads}T ms"),
            "Speedup",
            "Max|diff|"
        );
        println!("{}", "-".repeat(92));

        let mut rows = Vec::new();
        for case in &pf.cases {
            let fb = vec2d_to_mat(&case.f_base);
            let sm = vec2d_to_mat(&case.s_mat);

            // Warm-up + parity check
            let df_rs = model
                .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
                .unwrap();
            let n = df_rs.nrows();
            let mut max_diff = 0.0f64;
            let mut sum_sq = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let d = (df_rs[(i, j)] - case.df_ref[i][j]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    sum_sq += d * d;
                }
            }
            let rms_diff = (sum_sq / ((n * n) as f64)).sqrt();

            // Benchmark 1-thread Rust (median of 5 runs)
            let mut t1s = Vec::new();
            for _ in 0..5 {
                let dt = pool_1t.install(|| {
                    let t0 = Instant::now();
                    let _ = model
                        .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
                        .unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                });
                t1s.push(dt);
            }
            t1s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let rust_1t_ms = t1s[2];

            // Benchmark multi-thread Rust (median of 5 runs)
            let mut tmts = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = model
                    .predict(&case.z, &case.pos_bohr, Some(&fb), Some(&sm))
                    .unwrap();
                tmts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            tmts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let rust_mt_ms = tmts[2];

            let sp_1t = case.pytorch_ms / rust_1t_ms;
            let sp_mt = case.pytorch_ms / rust_mt_ms;
            println!(
                "{:<18} | {:>3} | {:>3} | {:>10.2} | {:>10.2} | {:>10.2} | {:>7.1}x | {:>10.2e}",
                case.name,
                case.n_atoms,
                case.n_ao,
                case.pytorch_ms,
                rust_1t_ms,
                rust_mt_ms,
                sp_mt,
                max_diff
            );
            rows.push(BenchRow {
                name: case.name.clone(),
                n_atoms: case.n_atoms,
                n_ao: case.n_ao,
                pytorch_ms: case.pytorch_ms,
                rust_1t_ms,
                rust_mt_ms,
                speedup_1t: sp_1t,
                speedup_mt: sp_mt,
                max_abs_diff_eh: max_diff,
                rms_diff_eh: rms_diff,
            });
        }

        if let Some(parent) = Path::new(&out_json).parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::json!({
            "model": model_path,
            "load_ms": load_ms,
            "rayon_threads": n_threads,
            "cases": rows,
        });
        fs::write(&out_json, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        println!("\nSaved benchmark JSON -> {out_json}");
    }

    // Native delta-fock Harris-Foulkes bracket demo on benzene/6-31G*
    println!("\n=== Native delta-fock Rhf::harris_bracket Demo (benzene / 6-31G*) ===");
    let mol = Molecule::from_xyz_file("data/molecules/benzene.xyz").unwrap();
    let basis = BasisSet::new(&mol, "6-31g*", AngularForm::Cartesian).unwrap();
    let rhf = Rhf::new(&mol, &basis).unwrap();
    let opts = ScfOptions::default();
    let full = rhf.run(&opts).unwrap();
    let x = rhf.orthogonalizer(opts.lindep_threshold);
    let br = rhf.harris_bracket(&full.fock, &x);
    println!(
        "Full SCF: E = {:.10} Eh ({} Fock builds, {:.1} ms)",
        full.energy,
        full.iterations.len(),
        full.scf_seconds * 1e3
    );
    println!(
        "Single-pass harris_bracket: E_mid = {:.10} Eh (1 Fock build, {:.1} ms, {:.1}x faster than SCF loop, |W| = {:.2e} Eh, |comm| = {:.2e})",
        br.energy_mid,
        br.elapsed_seconds * 1e3,
        full.scf_seconds / br.elapsed_seconds,
        br.bracket_width.abs(),
        br.commutator_frob
    );
}
