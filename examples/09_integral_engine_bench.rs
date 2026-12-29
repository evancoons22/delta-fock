//! End-to-end benchmark of the integral engine: ERIs, J/K builds and the analytic gradient.
//!
//! Uses only API that predates the batched engine, so the same file runs on older commits.
//! See docs/research/2026-12-24-batched-simd-integral-engine.md.
//!
//! ```text
//! cargo run --release --example 09_integral_engine_bench -- <out.json> [--save DIR | --check DIR] [name/basis ...]
//! ```
//!
//! Trailing `name/basis` arguments restrict the run to those cases. `--save` writes every ERI and gradient component to DIR; `--check` compares with them.

use std::time::Instant;

use delta_fock::gradient::rhf_gradient;
use delta_fock::scf::build_jk;
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};
use serde_json::json;

/// Stop repeating a case after this many seconds or this many passes.
const BUDGET_S: f64 = 4.0;
const MAX_PASSES: usize = 7;

/// Best and median in milliseconds.
fn stats(mut t: Vec<f64>) -> (f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[0] * 1e3, t[t.len() / 2] * 1e3)
}

fn max_diff(path: &str, now: &[f64]) -> f64 {
    let bytes = std::fs::read(path).expect("reference file (run --save first)");
    assert_eq!(bytes.len(), 8 * now.len());
    let (values, _) = bytes.as_chunks::<8>();
    values
        .iter()
        .zip(now)
        .map(|(b, v)| (f64::from_le_bytes(*b) - v).abs())
        .fold(0.0, f64::max)
}

fn save(path: &str, v: &[f64]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("write reference");
}

fn main() -> delta_fock::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args
        .first()
        .expect("usage: <out.json> [--save|--check DIR]");
    let mode = args.get(1).map(String::as_str);
    let dir = args.get(2).cloned().unwrap_or_default();
    let cases = [
        ("h2o", "cc-pvdz"),
        ("formaldehyde", "6-31g*"),
        ("ethanol", "6-31g*"),
        ("propane", "cc-pvdz"),
        ("benzene", "6-31g"),
        ("benzene", "6-31g*"),
        ("benzene", "cc-pvdz"),
    ];
    let only: Vec<&String> = args.iter().skip(3).collect();
    let mut rows = Vec::new();
    println!(
        "{:22} {:>4} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "best, ms", "N", "threads", "ERI", "J/K", "SCF", "gradient", "E+grad"
    );
    for (name, basis_name) in cases {
        if !only.is_empty() && !only.contains(&&format!("{name}/{basis_name}")) {
            continue;
        }
        let mol = Molecule::from_xyz_file(format!("data/molecules/{name}.xyz"))?;
        let basis = BasisSet::new(&mol, basis_name, AngularForm::Spherical)?;
        for threads in [1, 8] {
            // One thread only where the pre-batching engine finishes in seconds.
            if threads == 1 && basis.n_basis > 60 {
                continue;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| -> delta_fock::Result<()> {
                let mut t: [Vec<f64>; 5] = Default::default();
                let start = Instant::now();
                let (rhf, r, g) = loop {
                    let t0 = Instant::now();
                    let rhf = Rhf::new(&mol, &basis)?;
                    let t1 = Instant::now();
                    let r = rhf.run(&ScfOptions::default())?;
                    let t2 = Instant::now();
                    let g = rhf_gradient(&rhf, &r);
                    let t3 = Instant::now();
                    std::hint::black_box(build_jk(&rhf.integrals.eri, &r.density));
                    t[0].push(rhf.integrals.timings.1);
                    t[1].push(t3.elapsed().as_secs_f64());
                    t[2].push((t2 - t1).as_secs_f64());
                    t[3].push((t3 - t2).as_secs_f64());
                    t[4].push((t3 - t0).as_secs_f64());
                    if t[0].len() == MAX_PASSES || start.elapsed().as_secs_f64() > BUDGET_S {
                        break (rhf, r, g);
                    }
                };
                let passes = t[0].len();
                let [eri, jk, scf, grad, total] = t.map(stats);
                println!(
                    "{:22} {:4} {threads:8} {:9.2} {:9.3} {:9.2} {:9.2} {:9.2}",
                    format!("{name}/{basis_name}"),
                    basis.n_basis,
                    eri.0,
                    jk.0,
                    scf.0,
                    grad.0,
                    total.0
                );
                let ms = |(b, m): (f64, f64)| json!({"best_ms": b, "median_ms": m});
                let mut row = json!({
                    "molecule": name, "basis": basis_name, "n_basis": basis.n_basis,
                    "threads": threads, "passes": passes, "energy": r.energy, "scf_iterations": r.iterations.len(),
                    "eri": ms(eri), "jk": ms(jk), "scf": ms(scf), "gradient": ms(grad),
                    "energy_and_gradient": ms(total),
                });
                let stem = format!("{dir}/{name}_{}", basis_name.replace('*', "s"));
                let flat: Vec<f64> = g.iter().flatten().copied().collect();
                let files = [("eri", rhf.integrals.eri.packed()), ("grad", &flat[..])];
                for (what, v) in files {
                    match mode {
                        Some("--save") if threads == 8 => save(&format!("{stem}.{what}"), v),
                        Some("--check") => {
                            let d = max_diff(&format!("{stem}.{what}"), v);
                            println!("    max |Δ{what}| = {d:.2e}");
                            row[format!("max_abs_diff_{what}")] = json!(d);
                        }
                        _ => {}
                    }
                }
                rows.push(row);
                Ok(())
            })?;
        }
    }
    std::fs::write(out, serde_json::to_string_pretty(&rows).unwrap() + "\n").unwrap();
    Ok(())
}
