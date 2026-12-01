//! Generate a machine-learning dataset of distorted geometries labelled with RHF
//! energies and analytic gradients.
//!
//! ```text
//! cargo run --release --bin gen_dataset -- data/molecules/h2o.xyz 6-31g \
//!     --n 4000 --n-ood 500 --out data/ml/h2o_6-31g
//! ```
//!
//! Writes `<out>.jsonl` (one geometry per line; bohr, hartree, hartree/bohr) and
//! `<out>.meta.json` (the optimised reference geometry and the BFGS baseline cost).
//!
//! Splits:
//! * `train` / `test`: noise width σ log-uniform in [sigma-min, sigma-max]; every
//!   tenth sample is held out as `test`.
//! * `ood`: σ uniform in [sigma-max, ood-max], *larger than anything in training*, to
//!   measure generalisation to unfamiliar configurations.

use std::io::Write;
use std::process::ExitCode;

use delta_fock::molecule::Molecule;
use delta_fock::optimize::{OptimizeOptions, optimize_geometry, single_point};
use delta_fock::sample::{Rng, distort};
use delta_fock::{AngularForm, BasisSet, ScfOptions};
use rayon::prelude::*;
use serde_json::json;

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn positions(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms.iter().map(|a| a.position).collect()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args[0].starts_with("--") {
        eprintln!(
            "usage: gen_dataset <molecule.xyz> <basis> [--n N] [--n-ood N] [--sigma-min S] \
             [--sigma-max S] [--ood-max S] [--min-ratio R] [--max-ratio R] [--energy-cap E] \
             [--seed K] [--out PREFIX]"
        );
        return ExitCode::FAILURE;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> delta_fock::Result<()> {
    let n: usize = arg(args, "--n", 4000);
    let n_ood: usize = arg(args, "--n-ood", 500);
    let sigma_min: f64 = arg(args, "--sigma-min", 0.01);
    let sigma_max: f64 = arg(args, "--sigma-max", 0.30);
    let ood_max: f64 = arg(args, "--ood-max", 0.45);
    let min_ratio: f64 = arg(args, "--min-ratio", 0.6);
    let max_ratio: f64 = arg(args, "--max-ratio", 1.7);

    let seed: u64 = arg(args, "--seed", 0);
    let out: String = arg(args, "--out", "data/ml/dataset".to_string());

    let start = Molecule::from_xyz_file(&args[0])?;
    let basis = BasisSet::new(&start, &args[1], AngularForm::Spherical)?;
    // Distorting every atom costs energy in proportion to the number of atoms.
    let energy_cap: f64 = arg(args, "--energy-cap", 0.1 * start.atoms.len() as f64);
    let scf = ScfOptions::default();

    // The reference structure is the RHF minimum, so σ measures distance from equilibrium.
    let opt = optimize_geometry(&start, &basis, &scf, &OptimizeOptions::default())?;
    if !opt.converged {
        delta_fock::bail!("reference optimisation did not converge");
    }
    let reference = opt.molecule.clone();
    eprintln!(
        "reference minimum: E = {:.10} Eh after {} evaluations",
        opt.energy, opt.evaluations
    );

    // Sample sequentially (reproducible), evaluate in parallel.
    let mut rng = Rng::new(seed);
    let mut jobs: Vec<(&str, f64, Molecule)> = Vec::with_capacity(n + n_ood);
    for i in 0..n {
        let sigma = rng.log_uniform(sigma_min, sigma_max);
        let split = if i % 10 == 9 { "test" } else { "train" };
        jobs.push((
            split,
            sigma,
            distort(&reference, sigma, min_ratio, max_ratio, &mut rng),
        ));
    }
    for _ in 0..n_ood {
        let sigma = sigma_max + rng.uniform() * (ood_max - sigma_max);
        jobs.push((
            "ood",
            sigma,
            distort(&reference, sigma, min_ratio, max_ratio, &mut rng),
        ));
    }

    let t0 = std::time::Instant::now();
    let z: Vec<u32> = reference.atoms.iter().map(|a| a.z).collect();
    let lines: Vec<Option<String>> = jobs
        .par_iter()
        .map(|(split, sigma, mol)| {
            let p = single_point(mol, &basis, &scf, None).ok()?;
            if p.energy - opt.energy > energy_cap {
                return None;
            }
            Some(
                json!({
                    "split": split, "sigma": sigma, "z": z,
                    "pos": positions(mol), "energy": p.energy, "grad": p.gradient,
                })
                .to_string(),
            )
        })
        .collect();
    let kept: Vec<&String> = lines.iter().flatten().collect();
    let seconds = t0.elapsed().as_secs_f64();
    eprintln!(
        "{} of {} geometries kept ({} SCF failures or above the energy cap), {:.1} s, {:.1} ms per evaluation",
        kept.len(),
        jobs.len(),
        jobs.len() - kept.len(),
        seconds,
        1e3 * seconds / jobs.len() as f64
    );

    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir).map_err(|e| delta_fock::Error(e.to_string()))?;
    }
    let io = |e: std::io::Error| delta_fock::Error(e.to_string());
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.jsonl")).map_err(io)?);
    for line in &kept {
        writeln!(f, "{line}").map_err(io)?;
    }
    let meta = json!({
        "molecule": args[0], "basis": basis.name, "charge": reference.charge, "z": z,
        "reference_pos": positions(&reference), "reference_energy": opt.energy,
        "bfgs_evaluations_from_input": opt.evaluations,
        "sigma_min": sigma_min, "sigma_max": sigma_max, "ood_max": ood_max,
        "min_ratio": min_ratio, "max_ratio": max_ratio, "energy_cap": energy_cap, "seed": seed,
        "seconds_per_evaluation": seconds / jobs.len() as f64,
        "units": "bohr, hartree, hartree/bohr",
    });
    std::fs::write(
        format!("{out}.meta.json"),
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .map_err(io)?;
    eprintln!("wrote {out}.jsonl and {out}.meta.json");
    Ok(())
}
