//! Where does the time go? A timing breakdown and thread-scaling test on benzene.
//!
//! This is the baseline for later optimisation work (see docs/DESIGN.md §3 and M4).
//!
//! ```text
//! cargo run --release --example 05_performance
//! ```

use std::time::Instant;

use delta_fock::scf::build_jk;
use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};

fn main() -> delta_fock::Result<()> {
    let mol = Molecule::from_xyz_file("data/molecules/benzene.xyz")?;
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!("Benzene (C₆H₆, 42 electrons), {max_threads} hardware threads available\n");
    println!(
        "{:10} {:>4} {:>12} {:>10} {:>10} {:>10} {:>6} {:>10}",
        "basis", "N", "unique ERIs", "1e (s)", "ERI (s)", "SCF (s)", "iter", "JK/iter"
    );
    for name in ["sto-3g", "6-31g", "6-31g*", "cc-pvdz"] {
        let basis = BasisSet::new(&mol, name, AngularForm::Spherical)?;
        let rhf = Rhf::new(&mol, &basis)?;
        let r = rhf.run(&ScfOptions::default())?;
        let (t1, t2) = rhf.integrals.timings;
        println!(
            "{name:10} {:4} {:12} {t1:10.3} {t2:10.3} {:10.3} {:6} {:10.4}",
            basis.n_basis,
            rhf.integrals.eri.n_unique(),
            r.scf_seconds,
            r.iterations.len(),
            r.scf_seconds / r.iterations.len() as f64
        );
        assert!(r.converged);
    }

    println!("\nThread scaling for benzene/6-31G* (ERI evaluation and one J/K build):");
    let basis = BasisSet::new(&mol, "6-31g*", AngularForm::Spherical)?;
    let rhf = Rhf::new(&mol, &basis)?;
    let density = rhf.run(&ScfOptions::default())?.density;
    println!(
        "{:>8} {:>10} {:>9} {:>10} {:>9}",
        "threads", "ERI (s)", "speedup", "J/K (s)", "speedup"
    );
    let mut base = (0.0, 0.0);
    let mut threads = 1;
    while threads <= max_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (t_eri, t_jk) = pool.install(|| {
            let t = Instant::now();
            let eri = delta_fock::integrals::compute_eri(&basis);
            let t_eri = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let _ = build_jk(&eri, &density);
            (t_eri, t.elapsed().as_secs_f64())
        });
        if threads == 1 {
            base = (t_eri, t_jk);
        }
        println!(
            "{threads:8} {t_eri:10.3} {:9.2} {t_jk:10.3} {:9.2}",
            base.0 / t_eri,
            base.1 / t_jk
        );
        threads *= 2;
    }
    println!(
        "\nCompare with PySCF on the same machine: python scripts/pyscf_timing.py (targets: docs/DESIGN.md §7.4)."
    );
    Ok(())
}
