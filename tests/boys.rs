//! Boys function F_m(T) against SciPy's confluent hypergeometric function:
//! F_m(T) = ₁F₁(m + ½; m + 3/2; −T) / (2m + 1).
mod common;

use delta_fock::boys::boys;

#[test]
fn boys_matches_scipy() {
    let refs = common::reference("boys.json");
    let mut f = [0.0; 17];
    let mut worst = 0.0f64;
    for row in refs["values"].as_array().unwrap() {
        let row = common::f64s(row);
        let (m, t, expected) = (row[0] as usize, row[1], row[2]);
        boys(16, t, &mut f);
        let rel = ((f[m] - expected) / expected).abs();
        worst = worst.max(rel);
        assert!(
            rel < 1e-13,
            "F_{m}({t}) = {} but expected {expected} (rel. error {rel:.1e})",
            f[m]
        );
    }
    println!("worst relative error: {worst:.2e}");
}
