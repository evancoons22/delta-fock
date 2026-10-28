//! The Boys function
//!
//! ```text
//! F_m(T) = ∫₀¹ t^{2m} exp(−T t²) dt
//! ```
//!
//! Every Coulomb-type Gaussian integral (nuclear attraction, electron repulsion)
//! reduces to Boys functions of `T = p·|P − C|²`. Two regimes:
//!
//! * **T < 40**: the convergent series
//!   `F_m(T) = e^{−T} Σ_k (2T)^k / [(2m+1)(2m+3)···(2m+2k+1)]`
//!   for the highest `m` needed, then the stable *downward* recursion
//!   `F_{m−1}(T) = (2T·F_m(T) + e^{−T}) / (2m − 1)`.
//! * **T ≥ 40**: the asymptotic value `F_0(T) ≈ ½√(π/T)` (the dropped term
//!   is O(e^{−T}), below double precision) and the *upward* recursion
//!   `F_{m+1}(T) = ((2m+1)·F_m(T) − e^{−T}) / (2T)`.
//!
//! Production codes tabulate F_m on a grid and use a short Taylor expansion
//! instead, which is much faster. That is a good optimisation exercise.

/// Fill `out[0..=m_max]` with F_0(t) ... F_{m_max}(t).
pub fn boys(m_max: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > m_max);
    let exp_t = (-t).exp();

    if t < 40.0 {
        // Series for the highest order.
        let m = m_max as f64;
        let mut term = 1.0 / (2.0 * m + 1.0);
        let mut sum = term;
        for k in 1..400 {
            term *= 2.0 * t / (2.0 * m + 2.0 * k as f64 + 1.0);
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        out[m_max] = exp_t * sum;
        // Downward recursion.
        for m in (0..m_max).rev() {
            out[m] = (2.0 * t * out[m + 1] + exp_t) / (2.0 * m as f64 + 1.0);
        }
    } else {
        out[0] = 0.5 * (std::f64::consts::PI / t).sqrt();
        for m in 0..m_max {
            out[m + 1] = ((2.0 * m as f64 + 1.0) * out[m] - exp_t) / (2.0 * t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boys_at_zero_is_one_over_2m_plus_1() {
        let mut f = [0.0; 9];
        boys(8, 0.0, &mut f);
        for (m, v) in f.iter().enumerate() {
            assert!((v - 1.0 / (2 * m + 1) as f64).abs() < 1e-15);
        }
    }

    #[test]
    fn series_and_asymptotic_agree_at_the_switch() {
        let (mut a, mut b) = ([0.0; 9], [0.0; 9]);
        boys(8, 40.0 - 1e-12, &mut a);
        boys(8, 40.0, &mut b);
        for m in 0..9 {
            assert!(
                ((a[m] - b[m]) / b[m]).abs() < 1e-12,
                "m={m}: {} vs {}",
                a[m],
                b[m]
            );
        }
    }
}
