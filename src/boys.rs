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
//! [`boys`] evaluates these directly and serves as the reference. The two-electron code
//! calls [`BoysTable::eval`], which handles four arguments at once: F_m is tabulated on a
//! grid of spacing 1/16 and expanded around the nearest grid point T₀,
//! `F_m(T) = Σ_k F_{m+k}(T₀) (T₀ − T)^k / k!`. With |T₀ − T| ≤ 1/32, seven terms reach
//! double precision.

use std::sync::LazyLock;

use crate::integrals::simd::{F64x4, LANES};

/// Fill `out[0..=m_max]` with F_0(t) ... F_{m_max}(t).
pub fn boys(m_max: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > m_max);
    if t < T_ASYMPTOTIC {
        boys_series(m_max, t, out);
    } else {
        let exp_t = (-t).exp();
        out[0] = 0.5 * (std::f64::consts::PI / t).sqrt();
        for m in 0..m_max {
            out[m + 1] = ((2.0 * m as f64 + 1.0) * out[m] - exp_t) / (2.0 * t);
        }
    }
}

/// The T < 40 branch of [`boys`].
fn boys_series(m_max: usize, t: f64, out: &mut [f64]) {
    let exp_t = (-t).exp();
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
}

/// Where the asymptotic form takes over.
const T_ASYMPTOTIC: f64 = 40.0;
/// Grid points per unit of T.
const GRID: f64 = 16.0;
const TERMS: usize = 7;
/// Highest order served from the table; higher orders fall back to [`boys`].
const TABLE_M: usize = 16;
const ROW: usize = TABLE_M + TERMS;
const INV_FACTORIAL: [f64; 8] = [
    1.0,
    1.0,
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5040.0,
];

/// F_m on a grid, for vectorised evaluation.
pub struct BoysTable {
    /// `rows[g][m]` = F_m(g / GRID).
    rows: Vec<[f64; ROW]>,
    /// `exp[g]` = exp(−g / GRID).
    exp: Vec<f64>,
}

impl BoysTable {
    /// The shared table (built on first use, in well under a millisecond).
    pub fn get() -> &'static Self {
        static TABLE: LazyLock<BoysTable> = LazyLock::new(|| {
            let n = (T_ASYMPTOTIC * GRID) as usize + 1;
            let t = |g: usize| g as f64 / GRID;
            let rows = (0..n)
                .map(|g| {
                    let mut row = [0.0; ROW];
                    boys_series(ROW - 1, t(g), &mut row);
                    row
                })
                .collect();
            BoysTable {
                rows,
                exp: (0..n).map(|g| (-t(g)).exp()).collect(),
            }
        });
        &TABLE
    }

    /// Fill `out[0..=m_max]` with F_0 ... F_{m_max} of four arguments.
    #[inline]
    pub fn eval(&self, m_max: usize, t: F64x4, out: &mut [F64x4]) {
        let out = &mut out[..=m_max];
        if m_max > TABLE_M {
            return eval_scalar(m_max, t, out);
        }
        let far = t.0.map(|x| x >= T_ASYMPTOTIC);
        if far == [true; LANES] {
            return asymptotic(m_max, t, out);
        }

        // Far lanes are clamped here and overwritten below.
        let tc = F64x4(t.0.map(|x| x.min(T_ASYMPTOTIC)));
        let g = tc.0.map(|x| (x * GRID + 0.5) as usize);
        let d = F64x4::from_fn(|i| g[i] as f64 / GRID) - tc;
        let rows: [&[f64; TERMS]; LANES] =
            g.map(|i| self.rows[i][m_max..m_max + TERMS].try_into().unwrap());
        let mut s = F64x4::ZERO;
        for k in (0..TERMS).rev() {
            let c = F64x4::from_fn(|i| rows[i][k]);
            s = s.mul_add(d, c * F64x4::splat(INV_FACTORIAL[k]));
        }
        out[m_max] = s;
        if m_max > 0 {
            let mut e = F64x4::splat(INV_FACTORIAL[7]);
            for k in (0..7).rev() {
                e = e.mul_add(d, F64x4::splat(INV_FACTORIAL[k]));
            }
            let e = e * F64x4::from_fn(|i| self.exp[g[i]]);
            let t2 = tc + tc;
            for m in (0..m_max).rev() {
                out[m] = t2.mul_add(out[m + 1], e) * F64x4::splat(ODD_RECIPROCAL[m]);
            }
        }

        if far != [false; LANES] {
            let mut asym = [F64x4::ZERO; TABLE_M + 1];
            // Near lanes get a harmless in-range argument.
            let ta = F64x4(t.0.map(|x| x.max(T_ASYMPTOTIC)));
            asymptotic(m_max, ta, &mut asym[..=m_max]);
            for (o, a) in out.iter_mut().zip(&asym) {
                *o = F64x4::from_fn(|i| if far[i] { a.0[i] } else { o.0[i] });
            }
        }
    }
}

/// 1 / (2m + 1).
const ODD_RECIPROCAL: [f64; TABLE_M + 1] = {
    let mut r = [0.0; TABLE_M + 1];
    let mut m = 0;
    while m <= TABLE_M {
        r[m] = 1.0 / (2 * m + 1) as f64;
        m += 1;
    }
    r
};

#[inline]
fn asymptotic(m_max: usize, t: F64x4, out: &mut [F64x4]) {
    let inv = t.recip();
    out[0] = (inv * F64x4::splat(std::f64::consts::FRAC_PI_4)).sqrt();
    if m_max > 0 {
        // Beyond T = 100 the exponential is < 1e-43 and cannot matter.
        let e = if t.0.iter().any(|&x| x < 100.0) {
            F64x4(t.0.map(|x| (-x).exp()))
        } else {
            F64x4::ZERO
        };
        let half = inv * F64x4::splat(0.5);
        for m in 0..m_max {
            out[m + 1] = (F64x4::splat((2 * m + 1) as f64) * out[m] - e) * half;
        }
    }
}

#[cold]
fn eval_scalar(m_max: usize, t: F64x4, out: &mut [F64x4]) {
    let mut f = vec![0.0; m_max + 1];
    for lane in 0..LANES {
        boys(m_max, t.0[lane], &mut f);
        for (o, v) in out.iter_mut().zip(&f) {
            o.0[lane] = *v;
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

    #[test]
    fn table_matches_direct_evaluation() {
        let table = BoysTable::get();
        for m_max in [0, 1, 4, 8, 10, 16, 18] {
            // Lane offsets put near and far arguments in the same batch.
            for step in 0..4000 {
                let t0 = step as f64 * 0.0137;
                let t = F64x4([t0, t0 + 0.031, t0 * 3.0, t0 + 38.0]);
                let mut fast = vec![F64x4::ZERO; m_max + 1];
                table.eval(m_max, t, &mut fast);
                let mut slow = vec![0.0; m_max + 1];
                for lane in 0..LANES {
                    boys(m_max, t.0[lane], &mut slow);
                    for m in 0..=m_max {
                        let rel = (fast[m].0[lane] / slow[m] - 1.0).abs();
                        assert!(rel < 2e-14, "F_{m}({}) rel {rel:e}", t.0[lane]);
                    }
                }
            }
        }
    }
}
