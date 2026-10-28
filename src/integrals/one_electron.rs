//! One-electron integrals: overlap S, kinetic energy T, nuclear attraction V.
//!
//! For one primitive pair with Gaussian product centre P and p = a + b:
//!
//! ```text
//! S_ab = E^{ij}_0 · E^{kl}_0 · E^{mn}_0 · (π/p)^{3/2}
//!
//! T_ab = −½ ⟨a|∇²|b⟩, using per direction
//!        ∂²/∂x² [x_B^j e^{−b x_B²}] = j(j−1) x_B^{j−2} − 2b(2j+1) x_B^j + 4b² x_B^{j+2}
//!
//! V_ab = −Σ_C Z_C (2π/p) Σ_{tuv} E^{ij}_t E^{kl}_u E^{mn}_v R_{tuv}(p, P − C)
//! ```
//!
//! Each `*_cartesian` function returns a row-major `n_cart(a) × n_cart(b)` block.

use std::f64::consts::PI;

use super::hermite::{HermiteE, HermiteR};
use crate::basis::{Shell, cartesian_components};

/// Iterate over all primitive pairs of two shells, giving
/// (combined coefficient, a, b, p, P, [Ex, Ey, Ez]) with E tables built up to (la, lb + extra_j).
fn for_each_primitive_pair(
    sa: &Shell,
    sb: &Shell,
    extra_j: usize,
    mut f: impl FnMut(f64, f64, f64, f64, [f64; 3], &[HermiteE; 3]),
) {
    let (ra, rb) = (sa.center, sb.center);
    for (&a, &ca) in sa.exponents.iter().zip(&sa.coefficients) {
        for (&b, &cb) in sb.exponents.iter().zip(&sb.coefficients) {
            let p = a + b;
            let pc = [0, 1, 2].map(|k| (a * ra[k] + b * rb[k]) / p);
            let e = [0, 1, 2].map(|k| HermiteE::new(sa.l, sb.l + extra_j, a, b, ra[k] - rb[k]));
            f(ca * cb, a, b, p, pc, &e);
        }
    }
}

pub fn overlap_cartesian(sa: &Shell, sb: &Shell) -> Vec<f64> {
    let (ca, cb) = (cartesian_components(sa.l), cartesian_components(sb.l));
    let mut out = vec![0.0; ca.len() * cb.len()];
    for_each_primitive_pair(sa, sb, 0, |c, _a, _b, p, _pc, e| {
        let pref = c * (PI / p).powf(1.5);
        for (i, la) in ca.iter().enumerate() {
            for (j, lb) in cb.iter().enumerate() {
                out[i * cb.len() + j] += pref
                    * e[0].get(la[0], lb[0], 0)
                    * e[1].get(la[1], lb[1], 0)
                    * e[2].get(la[2], lb[2], 0);
            }
        }
    });
    out
}

pub fn kinetic_cartesian(sa: &Shell, sb: &Shell) -> Vec<f64> {
    let (ca, cb) = (cartesian_components(sa.l), cartesian_components(sb.l));
    let mut out = vec![0.0; ca.len() * cb.len()];
    for_each_primitive_pair(sa, sb, 2, |c, _a, b, p, _pc, e| {
        let s1 = (PI / p).sqrt();
        // 1D overlap and 1D kinetic in direction k between powers i and j.
        let s = |k: usize, i: usize, j: usize| e[k].get(i, j, 0) * s1;
        let t = |k: usize, i: usize, j: usize| {
            let lower = if j >= 2 {
                (j * (j - 1)) as f64 * s(k, i, j - 2)
            } else {
                0.0
            };
            -0.5 * (lower - 2.0 * b * (2 * j + 1) as f64 * s(k, i, j)
                + 4.0 * b * b * s(k, i, j + 2))
        };
        for (i, la) in ca.iter().enumerate() {
            for (j, lb) in cb.iter().enumerate() {
                let (sx, sy, sz) = (s(0, la[0], lb[0]), s(1, la[1], lb[1]), s(2, la[2], lb[2]));
                let (tx, ty, tz) = (t(0, la[0], lb[0]), t(1, la[1], lb[1]), t(2, la[2], lb[2]));
                out[i * cb.len() + j] += c * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
            }
        }
    });
    out
}

/// Attraction to a set of point charges `(Z, position)`; returns the
/// (negative) potential-energy matrix block.
pub fn nuclear_cartesian(sa: &Shell, sb: &Shell, charges: &[(f64, [f64; 3])]) -> Vec<f64> {
    let (ca, cb) = (cartesian_components(sa.l), cartesian_components(sb.l));
    let mut out = vec![0.0; ca.len() * cb.len()];
    let mut r = HermiteR::default();
    for_each_primitive_pair(sa, sb, 0, |c, _a, _b, p, pp, e| {
        for &(z, rc) in charges {
            r.compute(
                sa.l + sb.l,
                p,
                [pp[0] - rc[0], pp[1] - rc[1], pp[2] - rc[2]],
            );
            let pref = -z * c * 2.0 * PI / p;
            for (i, la) in ca.iter().enumerate() {
                for (j, lb) in cb.iter().enumerate() {
                    let mut sum = 0.0;
                    for t in 0..=la[0] + lb[0] {
                        for u in 0..=la[1] + lb[1] {
                            for v in 0..=la[2] + lb[2] {
                                sum += e[0].get(la[0], lb[0], t)
                                    * e[1].get(la[1], lb[1], u)
                                    * e[2].get(la[2], lb[2], v)
                                    * r.get(t, u, v);
                            }
                        }
                    }
                    out[i * cb.len() + j] += pref * sum;
                }
            }
        }
    });
    out
}
