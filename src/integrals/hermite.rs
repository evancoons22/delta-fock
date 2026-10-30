//! McMurchie–Davidson building blocks.
//!
//! **Gaussian product theorem.** Two Gaussians on centres A and B multiply into
//! one Gaussian on P = (aA + bB)/p, with p = a + b:
//!
//! ```text
//! exp(−a x_A²) · exp(−b x_B²) = exp(−μ X_AB²) · exp(−p x_P²),   μ = ab/p
//! ```
//!
//! **Hermite expansion (E coefficients).** The polynomial part of the product is
//! expanded in Hermite Gaussians Λ_t = (∂/∂P_x)^t exp(−p x_P²):
//!
//! ```text
//! x_A^i x_B^j exp(−a x_A²) exp(−b x_B²) = Σ_{t=0}^{i+j} E^{ij}_t Λ_t
//! ```
//!
//! The coefficients follow from the recurrences (Helgaker, Jørgensen & Olsen, eq. 9.5.6–7):
//!
//! ```text
//! E^{00}_0     = exp(−μ X_AB²)
//! E^{i+1,j}_t  = 1/(2p) E^{ij}_{t−1} + X_PA E^{ij}_t + (t+1) E^{ij}_{t+1}
//! E^{i,j+1}_t  = 1/(2p) E^{ij}_{t−1} + X_PB E^{ij}_t + (t+1) E^{ij}_{t+1}
//! ```
//!
//! Hermite Gaussians make the integrals simple: the overlap of Λ_t is non-zero
//! only for t = 0 (giving √(π/p)), and every Coulomb integral reduces to the
//! **Hermite Coulomb integrals** R_{tuv}, defined below.

use crate::boys::boys;

/// The 1D table E^{ij}_t for i ≤ imax, j ≤ jmax, t ≤ i + j.
#[derive(Debug, Clone)]
pub struct HermiteE {
    jmax: usize,
    tdim: usize,
    data: Vec<f64>,
}

impl HermiteE {
    /// `a`, `b` are the exponents, `xab` = A_x − B_x.
    pub fn new(imax: usize, jmax: usize, a: f64, b: f64, xab: f64) -> Self {
        let p = a + b;
        let one_over_2p = 0.5 / p;
        let xpa = -b / p * xab;
        let xpb = a / p * xab;
        let tdim = imax + jmax + 1;
        let mut e = Self {
            jmax,
            tdim,
            data: vec![0.0; (imax + 1) * (jmax + 1) * tdim],
        };

        e.set(0, 0, 0, (-a * b / p * xab * xab).exp());

        // Build up i with j = 0 ...
        for i in 0..imax {
            for t in 0..=i + 1 {
                let v = one_over_2p * e.get_or_zero(i, 0, t.wrapping_sub(1))
                    + xpa * e.get_or_zero(i, 0, t)
                    + (t + 1) as f64 * e.get_or_zero(i, 0, t + 1);
                e.set(i + 1, 0, t, v);
            }
        }
        // ... then build up j for every i.
        for i in 0..=imax {
            for j in 0..jmax {
                for t in 0..=i + j + 1 {
                    let v = one_over_2p * e.get_or_zero(i, j, t.wrapping_sub(1))
                        + xpb * e.get_or_zero(i, j, t)
                        + (t + 1) as f64 * e.get_or_zero(i, j, t + 1);
                    e.set(i, j + 1, t, v);
                }
            }
        }
        e
    }

    #[inline]
    fn index(&self, i: usize, j: usize, t: usize) -> usize {
        (i * (self.jmax + 1) + j) * self.tdim + t
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize, t: usize, v: f64) {
        let k = self.index(i, j, t);
        self.data[k] = v;
    }

    /// E^{ij}_t (zero outside 0 ≤ t ≤ i + j).
    #[inline]
    pub fn get(&self, i: usize, j: usize, t: usize) -> f64 {
        self.data[self.index(i, j, t)]
    }

    #[inline]
    pub(crate) fn get_or_zero(&self, i: usize, j: usize, t: usize) -> f64 {
        // `t` may be usize::MAX after wrapping_sub(1); anything above i + j is zero by definition.
        if t > i + j { 0.0 } else { self.get(i, j, t) }
    }

    /// Hermite coefficients of the product after differentiating the *first*
    /// function with respect to its centre A:
    ///
    /// ```text
    /// ∂/∂A_x [x_A^i e^{−a x_A²}] = 2a x_A^{i+1} e^{−a x_A²} − i x_A^{i−1} e^{−a x_A²}
    /// ⇒  D^{ij}_t = 2a E^{i+1,j}_t − i E^{i−1,j}_t        (t ≤ i + j + 1)
    /// ```
    ///
    /// The table must have been built with `imax ≥ i + 1`.
    #[inline]
    pub fn bra_derivative(&self, a: f64, i: usize, j: usize, t: usize) -> f64 {
        let up = 2.0 * a * self.get_or_zero(i + 1, j, t);
        if i == 0 {
            up
        } else {
            up - i as f64 * self.get_or_zero(i - 1, j, t)
        }
    }
}

/// Hermite Coulomb integrals R_{tuv}(p, R_PC) for t + u + v ≤ L.
///
/// ```text
/// R^n_{000}     = (−2p)^n F_n(p R_PC²)
/// R^n_{t+1,u,v} = t R^{n+1}_{t−1,u,v} + X_PC R^{n+1}_{t,u,v}     (same for u with Y, v with Z)
/// R_{tuv}       = R^0_{tuv}
/// ```
///
/// The struct owns its scratch buffers so it can be reused across primitive
/// quartets without allocating.
#[derive(Debug, Clone, Default)]
pub struct HermiteR {
    l: usize,
    dim: usize,
    /// R^n_{tuv}, indexed [n][t][u][v], each in 0..=L.
    work: Vec<f64>,
    boys: Vec<f64>,
}

impl HermiteR {
    pub fn compute(&mut self, l: usize, p: f64, pc: [f64; 3]) {
        let dim = l + 1;
        self.l = l;
        self.dim = dim;
        self.work.clear();
        self.work.resize(dim * dim * dim * dim, 0.0);
        self.boys.resize(dim, 0.0);

        let r2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
        boys(l, p * r2, &mut self.boys);
        let mut factor = 1.0;
        for n in 0..=l {
            let k = self.idx(n, 0, 0, 0);
            self.work[k] = factor * self.boys[n];
            factor *= -2.0 * p;
        }

        // Fill R^n for decreasing n; R^n needs t+u+v ≤ L − n.
        for n in (0..l).rev() {
            for t in 0..=l - n {
                for u in 0..=l - n - t {
                    for v in 0..=l - n - t - u {
                        if t + u + v == 0 {
                            continue;
                        }
                        let val = if t > 0 {
                            let prev = if t > 1 {
                                (t - 1) as f64 * self.work[self.idx(n + 1, t - 2, u, v)]
                            } else {
                                0.0
                            };
                            prev + pc[0] * self.work[self.idx(n + 1, t - 1, u, v)]
                        } else if u > 0 {
                            let prev = if u > 1 {
                                (u - 1) as f64 * self.work[self.idx(n + 1, t, u - 2, v)]
                            } else {
                                0.0
                            };
                            prev + pc[1] * self.work[self.idx(n + 1, t, u - 1, v)]
                        } else {
                            let prev = if v > 1 {
                                (v - 1) as f64 * self.work[self.idx(n + 1, t, u, v - 2)]
                            } else {
                                0.0
                            };
                            prev + pc[2] * self.work[self.idx(n + 1, t, u, v - 1)]
                        };
                        let k = self.idx(n, t, u, v);
                        self.work[k] = val;
                    }
                }
            }
        }
    }

    #[inline]
    fn idx(&self, n: usize, t: usize, u: usize, v: usize) -> usize {
        ((n * self.dim + t) * self.dim + u) * self.dim + v
    }

    /// R_{tuv} = R^0_{tuv}; requires t + u + v ≤ L.
    #[inline]
    pub fn get(&self, t: usize, u: usize, v: usize) -> f64 {
        debug_assert!(t + u + v <= self.l);
        self.work[self.idx(0, t, u, v)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e000_is_gaussian_product_prefactor() {
        let (a, b, xab) = (0.7, 1.3, 0.4);
        let e = HermiteE::new(0, 0, a, b, xab);
        assert!((e.get(0, 0, 0) - (-a * b / (a + b) * xab * xab).exp()).abs() < 1e-15);
    }

    #[test]
    fn e_sum_rule_for_same_centre() {
        // With A = B, x^i · x^j = x^{i+j}, so E^{1,0} for xab = 0 must be (0, 1/(2p)).
        let e = HermiteE::new(1, 0, 0.5, 0.5, 0.0);
        assert!(e.get(1, 0, 0).abs() < 1e-15);
        assert!((e.get(1, 0, 1) - 0.5).abs() < 1e-15);
    }
}
