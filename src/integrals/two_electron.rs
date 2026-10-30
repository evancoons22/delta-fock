//! Electron-repulsion integrals (ERIs), chemists' notation:
//!
//! ```text
//! (μν|λσ) = ∬ χ_μ(r₁) χ_ν(r₁) · 1/|r₁ − r₂| · χ_λ(r₂) χ_σ(r₂) dr₁ dr₂
//! ```
//!
//! For primitive pairs ab (exponent p, centre P) and cd (q, Q), McMurchie–Davidson gives
//!
//! ```text
//! (ab|cd) = 2π^{5/2} / (pq √(p+q)) · Σ_{tuv} E^{ab}_{tuv} Σ_{τνφ} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ, u+ν, v+φ}(α, P − Q)
//! ```
//!
//! with α = pq/(p+q) and E^{ab}_{tuv} = E^{ij}_t E^{kl}_u E^{mn}_v. We evaluate this in two
//! steps: first contract the cd side into G_{tuv} for every cd component, then contract with ab.
//!
//! **Symmetry.** For real orbitals there are 8 equivalent index orders:
//! (μν|λσ) = (νμ|λσ) = (μν|σλ) = (λσ|μν) = ... so only ~N⁴/8 values are unique.
//! [`EriTensor`] stores exactly those, packed with compound indices.
//!
//! **Screening.** The Cauchy–Schwarz inequality |(μν|λσ)| ≤ √(μν|μν) · √(λσ|λσ)
//! lets us skip whole shell quartets that are provably negligible.

use std::f64::consts::PI;

use rayon::prelude::*;

use super::cartesian_to_functions;
use super::hermite::{HermiteE, HermiteR};
use crate::basis::{BasisSet, Shell, cartesian_components};

/// Quartets with Schwarz bound below this are skipped.
pub const SCHWARZ_THRESHOLD: f64 = 1e-14;

/// Compound index of an unordered pair: ij = i(i+1)/2 + j for i ≥ j.
#[inline]
pub fn pair_index(i: usize, j: usize) -> usize {
    if i >= j {
        i * (i + 1) / 2 + j
    } else {
        j * (j + 1) / 2 + i
    }
}

/// All unique ERIs (μν|λσ) of a basis, stored with 8-fold symmetry.
///
/// Memory is ≈ N⁴/8 doubles: 100 functions → 100 MB, 200 → 1.6 GB.
/// Beyond that you need *direct* SCF (recompute ERIs every iteration) or density fitting.
#[derive(Debug, Clone)]
pub struct EriTensor {
    pub n: usize,
    data: Vec<f64>,
}

impl EriTensor {
    /// (ij|kl) for any index order.
    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        self.data[pair_index(pair_index(i, j), pair_index(k, l))]
    }

    /// The packed storage: entry `pair_index(ij, kl)` holds (ij|kl).
    pub fn packed(&self) -> &[f64] {
        &self.data
    }

    pub fn n_unique(&self) -> usize {
        self.data.len()
    }
}

/// Per-primitive-pair data that is reused for every quartet the pair appears in.
struct PrimitivePair {
    /// Exponent of the bra primitive (needed for derivatives).
    exp_a: f64,
    p: f64,
    center: [f64; 3],
    coef: f64,
    e: [HermiteE; 3],
}

/// Precomputed data for a shell pair (a, b).
struct ShellPair<'a> {
    a: &'a Shell,
    b: &'a Shell,
    /// Cartesian components (lx, ly, lz) of each pair of functions, a-major.
    components: Vec<([usize; 3], [usize; 3])>,
    prims: Vec<PrimitivePair>,
}

impl<'a> ShellPair<'a> {
    /// `extra_i` = 1 builds E tables one order higher on the bra side, as needed for ∂/∂A.
    fn new(a: &'a Shell, b: &'a Shell, extra_i: usize) -> Self {
        let (ca, cb) = (cartesian_components(a.l), cartesian_components(b.l));
        let components = ca
            .iter()
            .flat_map(|&x| cb.iter().map(move |&y| (x, y)))
            .collect();
        let mut prims = Vec::with_capacity(a.exponents.len() * b.exponents.len());
        for (&ea, &cfa) in a.exponents.iter().zip(&a.coefficients) {
            for (&eb, &cfb) in b.exponents.iter().zip(&b.coefficients) {
                let p = ea + eb;
                prims.push(PrimitivePair {
                    exp_a: ea,
                    p,
                    center: [0, 1, 2].map(|k| (ea * a.center[k] + eb * b.center[k]) / p),
                    coef: cfa * cfb,
                    e: [0, 1, 2].map(|k| {
                        HermiteE::new(a.l + extra_i, b.l, ea, eb, a.center[k] - b.center[k])
                    }),
                });
            }
        }
        Self {
            a,
            b,
            components,
            prims,
        }
    }

    fn l(&self) -> usize {
        self.a.l + self.b.l
    }
}

/// Reusable scratch space for one thread.
#[derive(Default)]
struct Scratch {
    r: HermiteR,
    g: Vec<f64>,
}

/// Contract the ket side of one primitive quartet into
/// G[cd][t][u][v] = Σ_{τνφ} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ, u+ν, v+φ}   for t + u + v ≤ lab.
fn contract_ket(cd: &ShellPair, p2: &PrimitivePair, r: &HermiteR, lab: usize, g: &mut Vec<f64>) {
    let dim = lab + 1;
    let ncd = cd.components.len();
    g.clear();
    g.resize(ncd * dim * dim * dim, 0.0);
    for (icd, (lc, ld)) in cd.components.iter().enumerate() {
        let gblock = &mut g[icd * dim * dim * dim..][..dim * dim * dim];
        for tau in 0..=lc[0] + ld[0] {
            let ex = p2.e[0].get(lc[0], ld[0], tau);
            for nu in 0..=lc[1] + ld[1] {
                let exy = ex * p2.e[1].get(lc[1], ld[1], nu);
                for phi in 0..=lc[2] + ld[2] {
                    let mut w = exy * p2.e[2].get(lc[2], ld[2], phi);
                    if (tau + nu + phi) % 2 == 1 {
                        w = -w;
                    }
                    if w == 0.0 {
                        continue;
                    }
                    for t in 0..=lab {
                        for u in 0..=lab - t {
                            for v in 0..=lab - t - u {
                                gblock[(t * dim + u) * dim + v] +=
                                    w * r.get(t + tau, u + nu, v + phi);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Cartesian ERI block (ab|cd), row-major over (a, b, c, d) components.
fn eri_cartesian(ab: &ShellPair, cd: &ShellPair, scratch: &mut Scratch) -> Vec<f64> {
    let (lab, lcd) = (ab.l(), cd.l());
    let dim = lab + 1;
    let ncd = cd.components.len();
    let mut out = vec![0.0; ab.components.len() * ncd];

    for p1 in &ab.prims {
        for p2 in &cd.prims {
            let (p, q) = (p1.p, p2.p);
            let alpha = p * q / (p + q);
            let pq = [0, 1, 2].map(|k| p1.center[k] - p2.center[k]);
            let pref = 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()) * p1.coef * p2.coef;
            scratch.r.compute(lab + lcd, alpha, pq);

            // Step 1: G[cd][t][u][v] = Σ_{τνφ} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ, u+ν, v+φ}
            contract_ket(cd, p2, &scratch.r, lab, &mut scratch.g);
            let g = &scratch.g;

            // Step 2: (ab|cd) += pref Σ_{tuv} E^{ab}_{tuv} G[cd][tuv]
            for (iab, (la, lb)) in ab.components.iter().enumerate() {
                let row = &mut out[iab * ncd..][..ncd];
                for t in 0..=la[0] + lb[0] {
                    let ex = p1.e[0].get(la[0], lb[0], t);
                    for u in 0..=la[1] + lb[1] {
                        let exy = ex * p1.e[1].get(la[1], lb[1], u);
                        for v in 0..=la[2] + lb[2] {
                            let w = pref * exy * p1.e[2].get(la[2], lb[2], v);
                            let off = (t * dim + u) * dim + v;
                            for (icd, o) in row.iter_mut().enumerate() {
                                *o += w * g[icd * dim * dim * dim + off];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// ERI block (ab|cd) in final basis functions, shape [na, nb, nc, nd].
fn eri_block(ab: &ShellPair, cd: &ShellPair, scratch: &mut Scratch) -> Vec<f64> {
    cartesian_to_functions(eri_cartesian(ab, cd, scratch), &[ab.a, ab.b, cd.a, cd.b])
}

/// Compute all unique ERIs of a basis (parallelised over shell pairs with rayon).
pub fn compute_eri(basis: &BasisSet) -> EriTensor {
    let shells = &basis.shells;
    let ns = shells.len();
    let n = basis.n_basis;

    // Shell pairs (a ≥ b), indexed by pair_index(a, b).
    let pair_shells: Vec<(usize, usize)> =
        (0..ns).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let pairs: Vec<ShellPair> = pair_shells
        .iter()
        .map(|&(a, b)| ShellPair::new(&shells[a], &shells[b], 0))
        .collect();

    // Schwarz factors Q_ab = √ max |(ab|ab)|.
    let schwarz: Vec<f64> = pairs
        .par_iter()
        .map_init(Scratch::default, |s, pr| {
            eri_block(pr, pr, s)
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()))
                .sqrt()
        })
        .collect();

    // Packed storage: row ij (i ≥ j) holds (ij|kl) for kl ≤ ij, i.e. ij + 1 entries.
    let n_pair = n * (n + 1) / 2;
    let mut data = vec![0.0; n_pair * (n_pair + 1) / 2];

    // Hand out the rows to the shell pair that owns them, so threads write to disjoint memory.
    let shell_of: Vec<usize> = (0..ns)
        .flat_map(|s| std::iter::repeat_n(s, shells[s].n_functions))
        .collect();
    let mut owned: Vec<Vec<(usize, usize, &mut [f64])>> =
        (0..pairs.len()).map(|_| Vec::new()).collect();
    let mut rest = data.as_mut_slice();
    for i in 0..n {
        for j in 0..=i {
            let (row, tail) = rest.split_at_mut(pair_index(i, j) + 1);
            rest = tail;
            owned[pair_index(shell_of[i], shell_of[j])].push((i, j, row));
        }
    }

    owned.into_par_iter().enumerate().for_each_init(
        Scratch::default,
        |scratch, (iab, mut rows)| {
            let (a, b) = pair_shells[iab];
            let ab = &pairs[iab];
            // Any kl ≤ ij has its k-shell ≤ a, so only c ≤ a can contribute.
            for c in 0..=a {
                for d in 0..=c {
                    let icd = pair_index(c, d);
                    if schwarz[iab] * schwarz[icd] < SCHWARZ_THRESHOLD {
                        continue;
                    }
                    let block = eri_block(ab, &pairs[icd], scratch);
                    let (oa, ob, oc, od) = (
                        basis.offsets[a],
                        basis.offsets[b],
                        basis.offsets[c],
                        basis.offsets[d],
                    );
                    let (nb, nc, nd) = (
                        shells[b].n_functions,
                        shells[c].n_functions,
                        shells[d].n_functions,
                    );
                    for (i, j, row) in rows.iter_mut() {
                        let ij = pair_index(*i, *j);
                        for k in oc..oc + nc {
                            for l in od..(od + nd).min(k + 1) {
                                let kl = pair_index(k, l);
                                if kl <= ij {
                                    row[kl] = block[(((*i - oa) * nb + (*j - ob)) * nc + (k - oc))
                                        * nd
                                        + (l - od)];
                                }
                            }
                        }
                    }
                }
            }
        },
    );

    EriTensor { n, data }
}

/// The three Cartesian blocks (∂_k a b|cd), k = x, y, z, where ∂_k differentiates
/// the first function with respect to its centre. `ab` must be built with `extra_i = 1`.
fn eri_bra_derivative_cartesian(
    ab: &ShellPair,
    cd: &ShellPair,
    scratch: &mut Scratch,
) -> [Vec<f64>; 3] {
    // Differentiating raises the bra's angular momentum by one.
    let (lab, lcd) = (ab.l() + 1, cd.l());
    let dim = lab + 1;
    let ncd = cd.components.len();
    let mut out = [0, 1, 2].map(|_| vec![0.0; ab.components.len() * ncd]);

    for p1 in &ab.prims {
        for p2 in &cd.prims {
            let (p, q) = (p1.p, p2.p);
            let alpha = p * q / (p + q);
            let pq = [0, 1, 2].map(|k| p1.center[k] - p2.center[k]);
            let pref = 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt()) * p1.coef * p2.coef;
            scratch.r.compute(lab + lcd, alpha, pq);
            contract_ket(cd, p2, &scratch.r, lab, &mut scratch.g);
            let g = &scratch.g;

            for (iab, (la, lb)) in ab.components.iter().enumerate() {
                for (k, block) in out.iter_mut().enumerate() {
                    // Hermite coefficient in direction `dir`, differentiated if dir == k.
                    let coef = |dir: usize, t: usize| {
                        if dir == k {
                            p1.e[dir].bra_derivative(p1.exp_a, la[dir], lb[dir], t)
                        } else {
                            p1.e[dir].get_or_zero(la[dir], lb[dir], t)
                        }
                    };
                    let top = |dir: usize| la[dir] + lb[dir] + usize::from(dir == k);
                    let row = &mut block[iab * ncd..][..ncd];
                    for t in 0..=top(0) {
                        let ex = coef(0, t);
                        for u in 0..=top(1) {
                            let exy = ex * coef(1, u);
                            for v in 0..=top(2) {
                                let w = pref * exy * coef(2, v);
                                if w == 0.0 {
                                    continue;
                                }
                                let off = (t * dim + u) * dim + v;
                                for (icd, o) in row.iter_mut().enumerate() {
                                    *o += w * g[icd * dim * dim * dim + off];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Two-electron part of the RHF nuclear gradient, one `[x, y, z]` per atom:
///
/// ```text
/// dE₂/dX_A = ½ Σ_{μνλσ} Γ_μνλσ ∂(μν|λσ)/∂X_A,
/// Γ_μνλσ   = P_μν P_λσ − ¼ (P_μλ P_νσ + P_μσ P_νλ)
/// ```
///
/// Γ has the same 8-fold symmetry as the integrals, so the four places the
/// derivative can act (μ, ν, λ or σ on atom A) contribute equally:
/// dE₂/dX_A = 2 Σ_{μ ∈ A} Σ_{νλσ} Γ_μνλσ (∂_X μ ν|λσ). We therefore only need
/// derivatives of the first function, over all (a, b) shell pairs and c ≥ d.
///
/// No Schwarz screening here: |(ab|ab)| does not bound derivative integrals.
pub fn eri_gradient(basis: &BasisSet, density: &faer::Mat<f64>, n_atoms: usize) -> Vec<[f64; 3]> {
    let shells = &basis.shells;
    let ns = shells.len();
    let n = basis.n_basis;
    let p: Vec<f64> = (0..n * n).map(|x| density[(x / n, x % n)]).collect();
    let gamma = |m: usize, nu: usize, l: usize, s: usize| {
        p[m * n + nu] * p[l * n + s]
            - 0.25 * (p[m * n + l] * p[nu * n + s] + p[m * n + s] * p[nu * n + l])
    };

    let bra: Vec<(usize, usize)> = (0..ns).flat_map(|a| (0..ns).map(move |b| (a, b))).collect();
    let ket_shells: Vec<(usize, usize)> =
        (0..ns).flat_map(|c| (0..=c).map(move |d| (c, d))).collect();
    let kets: Vec<ShellPair> = ket_shells
        .iter()
        .map(|&(c, d)| ShellPair::new(&shells[c], &shells[d], 0))
        .collect();

    bra.par_iter()
        .map_init(Scratch::default, |scratch, &(a, b)| {
            let ab = ShellPair::new(&shells[a], &shells[b], 1);
            let mut g = [0.0; 3];
            for (cd, &(c, d)) in kets.iter().zip(&ket_shells) {
                let blocks = eri_bra_derivative_cartesian(&ab, cd, scratch)
                    .map(|blk| cartesian_to_functions(blk, &[ab.a, ab.b, cd.a, cd.b]));
                let (oa, ob, oc, od) = (
                    basis.offsets[a],
                    basis.offsets[b],
                    basis.offsets[c],
                    basis.offsets[d],
                );
                let (na, nb, nc, nd) = (
                    shells[a].n_functions,
                    shells[b].n_functions,
                    shells[c].n_functions,
                    shells[d].n_functions,
                );
                // (cd) and (dc) contribute equally; only c ≥ d is computed.
                let weight = if c == d { 1.0 } else { 2.0 };
                let mut idx = 0;
                for i in oa..oa + na {
                    for j in ob..ob + nb {
                        for k in oc..oc + nc {
                            for l in od..od + nd {
                                let gm = weight * gamma(i, j, k, l);
                                for x in 0..3 {
                                    g[x] += gm * blocks[x][idx];
                                }
                                idx += 1;
                            }
                        }
                    }
                }
            }
            (shells[a].atom, g)
        })
        .fold(
            || vec![[0.0; 3]; n_atoms],
            |mut acc, (atom, g)| {
                for x in 0..3 {
                    acc[atom][x] += 2.0 * g[x];
                }
                acc
            },
        )
        .reduce(
            || vec![[0.0; 3]; n_atoms],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    for k in 0..3 {
                        x[k] += y[k];
                    }
                }
                a
            },
        )
}
