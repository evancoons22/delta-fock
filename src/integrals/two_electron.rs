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
//! with α = pq/(p+q) and E^{ab}_{tuv} = E^{ij}_t E^{kl}_u E^{mn}_v.
//!
//! **Batching.** A bra pair is combined with *all* ket pairs of one class at once (see
//! [`super::pairs`]). Ket primitives are taken four at a time, one per SIMD lane. For each
//! batch we sum over the bra primitives first, X[ab, h] = Σ_k E_k[ab, h'] R[h' + h], and
//! apply the ket's E only once at the end, outside the loop over bra primitives.
//!
//! **Symmetry.** For real orbitals there are 8 equivalent index orders:
//! (μν|λσ) = (νμ|λσ) = (μν|σλ) = (λσ|μν) = ... so only ~N⁴/8 values are unique.
//! [`EriTensor`] stores exactly those, packed with compound indices.
//!
//! **Screening.** The Cauchy–Schwarz inequality |(μν|λσ)| ≤ √(μν|μν) · √(λσ|λσ)
//! holds for single primitive pairs as well. Both sides are sorted by their bound, so the
//! loops simply stop at the first negligible primitive quartet.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::pairs::{Block, HermiteTable, PairClass, Primitive, blocks, n_hermite, pair_classes};
use super::simd::{F64x4, LANES};
use crate::basis::BasisSet;
use crate::boys::BoysTable;

/// Primitive quartets with a Schwarz bound below this are skipped.
pub const SCHWARZ_THRESHOLD: f64 = 1e-16;

/// The same for the gradient, where the bound also includes the density.
const GRADIENT_THRESHOLD: f64 = 1e-13;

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

/// Reusable scratch space for one thread.
#[derive(Default)]
struct Scratch {
    base: Vec<F64x4>,
    r: Vec<F64x4>,
    /// Intermediate with one index per function of one side and one Hermite index.
    x: Vec<F64x4>,
    /// Ket expansion coefficients of the current four primitives.
    e: Vec<F64x4>,
    /// Hermite density accumulators (gradient).
    m: [Vec<F64x4>; 4],
    selected: Vec<(f64, usize)>,
    quartets: Vec<f64>,
}

fn reset<T: Clone + Default>(v: &mut Vec<T>, n: usize) {
    v.clear();
    v.resize(n, T::default());
}

/// Four ket primitives, one per lane.
struct KetBatch {
    q: F64x4,
    center: [F64x4; 3],
}

impl KetBatch {
    fn new(prims: [&Primitive; LANES]) -> Self {
        Self {
            q: F64x4(prims.map(|k| k.p)),
            center: [0, 1, 2].map(|d| F64x4(prims.map(|k| k.center[d]))),
        }
    }

    /// Hermite integrals R_h(α, P − Q) / √(p + q) up to degree `l`. The rest of the
    /// prefactor, 2π^{5/2}/(pq), is already in the expansions.
    #[inline(always)]
    fn coulomb(
        &self,
        bra: &Primitive,
        l: usize,
        boys: &BoysTable,
        table: &HermiteTable,
        base: &mut [F64x4],
        r: &mut [F64x4],
    ) {
        let p = F64x4::splat(bra.p);
        let inv = (p + self.q).recip();
        let alpha = p * self.q * inv;
        let d = [0, 1, 2].map(|k| F64x4::splat(bra.center[k]) - self.center[k]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        boys.eval(l, alpha * r2, base);
        let mut factor = inv.sqrt();
        let step = F64x4::ZERO - (alpha + alpha);
        for b in base[..=l].iter_mut() {
            *b = *b * factor;
            factor = factor * step;
        }
        table.coulomb(l, d, base, r);
    }
}

/// Load the ket coefficients of four primitives into lanes. Unused lanes stay zero.
fn load_ket(ket: &PairClass, lanes: &[usize], e: &mut Vec<F64x4>) {
    let n = ket.bra.len();
    reset(e, n);
    for (lane, &k) in lanes.iter().enumerate() {
        for (o, v) in e.iter_mut().zip(&ket.ket[k * n..][..n]) {
            o.0[lane] = *v;
        }
    }
}

/// Everything about a (bra class, ket class) combination that quartets share.
struct ClassPair<'a> {
    bra: &'a PairClass,
    ket: &'a PairClass,
    /// Position of h_bra + h_ket, see [`HermiteTable::sums`].
    sums: Vec<u16>,
    table: &'a HermiteTable,
    boys: &'static BoysTable,
}

impl<'a> ClassPair<'a> {
    fn new(bra: &'a PairClass, ket: &'a PairClass, table: &'a HermiteTable) -> Self {
        Self {
            bra,
            ket,
            sums: table.sums(bra.l, ket.l),
            table,
            boys: BoysTable::get(),
        }
    }

    /// (ab|cd) for one bra pair and the first `n_ket` ket pairs of the class, added to
    /// `out`, shape `[cd pair][ab function][cd function]`.
    fn eri(&self, ab: usize, n_ket: usize, scratch: &mut Scratch, out: &mut [f64]) {
        let (bra, ket) = (self.bra, self.ket);
        let bra_range = bra.ranges[ab].clone();
        let l = bra.l + ket.l;
        let nh = n_hermite(ket.l);
        let limit = SCHWARZ_THRESHOLD / bra.prims[bra_range.start].bound;
        reset(&mut scratch.base, l + 1);
        reset(&mut scratch.r, n_hermite(l));
        let Scratch { base, r, x, e, .. } = scratch;

        let mut kets = ket
            .by_bound
            .iter()
            .copied()
            .take_while(|&k| ket.prims[k].bound >= limit)
            .filter(|&k| ket.prims[k].pair < n_ket);
        loop {
            // The next four ket primitives; the last batch may be partial.
            let mut lanes = [0; LANES];
            let mut filled = 0;
            for (slot, k) in lanes.iter_mut().zip(&mut kets) {
                *slot = k;
                filled += 1;
            }
            if filled == 0 {
                break;
            }
            let used = lanes;
            let used = &used[..filled];
            lanes[filled..].fill(used[0]);
            let batch = KetBatch::new(lanes.map(|k| &ket.prims[k]));
            let largest = ket.prims[used[0]].bound;

            // X[ab, h] = Σ_k Σ_h' E_k[ab, h'] R[h' + h]
            reset(x, bra.nf * nh);
            for k in bra_range.clone() {
                if bra.prims[k].bound * largest < SCHWARZ_THRESHOLD {
                    break;
                }
                batch.coulomb(&bra.prims[k], l, self.boys, self.table, base, r);
                let values = bra.bra.row(k);
                for (row, w) in x.chunks_exact_mut(nh).zip(bra.bra.start.windows(2)) {
                    for (&h, &v) in bra.bra.herm[w[0]..w[1]].iter().zip(&values[w[0]..w[1]]) {
                        let v = F64x4::splat(v);
                        let sums = &self.sums[h as usize * nh..][..nh];
                        for (o, &s) in row.iter_mut().zip(sums) {
                            *o = v.mul_add(r[s as usize], *o);
                        }
                    }
                }
            }

            // (ab|cd) += Σ_h X[ab, h] E[cd, h]
            load_ket(ket, used, e);
            let block = bra.nf * ket.nf;
            for (iab, row) in x.chunks_exact(nh).enumerate() {
                for (icd, w) in ket.bra.start.windows(2).enumerate() {
                    let mut sum = F64x4::ZERO;
                    for (&h, &v) in ket.bra.herm[w[0]..w[1]].iter().zip(&e[w[0]..w[1]]) {
                        sum = v.mul_add(row[h as usize], sum);
                    }
                    for (lane, &k) in used.iter().enumerate() {
                        out[ket.prims[k].pair * block + iab * ket.nf + icd] += sum.0[lane];
                    }
                }
            }
        }
    }

    /// Σ_cd Σ Γ_abcd ∂(ab|cd) over all ket pairs of the class, for one bra pair:
    /// the derivatives with respect to the bra's two centres A and B.
    ///
    /// Moving A shifts P by a/p and changes A − B. The first part needs only
    /// ∂R_h/∂P = R_{h+1}, the second only a different set of E. In both cases Γ is summed
    /// into a density over Hermite indices *before* the integrals are touched, so no
    /// derivative integral is ever formed.
    fn gradient(
        &self,
        ab: usize,
        density: &Density,
        scratch: &mut Scratch,
    ) -> ([f64; 3], [f64; 3]) {
        let (bra, ket) = (self.bra, self.ket);
        let bra_range = bra.ranges[ab].clone();
        let l = bra.l + ket.l;
        let nh = n_hermite(ket.l);
        let largest_bra = bra.prims[bra_range.clone()]
            .iter()
            .fold(0.0f64, |m, k| m.max(k.derivative_bound));
        let block = bra.nf * ket.nf;
        let n_total = n_hermite(l);
        reset(&mut scratch.base, l + 2);
        reset(&mut scratch.r, n_hermite(l + 1));
        let Scratch {
            base,
            r,
            x,
            e,
            m,
            selected,
            quartets,
        } = scratch;

        // Ket primitives that matter, most important first, and Γ for their pairs.
        selected.clear();
        quartets.clear();
        let mut offsets = vec![0; ket.pairs.len()];
        for (cd, range) in ket.ranges.iter().enumerate() {
            let g = density.largest(bra.pairs[ab], ket.pairs[cd]);
            let limit = GRADIENT_THRESHOLD / (largest_bra * g);
            let before = selected.len();
            selected.extend(
                (range.clone())
                    .take_while(|&k| ket.prims[k].bound >= limit)
                    .map(|k| (ket.prims[k].bound * g, k)),
            );
            if selected.len() > before {
                offsets[cd] = quartets.len();
                density.gamma(
                    &bra.functions[ab * bra.nf..][..bra.nf],
                    &ket.functions[cd * ket.nf..][..ket.nf],
                    Density::weight(bra.pairs[ab], ket.pairs[cd]),
                    quartets,
                );
            }
        }
        selected.sort_unstable_by(|i, j| j.0.total_cmp(&i.0));

        let (mut force_a, mut force_b) = ([0.0; 3], [0.0; 3]);
        for chunk in selected.chunks(LANES) {
            let mut lanes = [chunk[0].1; LANES];
            for (slot, c) in lanes.iter_mut().zip(chunk) {
                *slot = c.1;
            }
            let batch = KetBatch::new(lanes.map(|k| &ket.prims[k]));

            // X[ab, h] = Σ_cd Γ[ab, cd] E[cd, h]
            load_ket(ket, &lanes[..chunk.len()], e);
            let gamma: [&[f64]; LANES] =
                lanes.map(|k| &quartets[offsets[ket.prims[k].pair]..][..block]);
            reset(x, bra.nf * nh);
            for (iab, row) in x.chunks_exact_mut(nh).enumerate() {
                for (icd, w) in ket.bra.start.windows(2).enumerate() {
                    let g = F64x4::from_fn(|lane| gamma[lane][iab * ket.nf + icd]);
                    for (&h, &v) in ket.bra.herm[w[0]..w[1]].iter().zip(&e[w[0]..w[1]]) {
                        row[h as usize] = g.mul_add(v, row[h as usize]);
                    }
                }
            }

            for k in bra_range.clone() {
                let prim = &bra.prims[k];
                if prim.derivative_bound * chunk[0].0 < GRADIENT_THRESHOLD {
                    continue;
                }
                batch.coulomb(prim, l + 1, self.boys, self.table, base, r);

                // M[h' + h] = Σ_ab E[ab, h'] X[ab, h], for E and its three derivatives.
                let expansions = std::iter::once(&bra.bra).chain(&bra.relative);
                for (m, exp) in m.iter_mut().zip(expansions) {
                    reset(m, n_total);
                    let values = exp.row(k);
                    for (row, w) in x.chunks_exact(nh).zip(exp.start.windows(2)) {
                        for (&h, &v) in exp.herm[w[0]..w[1]].iter().zip(&values[w[0]..w[1]]) {
                            let v = F64x4::splat(v);
                            let sums = &self.sums[h as usize * nh..][..nh];
                            for (o, &s) in row.iter().zip(sums) {
                                m[s as usize] = v.mul_add(*o, m[s as usize]);
                            }
                        }
                    }
                }
                for d in 0..3 {
                    let mut shift = F64x4::ZERO;
                    for (v, &h) in m[0].iter().zip(&self.table.up[d]) {
                        shift = v.mul_add(r[h as usize], shift);
                    }
                    let shift = shift.sum();
                    let mut relative = F64x4::ZERO;
                    if !bra.relative.is_empty() {
                        for (v, r) in m[d + 1].iter().zip(r.iter()) {
                            relative = v.mul_add(*r, relative);
                        }
                    }
                    let relative = relative.sum();
                    force_a[d] += prim.frac_a * shift + relative;
                    force_b[d] += (1.0 - prim.frac_a) * shift - relative;
                }
            }
        }
        (force_a, force_b)
    }
}

/// Highest total Hermite degree of any quartet, plus `extra` per side.
fn hermite_table(basis: &BasisSet, extra: usize) -> HermiteTable {
    let l = basis.shells.iter().map(|s| s.l).max().unwrap_or(0);
    HermiteTable::new(4 * l + 2 * extra)
}

/// Compute all unique ERIs of a basis (parallelised over shell pairs with rayon).
pub fn compute_eri(basis: &BasisSet) -> EriTensor {
    let n = basis.n_basis;
    let table = hermite_table(basis, 0);
    let classes = pair_classes(&blocks(basis), false, &table);

    // Packed index of every function pair, in the order of the quartet blocks.
    let packed: Vec<Vec<usize>> = classes
        .iter()
        .map(|c| c.functions.iter().map(|&(i, j)| pair_index(i, j)).collect())
        .collect();

    let mut combinations = Vec::new();
    for i in 0..classes.len() {
        for j in 0..=i {
            let (bra, ket) = if bra_first(&classes[i], &classes[j]) {
                (i, j)
            } else {
                (j, i)
            };
            combinations.push((
                bra,
                ket,
                ClassPair::new(&classes[bra], &classes[ket], &table),
            ));
        }
    }
    let tasks: Vec<(usize, usize)> = combinations
        .iter()
        .enumerate()
        .flat_map(|(c, (_, _, cp))| (0..cp.bra.pairs.len()).map(move |ab| (c, ab)))
        .collect();

    // Threads write to scattered but disjoint entries. Relaxed atomics express that safely
    // and compile to plain stores.
    let n_pair = n * (n + 1) / 2;
    let data: Vec<AtomicU64> = (0..n_pair * (n_pair + 1) / 2)
        .into_par_iter()
        .map(|_| AtomicU64::new(0))
        .collect();

    tasks
        .into_par_iter()
        .for_each_init(Scratch::default, |scratch, (c, ab)| {
            let (bra, ket, ref pair) = combinations[c];
            // Within one class (ab|cd) and (cd|ab) are the same quartet.
            let n_ket = if bra == ket {
                ab + 1
            } else {
                pair.ket.pairs.len()
            };
            let (nab, ncd) = (pair.bra.nf, pair.ket.nf);
            let mut out = std::mem::take(&mut scratch.quartets);
            reset(&mut out, n_ket * nab * ncd);
            pair.eri(ab, n_ket, scratch, &mut out);
            let bra_index = &packed[bra][ab * nab..][..nab];
            for (block, ket_index) in out
                .chunks_exact(nab * ncd)
                .zip(packed[ket].chunks_exact(ncd))
            {
                for (row, &ij) in block.chunks_exact(ncd).zip(bra_index) {
                    for (v, &kl) in row.iter().zip(ket_index) {
                        data[pair_index(ij, kl)].store(v.to_bits(), Ordering::Relaxed);
                    }
                }
            }
            scratch.quartets = out;
        });

    // Same size and alignment, so this reuses the allocation.
    let data = data
        .into_iter()
        .map(|v| f64::from_bits(v.into_inner()))
        .collect();
    EriTensor { n, data }
}

/// Should `x` be the bra when combined with `y`? The bra's E is applied per primitive
/// quartet, the ket's only once per ket primitive, so this compares estimated work.
fn bra_first(x: &PairClass, y: &PairClass) -> bool {
    let cost = |bra: &PairClass, ket: &PairClass| {
        let per_quartet = bra.bra.len() * n_hermite(ket.l);
        let per_ket = bra.nf * ket.bra.len();
        per_quartet as f64 + per_ket as f64 / bra.contraction()
    };
    cost(x, y) <= cost(y, x)
}

/// A density matrix with the block maxima needed for screening.
struct Density {
    n: usize,
    p: Vec<f64>,
    n_blocks: usize,
    /// max |P| over the functions of each pair of blocks.
    block_max: Vec<f64>,
}

impl Density {
    fn new(blocks: &[Block], density: &faer::Mat<f64>) -> Self {
        let n = density.nrows();
        let p: Vec<f64> = (0..n * n).map(|x| density[(x / n, x % n)]).collect();
        let largest = |a: &Block, b: &Block| {
            let rows = a.functions.iter().map(|i| &p[i * n..][..n]);
            rows.flat_map(|row| b.functions.iter().map(|&j| row[j].abs()))
                .fold(0.0, f64::max)
        };
        let block_max = blocks
            .iter()
            .flat_map(|a| blocks.iter().map(move |b| (a, b)))
            .map(|(a, b)| largest(a, b))
            .collect();
        Self {
            n,
            p,
            n_blocks: blocks.len(),
            block_max,
        }
    }

    /// How many ordered quartets the unordered one stands for: (ab) and (ba), (cd) and (dc).
    fn weight((a, b): (usize, usize), (c, d): (usize, usize)) -> f64 {
        let w = |same: bool| if same { 1.0 } else { 2.0 };
        w(a == b) * w(c == d)
    }

    /// Upper bound to |Γ| over a quartet of blocks, including the weight.
    fn largest(&self, (a, b): (usize, usize), (c, d): (usize, usize)) -> f64 {
        let m = |x: usize, y: usize| self.block_max[x * self.n_blocks + y];
        Self::weight((a, b), (c, d))
            * (m(a, b) * m(c, d) + 0.25 * (m(a, c) * m(b, d) + m(a, d) * m(b, c)))
    }

    /// Append Γ_ijkl = P_ij P_kl − ¼ (P_ik P_jl + P_il P_jk), times `weight`, for the
    /// function pairs (i, j) of the bra and (k, l) of the ket.
    fn gamma(
        &self,
        bra: &[(usize, usize)],
        ket: &[(usize, usize)],
        weight: f64,
        out: &mut Vec<f64>,
    ) {
        let n = self.n;
        let row = |i: usize| &self.p[i * n..][..n];
        for &(i, j) in bra {
            let (pi, pj) = (row(i), row(j));
            out.extend(ket.iter().map(|&(k, l)| {
                weight * (pi[j] * row(k)[l] - 0.25 * (pi[k] * pj[l] + pi[l] * pj[k]))
            }));
        }
    }
}

/// Two-electron part of the RHF nuclear gradient, one `[x, y, z]` per atom:
///
/// ```text
/// dE₂/dX_A = ½ Σ_{μνλσ} Γ_μνλσ ∂(μν|λσ)/∂X_A,
/// Γ_μνλσ   = P_μν P_λσ − ¼ (P_μλ P_νσ + P_μσ P_νλ)
/// ```
///
/// Γ has the same 8-fold symmetry as the integrals, so derivatives acting on the ket
/// contribute as much as those acting on the bra. That cancels the ½ and leaves the bra
/// derivatives of every (unordered bra pair, unordered ket pair) combination.
pub fn eri_gradient(basis: &BasisSet, density: &faer::Mat<f64>, n_atoms: usize) -> Vec<[f64; 3]> {
    let table = hermite_table(basis, 1);
    let shells = blocks(basis);
    let classes = pair_classes(&shells, true, &table);
    let density = Density::new(&shells, density);
    let combinations: Vec<ClassPair> = classes
        .iter()
        .flat_map(|bra| classes.iter().map(move |ket| (bra, ket)))
        .map(|(bra, ket)| ClassPair::new(bra, ket, &table))
        .collect();
    let tasks: Vec<(&ClassPair, usize)> = combinations
        .iter()
        .flat_map(|cp| (0..cp.bra.pairs.len()).map(move |ab| (cp, ab)))
        .collect();

    let zero = || vec![[0.0; 3]; n_atoms];
    tasks
        .into_par_iter()
        .map_init(Scratch::default, |scratch, (cp, ab)| {
            let (a, b) = cp.bra.pairs[ab];
            let (fa, fb) = cp.gradient(ab, &density, scratch);
            [(shells[a].atom, fa), (shells[b].atom, fb)]
        })
        .fold(zero, |mut acc, forces| {
            for (atom, f) in forces {
                for k in 0..3 {
                    acc[atom][k] += f[k];
                }
            }
            acc
        })
        .reduce(zero, |mut x, y| {
            for (x, y) in x.iter_mut().zip(&y) {
                for k in 0..3 {
                    x[k] += y[k];
                }
            }
            x
        })
}
