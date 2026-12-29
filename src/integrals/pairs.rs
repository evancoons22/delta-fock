//! Shell pairs as Hermite expansions, grouped so that many can be processed together.
//!
//! A product of two contracted functions is a sum of Hermite Gaussians over its primitive
//! pairs, χ_a χ_b = Σ_k Σ_h E_k[ab, h] Λ_h(p_k, P_k), with h = (t, u, v). Contraction
//! coefficients and the Cartesian → spherical transformation are folded into E once per
//! pair, so the quartet kernels never see them.
//!
//! Shells on one atom that use the same exponents (general contractions, as in cc-pVDZ)
//! are first merged into a [`Block`], so that their common primitives are visited once.
//!
//! Pairs with the same angular momenta form a [`PairClass`]. Within a class the same
//! entries of E are non-zero (typically a third to a tenth of them), so one shared list of
//! positions replaces the zeros.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use super::hermite::HermiteE;
use super::simd::{F64x4, LANES};
use super::transform_axis;
use crate::basis::{BasisSet, Shell, cartesian_components};

/// Number of Hermite indices (t, u, v) with t + u + v ≤ l.
pub const fn n_hermite(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// One step R_h = x_dir · R_{h1} + c · R_{h2} of the Hermite Coulomb recursion.
#[derive(Clone, Copy)]
struct Step {
    dir: u8,
    c: u8,
    h1: u16,
    h2: u16,
}

/// Numbering of the Hermite indices, ordered by degree t + u + v, so that the indices up
/// to degree l are the first `n_hermite(l)` ones for every l.
pub struct HermiteTable {
    pub tuv: Vec<[usize; 3]>,
    dim: usize,
    /// (t, u, v) → position.
    lookup: Vec<u16>,
    /// `up[k][h]` = position of h with component k raised by one.
    pub up: [Vec<u16>; 3],
    steps: Vec<Step>,
    /// Per degree: (first index, first index with c ≠ 0, end).
    runs: Vec<(usize, usize, usize)>,
}

impl HermiteTable {
    pub fn new(l_max: usize) -> Self {
        // A step needs no second term if some component equals 1. Within one degree those
        // come first, which lets the recursion run in two branch-free loops.
        let two_terms = |h: &[usize; 3]| !h.contains(&1);
        let mut tuv: Vec<[usize; 3]> = Vec::with_capacity(n_hermite(l_max));
        let mut runs = Vec::new();
        for l in 0..=l_max {
            let start = tuv.len();
            let mut level = cartesian_components(l);
            level.sort_by_key(two_terms);
            let split = start + level.iter().filter(|h| !two_terms(h)).count();
            tuv.extend(level);
            runs.push((start, split, tuv.len()));
        }
        let dim = l_max + 1;
        let mut lookup = vec![u16::MAX; dim * dim * dim];
        for (i, h) in tuv.iter().enumerate() {
            lookup[(h[0] * dim + h[1]) * dim + h[2]] = i as u16;
        }
        let find = |h: [usize; 3]| lookup[(h[0] * dim + h[1]) * dim + h[2]];
        let steps = tuv
            .iter()
            .map(|h| {
                let dir = (0..3)
                    .find(|&k| h[k] == 1)
                    .or_else(|| (0..3).find(|&k| h[k] > 1))
                    .unwrap_or(0);
                let lower = |by: usize| {
                    let mut g = *h;
                    g[dir] = g[dir].saturating_sub(by);
                    find(g)
                };
                Step {
                    dir: dir as u8,
                    c: h[dir].saturating_sub(1) as u8,
                    h1: lower(1),
                    h2: lower(2),
                }
            })
            .collect();
        let up = [0, 1, 2].map(|k| {
            tuv[..if l_max == 0 { 0 } else { n_hermite(l_max - 1) }]
                .iter()
                .map(|h| {
                    let mut g = *h;
                    g[k] += 1;
                    find(g)
                })
                .collect()
        });
        Self {
            dim,
            lookup,
            up,
            steps,
            runs,
            tuv,
        }
    }

    pub fn find(&self, h: [usize; 3]) -> u16 {
        self.lookup[(h[0] * self.dim + h[1]) * self.dim + h[2]]
    }

    /// `[h · n_hermite(lb) + g]` = position of h + g, for deg h ≤ la and deg g ≤ lb.
    pub fn sums(&self, la: usize, lb: usize) -> Vec<u16> {
        let (na, nb) = (n_hermite(la), n_hermite(lb));
        let mut out = Vec::with_capacity(na * nb);
        for h in &self.tuv[..na] {
            for g in &self.tuv[..nb] {
                out.push(self.find([h[0] + g[0], h[1] + g[1], h[2] + g[2]]));
            }
        }
        out
    }

    /// Hermite Coulomb integrals R_h for deg h ≤ l, from `base[n]` = (−2α)^n F_n(α r²).
    ///
    /// Same recurrence as [`super::hermite::HermiteR`], R^n_h = x R^{n+1}_{h−1} + (t−1)
    /// R^{n+1}_{h−2}, done in place: visiting degrees from high to low means the
    /// lower-degree entries still hold order n + 1 when they are read.
    #[inline(always)]
    pub fn coulomb(&self, l: usize, r: [F64x4; 3], base: &[F64x4], out: &mut [F64x4]) {
        let out = &mut out[..n_hermite(l)];
        out[0] = base[l];
        for n in (0..l).rev() {
            for &(start, split, end) in self.runs[1..=l - n].iter().rev() {
                let (low, high) = out.split_at_mut(start);
                let (one, two) = high[..end - start].split_at_mut(split - start);
                for (o, s) in one.iter_mut().zip(&self.steps[start..split]) {
                    *o = r[s.dir as usize] * low[s.h1 as usize];
                }
                for (o, s) in two.iter_mut().zip(&self.steps[split..end]) {
                    let second = low[s.h2 as usize] * F64x4::splat(s.c as f64);
                    *o = r[s.dir as usize].mul_add(low[s.h1 as usize], second);
                }
            }
            out[0] = base[n];
        }
    }
}

/// A sparse matrix E[function, h] whose non-zero positions are shared by a whole class.
#[derive(Default)]
pub struct Expansion {
    /// Entries of function f are `start[f]..start[f + 1]`.
    pub start: Vec<usize>,
    /// Hermite position of each entry.
    pub herm: Vec<u16>,
    /// `[primitive · n_entries + entry]`.
    pub values: Vec<f64>,
}

impl Expansion {
    /// Keep every position that is non-zero for any primitive. `dense` holds
    /// `[primitive][function][h]`.
    fn from_dense(dense: &[f64], nf: usize, nh: usize) -> Self {
        let mut used = vec![false; nf * nh];
        for prim in dense.chunks_exact(nf * nh) {
            for (u, v) in used.iter_mut().zip(prim) {
                *u |= *v != 0.0;
            }
        }
        let mut start = vec![0];
        let (mut herm, mut positions) = (Vec::new(), Vec::new());
        for f in 0..nf {
            for h in 0..nh {
                if used[f * nh + h] {
                    herm.push(h as u16);
                    positions.push(f * nh + h);
                }
            }
            start.push(herm.len());
        }
        let values = dense
            .chunks_exact(nf * nh)
            .flat_map(|prim| positions.iter().map(|&i| prim[i]))
            .collect();
        Self {
            start,
            herm,
            values,
        }
    }

    pub fn len(&self) -> usize {
        self.herm.len()
    }

    /// The entries' values for one primitive.
    pub fn row(&self, prim: usize) -> &[f64] {
        &self.values[prim * self.len()..][..self.len()]
    }
}

/// Shells of equal angular momentum on one atom whose exponents are all among those of the
/// first one.
pub struct Block<'a> {
    l: usize,
    pub atom: usize,
    exponents: &'a [f64],
    /// Each shell with its coefficients on `exponents` (zero where it has no primitive).
    members: Vec<(&'a Shell, Vec<f64>)>,
    /// Basis functions of all members, member by member.
    pub functions: Vec<usize>,
}

pub fn blocks(basis: &BasisSet) -> Vec<Block<'_>> {
    let mut order: Vec<usize> = (0..basis.shells.len()).collect();
    // Longest contractions first, since they can absorb the shorter ones.
    order.sort_by_key(|&i| std::cmp::Reverse(basis.shells[i].exponents.len()));
    let mut blocks: Vec<Block> = Vec::new();
    for i in order {
        let s = &basis.shells[i];
        let fits = |b: &&mut Block| {
            (b.atom, b.l) == (s.atom, s.l) && s.exponents.iter().all(|e| b.exponents.contains(e))
        };
        let functions = basis.offsets[i]..basis.offsets[i] + s.n_functions;
        let target = match blocks.iter_mut().find(fits) {
            Some(b) => b,
            None => {
                blocks.push(Block {
                    l: s.l,
                    atom: s.atom,
                    exponents: &s.exponents,
                    members: Vec::new(),
                    functions: Vec::new(),
                });
                blocks.last_mut().unwrap()
            }
        };
        let coefficient = |e: &f64| {
            let matching = s.exponents.iter().zip(&s.coefficients);
            matching.filter(|(x, _)| *x == e).map(|(_, c)| c).sum()
        };
        let coefficients = target.exponents.iter().map(coefficient).collect();
        target.members.push((s, coefficients));
        target.functions.extend(functions);
    }
    blocks
}

/// One primitive pair.
#[derive(Clone, Copy)]
pub struct Primitive {
    /// Index of its block pair within the class.
    pub pair: usize,
    pub p: f64,
    pub center: [f64; 3],
    /// Share of the first centre in P: a / p.
    pub frac_a: f64,
    /// Schwarz bound: √max (ab|ab) of this primitive pair alone.
    pub bound: f64,
    /// The same for the derivatives with respect to P and to A − B (gradient only).
    pub derivative_bound: f64,
}

/// Pairs of blocks with equal angular momenta and numbers of functions.
pub struct PairClass {
    /// Highest Hermite degree, l_a + l_b.
    pub l: usize,
    /// Functions in one pair block, n_a · n_b.
    pub nf: usize,
    /// Block indices (a, b), with l_a ≥ l_b.
    pub pairs: Vec<(usize, usize)>,
    /// Basis functions (μ, ν) of each pair, `[pair · nf + function]`.
    pub functions: Vec<(usize, usize)>,
    /// Primitives, grouped by pair and by decreasing bound within a pair.
    pub prims: Vec<Primitive>,
    /// `prims` range of each pair.
    pub ranges: Vec<std::ops::Range<usize>>,
    /// Positions in `prims` by decreasing bound.
    pub by_bound: Vec<usize>,
    /// E, scaled by √(2π^{5/2}) / p so that a quartet's prefactor is just 1/√(p + q).
    pub bra: Expansion,
    /// `bra` times (−1)^{deg h}, as it enters on the ket side.
    pub ket: Vec<f64>,
    /// ∂E/∂(A − B) at fixed P, for the gradient. Empty if both shells
    /// are on one atom, where those terms cancel.
    pub relative: Vec<Expansion>,
}

/// Dense E of one primitive pair in final functions, `[function][h]`, appended to `out`.
/// `relative = Some(k)` gives ∂E/∂(A − B)_k at fixed P instead.
fn expand(
    (a, b): (&Shell, &Shell),
    (ea, eb): (f64, f64),
    e: &[HermiteE; 3],
    scale: f64,
    relative: Option<usize>,
    table: &HermiteTable,
    out: &mut Vec<f64>,
) {
    let (ca, cb) = (cartesian_components(a.l), cartesian_components(b.l));
    let nh = n_hermite(a.l + b.l);
    let frac = ea / (ea + eb);
    let mut block = vec![0.0; ca.len() * cb.len() * nh];
    for (ia, la) in ca.iter().enumerate() {
        for (ib, lb) in cb.iter().enumerate() {
            let row = &mut block[(ia * cb.len() + ib) * nh..][..nh];
            // Moving A moves P by a/p as well: ∂_A E_t Λ_t = (∂_A E_t) Λ_t + a/p E_t Λ_{t+1}.
            // Subtracting the second part leaves the change of E at fixed P.
            let coef = |k: usize, t: usize| {
                let (i, j) = (la[k], lb[k]);
                if relative == Some(k) {
                    e[k].bra_derivative(ea, i, j, t)
                        - frac * e[k].get_or_zero(i, j, t.wrapping_sub(1))
                } else {
                    e[k].get(i, j, t)
                }
            };
            for t in 0..=la[0] + lb[0] {
                for u in 0..=la[1] + lb[1] {
                    for v in 0..=la[2] + lb[2] {
                        row[table.find([t, u, v]) as usize] =
                            scale * coef(0, t) * coef(1, u) * coef(2, v);
                    }
                }
            }
        }
    }
    let mut dims = [ca.len(), cb.len(), nh];
    for (axis, s) in [a, b].into_iter().enumerate() {
        if let Some(t) = &s.cart_to_func {
            block = transform_axis(&block, &mut dims, axis, t, s.n_functions);
        }
    }
    out.extend(block);
}

/// √max_f (f|f) for four primitive pairs, where (f|f) is the self-repulsion of the charge
/// distribution Σ_h x[f, h] Λ_h. `raise` differentiates it with respect to P.
fn self_repulsion(
    class: &PairClass,
    x: &Expansion,
    raise: Option<usize>,
    prims: [usize; LANES],
    table: &HermiteTable,
) -> [f64; LANES] {
    // Same centre: T = 0, F_n(0) = 1 / (2n + 1), and α = p/2.
    let l = 2 * (class.l + usize::from(raise.is_some()));
    let p = F64x4::from_fn(|i| class.prims[prims[i]].p);
    let mut base = vec![F64x4::ZERO; l + 1];
    let mut factor = (p + p).recip().sqrt();
    for (n, b) in base.iter_mut().enumerate() {
        *b = factor * F64x4::splat(1.0 / (2 * n + 1) as f64);
        factor = factor * (F64x4::ZERO - p);
    }
    let mut r = vec![F64x4::ZERO; n_hermite(l)];
    table.coulomb(l, [F64x4::ZERO; 3], &base, &mut r);

    let index = |h: u16| {
        let mut g = table.tuv[h as usize];
        if let Some(k) = raise {
            g[k] += 1;
        }
        g
    };
    let mut best = [0.0f64; LANES];
    for f in 0..class.nf {
        let entries = x.start[f]..x.start[f + 1];
        let mut sum = F64x4::ZERO;
        for i in entries.clone() {
            let h = index(x.herm[i]);
            let vi = F64x4::from_fn(|lane| x.row(prims[lane])[i]);
            for j in entries.clone() {
                let g = index(x.herm[j]);
                let sign = if (g[0] + g[1] + g[2]) % 2 == 1 {
                    -1.0
                } else {
                    1.0
                };
                let vj = F64x4::from_fn(|lane| sign * x.row(prims[lane])[j]);
                let pos = table.find([h[0] + g[0], h[1] + g[1], h[2] + g[2]]);
                sum = (vi * vj).mul_add(r[pos as usize], sum);
            }
        }
        for (b, v) in best.iter_mut().zip(sum.0) {
            *b = b.max(v);
        }
    }
    best.map(f64::sqrt)
}

impl PairClass {
    fn new(
        blocks: &[Block],
        pairs: Vec<(usize, usize)>,
        same_atom: bool,
        gradient: bool,
        table: &HermiteTable,
    ) -> Self {
        let (a0, b0) = (&blocks[pairs[0].0], &blocks[pairs[0].1]);
        let l = a0.l + b0.l;
        let (nf, nh) = (a0.functions.len() * b0.functions.len(), n_hermite(l));
        let relative = gradient && !same_atom;

        let mut functions = Vec::with_capacity(pairs.len() * nf);
        let mut prims = Vec::new();
        let mut dense: Vec<Vec<f64>> = vec![Vec::new(); if relative { 4 } else { 1 }];
        for (pair, &(ia, ib)) in pairs.iter().enumerate() {
            let (a, b) = (&blocks[ia], &blocks[ib]);
            let (ra, rb) = (a.members[0].0.center, b.members[0].0.center);
            let na = a.functions.len() / a.members.len();
            let nb = b.functions.len() / b.members.len();
            for fa in a.functions.chunks(na) {
                for fb in b.functions.chunks(nb) {
                    functions.extend(fa.iter().flat_map(|&i| fb.iter().map(move |&j| (i, j))));
                }
            }
            for (ka, &ea) in a.exponents.iter().enumerate() {
                for (kb, &eb) in b.exponents.iter().enumerate() {
                    let p = ea + eb;
                    let e = [0, 1, 2].map(|k| {
                        let raise = usize::from(relative);
                        HermiteE::new(a.l + raise, b.l, ea, eb, ra[k] - rb[k])
                    });
                    for (kind, out) in dense.iter_mut().enumerate() {
                        let dir = kind.checked_sub(1);
                        for (sa, ca) in &a.members {
                            for (sb, cb) in &b.members {
                                let scale = ca[ka] * cb[kb] * (2.0 * PI.powf(2.5)).sqrt() / p;
                                expand((sa, sb), (ea, eb), &e, scale, dir, table, out);
                            }
                        }
                    }
                    prims.push(Primitive {
                        pair,
                        p,
                        center: [0, 1, 2].map(|k| (ea * ra[k] + eb * rb[k]) / p),
                        frac_a: ea / p,
                        bound: 0.0,
                        derivative_bound: 0.0,
                    });
                }
            }
        }

        let mut expansions = dense.iter().map(|d| Expansion::from_dense(d, nf, nh));
        let bra = expansions.next().unwrap();
        let mut class = Self {
            l,
            nf,
            pairs,
            functions,
            prims,
            ranges: Vec::new(),
            by_bound: Vec::new(),
            ket: Vec::new(),
            bra,
            relative: expansions.collect(),
        };
        class.fill_bounds(gradient, table);
        class.sort_primitives();

        let odd: Vec<bool> = class
            .bra
            .herm
            .iter()
            .map(|&h| table.tuv[h as usize].iter().sum::<usize>() % 2 == 1)
            .collect();
        class.ket = class
            .bra
            .values
            .chunks(odd.len().max(1))
            .flat_map(|row| row.iter().zip(&odd).map(|(v, &o)| if o { -v } else { *v }))
            .collect();
        class
    }

    fn fill_bounds(&mut self, gradient: bool, table: &HermiteTable) {
        let n = self.prims.len();
        for first in (0..n).step_by(LANES) {
            let lanes = std::array::from_fn(|i| (first + i).min(n - 1));
            let bound = self_repulsion(self, &self.bra, None, lanes, table);
            let mut derivative = [0.0f64; LANES];
            if gradient {
                let raised =
                    [0, 1, 2].map(|k| self_repulsion(self, &self.bra, Some(k), lanes, table));
                let rel: Vec<_> = self
                    .relative
                    .iter()
                    .map(|x| self_repulsion(self, x, None, lanes, table))
                    .collect();
                let max = |v: &[[f64; LANES]], i: usize| v.iter().fold(0.0f64, |m, q| m.max(q[i]));
                derivative = std::array::from_fn(|i| max(&raised, i) + max(&rel, i));
            }
            for (i, &k) in lanes.iter().enumerate() {
                self.prims[k].bound = bound[i];
                self.prims[k].derivative_bound = derivative[i];
            }
        }
    }

    /// Order primitives by pair, then by decreasing bound, and move the expansions along.
    fn sort_primitives(&mut self) {
        let mut order: Vec<usize> = (0..self.prims.len()).collect();
        let prims = &self.prims;
        order.sort_by(|&i, &j| {
            let (x, y) = (&prims[i], &prims[j]);
            (x.pair.cmp(&y.pair)).then(y.bound.total_cmp(&x.bound))
        });
        for x in std::iter::once(&mut self.bra).chain(&mut self.relative) {
            x.values = order.iter().flat_map(|&i| x.row(i)).copied().collect();
        }
        self.prims = order.iter().map(|&i| self.prims[i]).collect();

        let prims = &self.prims;
        self.ranges = (0..self.pairs.len())
            .map(|k| prims.partition_point(|x| x.pair < k)..prims.partition_point(|x| x.pair <= k))
            .collect();
        self.by_bound = (0..prims.len()).collect();
        self.by_bound
            .sort_by(|&i, &j| prims[j].bound.total_cmp(&prims[i].bound));
    }

    /// Mean number of primitives per pair.
    pub fn contraction(&self) -> f64 {
        self.prims.len() as f64 / self.pairs.len() as f64
    }
}

/// All unordered pairs of blocks, by class.
pub fn pair_classes(blocks: &[Block], gradient: bool, table: &HermiteTable) -> Vec<PairClass> {
    use rayon::prelude::*;
    let mut groups: BTreeMap<_, Vec<(usize, usize)>> = BTreeMap::new();
    for i in 0..blocks.len() {
        for j in 0..=i {
            let (a, b) = if blocks[i].l >= blocks[j].l {
                (i, j)
            } else {
                (j, i)
            };
            let shape = |x: &Block| (x.l, x.members.len(), x.functions.len());
            let same_atom = blocks[a].atom == blocks[b].atom;
            let key = (shape(&blocks[a]), shape(&blocks[b]), same_atom);
            groups.entry(key).or_default().push((a, b));
        }
    }
    groups
        .into_iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|((_, _, same_atom), pairs)| PairClass::new(blocks, pairs, same_atom, gradient, table))
        .collect()
}
