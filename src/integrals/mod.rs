//! Gaussian integrals via the McMurchie–Davidson scheme.
//!
//! * [`hermite`] – E coefficients and R integrals (the core recurrences)
//! * [`one_electron`] – overlap, kinetic, nuclear-attraction blocks per shell pair
//! * [`pairs`] – shell pairs as Hermite expansions, grouped into classes for batching
//! * [`two_electron`] – electron-repulsion integrals (ERIs) and their gradient, four
//!   primitive quartets at a time
//! * [`simd`] – the four-lane number type they use
//!
//! Shell blocks are computed with Cartesian components and then transformed
//! to the final basis functions (identity for Cartesian basis sets).

pub mod hermite;
pub mod one_electron;
mod pairs;
pub mod simd;
pub mod two_electron;

use faer::Mat;
use rayon::prelude::*;

pub use two_electron::{EriTensor, compute_eri};

use crate::basis::{BasisSet, Shell};

/// Transform one axis of a row-major block from Cartesian components to basis functions.
fn transform_axis(data: &[f64], dims: &mut [usize], axis: usize, t: &[f64], nf: usize) -> Vec<f64> {
    let nc = dims[axis];
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    let mut out = vec![0.0; outer * nf * inner];
    for o in 0..outer {
        for c in 0..nc {
            for m in 0..nf {
                let w = t[c * nf + m];
                if w == 0.0 {
                    continue;
                }
                let src = &data[(o * nc + c) * inner..][..inner];
                let dst = &mut out[(o * nf + m) * inner..][..inner];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += w * s;
                }
            }
        }
    }
    dims[axis] = nf;
    out
}

/// Transform every axis of a Cartesian block whose shell has a `cart_to_func` matrix.
pub fn cartesian_to_functions(mut data: Vec<f64>, shells: &[&Shell]) -> Vec<f64> {
    let mut dims: Vec<usize> = shells.iter().map(|s| s.n_cartesian()).collect();
    for (axis, s) in shells.iter().enumerate() {
        if let Some(t) = &s.cart_to_func {
            data = transform_axis(&data, &mut dims, axis, t, s.n_functions);
        }
    }
    data
}

/// Build a symmetric one-electron matrix from a per-shell-pair Cartesian kernel.
fn assemble(basis: &BasisSet, kernel: impl Fn(&Shell, &Shell) -> Vec<f64> + Sync) -> Mat<f64> {
    let n = basis.n_basis;
    let shells = &basis.shells;
    let blocks: Vec<Vec<Vec<f64>>> = (shells.par_iter().enumerate())
        .map(|(a, sa)| {
            let row = shells[..=a].iter();
            row.map(|sb| cartesian_to_functions(kernel(sa, sb), &[sa, sb]))
                .collect()
        })
        .collect();
    let mut m = Mat::<f64>::zeros(n, n);
    for (a, sa) in shells.iter().enumerate() {
        for (b, sb) in shells.iter().enumerate().take(a + 1) {
            let block = &blocks[a][b];
            let (oa, ob, nb) = (basis.offsets[a], basis.offsets[b], sb.n_functions);
            for i in 0..sa.n_functions {
                for j in 0..nb {
                    let v = block[i * nb + j];
                    m[(oa + i, ob + j)] = v;
                    m[(ob + j, oa + i)] = v;
                }
            }
        }
    }
    m
}

/// Overlap matrix S_μν = ⟨μ|ν⟩.
pub fn overlap_matrix(basis: &BasisSet) -> Mat<f64> {
    assemble(basis, one_electron::overlap_cartesian)
}

/// Kinetic-energy matrix T_μν = ⟨μ|−½∇²|ν⟩.
pub fn kinetic_matrix(basis: &BasisSet) -> Mat<f64> {
    assemble(basis, one_electron::kinetic_cartesian)
}

/// Nuclear-attraction matrix V_μν = ⟨μ| −Σ_C Z_C/|r − R_C| |ν⟩.
pub fn nuclear_matrix(basis: &BasisSet, charges: &[(f64, [f64; 3])]) -> Mat<f64> {
    assemble(basis, |a, b| one_electron::nuclear_cartesian(a, b, charges))
}
