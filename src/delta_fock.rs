//! Pure-Rust, zero-ML-runtime $O(3)$-equivariant `DeltaFockNet` inference engine.
//!
//! Loads compact `.dfnet` checkpoints exported by `ml/delta_fock/export_rust.py`
//! and predicts the AO-basis Fock / Kohn–Sham correction matrix $\Delta F$ directly
//! from atomic numbers, nuclear coordinates (bohr), and optional screened anchor
//! matrices $(F_{\text{base}}, S)$.
//!
//! Every AO block $(l_a, l_b)$ with $l \in \{0, 1, 2\}$ is constructed as a smooth,
//! exact $O(3)$-equivariant linear combination of a shared tensor basis (identical
//! to `ml/delta_fock/equiv.py`), parallelised across atom pairs with `rayon`.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use faer::{Accum, Mat, MatRef, Par, linalg::matmul::matmul};
use rayon::prelude::*;
use serde::Deserialize;

use crate::{Error, Result, bail};

const MAGIC: &[u8; 8] = b"DFNET001";
const N_NODE_PHYS: usize = 18;
const N_EDGE_PHYS: usize = 10;

/// Model hyperparameters deserialised from the `.dfnet` header.
#[derive(Debug, Clone, Deserialize)]
pub struct DeltaFockConfig {
    pub element_shells: HashMap<String, Vec<usize>>,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_rbf: usize,
    pub r_min: f32,
    pub cutoff: f32,
    pub v_head: usize,
    #[serde(default)]
    pub use_ln: bool,
    #[serde(default)]
    pub use_phys_in: bool,
    #[serde(default)]
    pub base: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub basis: String,
}

#[derive(Debug, Deserialize)]
struct TensorDesc {
    name: String,
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

#[derive(Debug, Deserialize)]
struct FileHeader {
    config: DeltaFockConfig,
    tensors: Vec<TensorDesc>,
}

// One input value feeds a contiguous tile of independent output channels. Fixed
// tile widths let LLVM vectorize without reassociating a dot product.
const OUTPUT_TILE: usize = 16;

#[derive(Debug, Clone)]
struct Linear {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<[f32; OUTPUT_TILE]>, // [output tile][input][output lane]
    bias: Vec<[f32; OUTPUT_TILE]>,
}

impl Linear {
    fn from_rows(in_dim: usize, out_dim: usize, rows: &[f32], bias: Option<&[f32]>) -> Self {
        let n_tiles = out_dim.div_ceil(OUTPUT_TILE);
        let mut weight = vec![[0.0; OUTPUT_TILE]; n_tiles * in_dim];
        let mut packed_bias = vec![[0.0; OUTPUT_TILE]; n_tiles];
        for o in 0..out_dim {
            let tile = o / OUTPUT_TILE;
            let lane = o % OUTPUT_TILE;
            for i in 0..in_dim {
                weight[tile * in_dim + i][lane] = rows[o * in_dim + i];
            }
            if let Some(b) = bias {
                packed_bias[tile][lane] = b[o];
            }
        }
        Self {
            in_dim,
            out_dim,
            weight,
            bias: packed_bias,
        }
    }

    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for ((dst, weights), &bias) in out
            .chunks_mut(OUTPUT_TILE)
            .zip(self.weight.chunks_exact(self.in_dim))
            .zip(&self.bias)
        {
            let mut acc = bias;
            for (&xi, w) in x.iter().zip(weights) {
                for k in 0..OUTPUT_TILE {
                    acc[k] += xi * w[k];
                }
            }
            dst.copy_from_slice(&acc[..dst.len()]);
        }
    }

    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        self.forward(x, &mut out);
        out
    }

    /// Mix `in_dim` 3-vectors `[in_dim][3]` -> `out_dim` 3-vectors `[out_dim][3]`.
    fn mix_vecs(&self, vecs: &[[f32; 3]], out: &mut [[f32; 3]]) {
        debug_assert_eq!(vecs.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for (dst, weights) in out
            .chunks_mut(OUTPUT_TILE)
            .zip(self.weight.chunks_exact(self.in_dim))
        {
            let mut xyz = [[0.0; OUTPUT_TILE]; 3];
            for (v, w) in vecs.iter().zip(weights) {
                for axis in 0..3 {
                    for k in 0..OUTPUT_TILE {
                        xyz[axis][k] += v[axis] * w[k];
                    }
                }
            }
            for (k, v) in dst.iter_mut().enumerate() {
                *v = [xyz[0][k], xyz[1][k], xyz[2][k]];
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    #[inline]
    fn apply_in_place(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean: f32 = x.iter().sum::<f32>() / n;
        let var: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
        for ((xi, &w), &b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *xi = (*xi - mean) * inv_std * w + b;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Column-major affine projection shared across a batch of atoms or edges.
#[derive(Debug, Clone)]
struct BatchedLinear {
    weight: Mat<f32>,
    bias: Vec<f32>,
}

impl BatchedLinear {
    fn forward(&self, input: MatRef<'_, f32>) -> Mat<f32> {
        let mut output = Mat::from_fn(self.bias.len(), input.ncols(), |i, _| self.bias[i]);
        matmul(&mut output, Accum::Add, &self.weight, input, 1.0, Par::Seq);
        output
    }
}

#[derive(Debug, Clone)]
struct BatchedMlp {
    hidden: BatchedLinear,
    output: BatchedLinear,
}

impl BatchedMlp {
    fn forward(&self, input: MatRef<'_, f32>) -> Mat<f32> {
        let mut hidden = self.hidden.forward(input);
        for i in 0..hidden.ncols() {
            for x in hidden.col_as_slice_mut(i) {
                *x = silu(*x);
            }
        }
        self.output.forward(hidden.as_ref())
    }
}

struct Edge {
    src: usize,
    dst: usize,
    u: [f32; 3],
}

#[derive(Debug, Clone)]
struct PaiNNLayer {
    msg_node: BatchedMlp,
    msg_rbf: BatchedLinear,
    vector_weight: Mat<f32>,
    update: BatchedMlp,
    norm: Option<LayerNorm>,
}

#[derive(Debug, Clone)]
struct ShellPair {
    ia: usize,
    ib: usize,
    oa: usize,
    da: usize,
    ob: usize,
    db: usize,
}

#[derive(Debug, Clone)]
struct BlockGroup {
    key: (usize, usize),
    items: Vec<ShellPair>,
    c0: usize,
    bdim: usize,
}

#[derive(Debug, Clone)]
struct BlockHead {
    n_ao_a: usize,
    n_ao_b: usize,
    v_in: usize,
    symmetric: bool,
    vec_mix: Linear,
    coeff_0: Linear,
    coeff_2: Linear,
    groups: Vec<BlockGroup>,
    need_01: bool,
    need_11: bool,
    need_d: bool,
    need_12: bool,
    need_22: bool,
}

fn basis_dim(key: (usize, usize)) -> usize {
    match key {
        (0, 0) => 1,
        (0, 1) | (1, 0) => 5,
        (1, 1) => 14,
        (0, 2) | (2, 0) => 10,
        (1, 2) | (2, 1) => 21,
        (2, 2) => 31,
        _ => panic!("unsupported shell pair {key:?}"),
    }
}

fn make_d_tensors() -> [[[f32; 3]; 3]; 5] {
    let mut t = [[[0.0f32; 3]; 3]; 5];
    let s2 = std::f32::consts::FRAC_1_SQRT_2;
    let s6 = 1.0f32 / 6.0f32.sqrt();
    t[0][0][1] = s2;
    t[0][1][0] = s2;
    t[1][1][2] = s2;
    t[1][2][1] = s2;
    t[2][0][0] = -s6;
    t[2][1][1] = -s6;
    t[2][2][2] = 2.0 * s6;
    t[3][0][2] = s2;
    t[3][2][0] = s2;
    t[4][0][0] = s2;
    t[4][1][1] = -s2;
    t
}

impl BlockHead {
    fn new(
        shells_a: &[usize],
        shells_b: &[usize],
        v_in: usize,
        symmetric: bool,
        vec_mix: Linear,
        coeff_0: Linear,
        coeff_2: Linear,
    ) -> Self {
        let n_ao_a: usize = shells_a.iter().map(|&l| 2 * l + 1).sum();
        let n_ao_b: usize = shells_b.iter().map(|&l| 2 * l + 1).sum();

        let mut order: Vec<(usize, usize)> = Vec::new();
        let mut by_key: HashMap<(usize, usize), Vec<ShellPair>> = HashMap::new();
        let mut oa = 0;
        for (ia, &la) in shells_a.iter().enumerate() {
            let da = 2 * la + 1;
            let mut ob = 0;
            for (ib, &lb) in shells_b.iter().enumerate() {
                let db = 2 * lb + 1;
                if symmetric && ib < ia {
                    ob += db;
                    continue;
                }
                let key = (la, lb);
                if !by_key.contains_key(&key) {
                    order.push(key);
                }
                by_key.entry(key).or_default().push(ShellPair {
                    ia,
                    ib,
                    oa,
                    da,
                    ob,
                    db,
                });
                ob += db;
            }
            oa += da;
        }

        let mut groups = Vec::with_capacity(order.len());
        let mut c0 = 0;
        let (mut need_01, mut need_11, mut need_d, mut need_12, mut need_22) =
            (false, false, false, false, false);
        for key in order {
            let items = by_key.remove(&key).unwrap();
            let bdim = basis_dim(key);
            let cnt = items.len();
            match key {
                (0, 1) | (1, 0) => need_01 = true,
                (1, 1) => need_11 = true,
                (0, 2) | (2, 0) => need_d = true,
                (1, 2) | (2, 1) => {
                    need_d = true;
                    need_12 = true;
                }
                (2, 2) => {
                    need_d = true;
                    need_22 = true;
                }
                _ => {}
            }
            groups.push(BlockGroup {
                key,
                items,
                c0,
                bdim,
            });
            c0 += cnt * bdim;
        }

        Self {
            n_ao_a,
            n_ao_b,
            v_in,
            symmetric,
            vec_mix,
            coeff_0,
            coeff_2,
            groups,
            need_01,
            need_11,
            need_d,
            need_12,
            need_22,
        }
    }

    /// Predict one `(n_ao_a x n_ao_b)` block in row-major order.
    #[allow(clippy::needless_range_loop)]
    fn forward_one(
        &self,
        scal: &[f32],
        vecs: &[[f32; 3]],
        q_sym: &[[[f32; 3]; 3]; 4],
        d_t: &[[[f32; 3]; 3]; 5],
    ) -> Vec<f32> {
        let mut e5 = [[0.0f32; 3]; 5];
        self.vec_mix.mix_vecs(vecs, &mut e5);
        if self.v_in >= 5 {
            for k in 0..5 {
                e5[k][0] += vecs[k][0];
                e5[k][1] += vecs[k][1];
                e5[k][2] += vecs[k][2];
            }
        }
        for v in &mut e5 {
            let inv = 1.0f32 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1.0f32).sqrt();
            v[0] *= inv;
            v[1] *= inv;
            v[2] *= inv;
        }

        // Hidden scalar MLP -> coefficients
        let mut h = self.coeff_0.forward_vec(scal);
        for v in &mut h {
            *v = silu(*v);
        }
        let coeffs = self.coeff_2.forward_vec(&h);

        // Shared tensor basis (allocated on stack)
        let _ = self.need_01;
        let mut b11 = [[[0.0f32; 3]; 3]; 14];
        if self.need_11 {
            b11[0] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut idx = 1;
            for a in 0..3 {
                for b in 0..3 {
                    for i in 0..3 {
                        for j in 0..3 {
                            b11[idx][i][j] = e5[a][i] * e5[b][j];
                        }
                    }
                    idx += 1;
                }
            }
            b11[10..14].copy_from_slice(q_sym);
        }

        let mut d6 = [[0.0f32; 5]; 6];
        let mut dq = [[0.0f32; 5]; 4];
        let mut b02 = [[0.0f32; 5]; 10];
        let mut b12 = [[[0.0f32; 5]; 3]; 21];
        let mut b22 = [[[0.0f32; 5]; 5]; 31];
        if self.need_d {
            const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
            for (q, &(ia, ib)) in PAIRS.iter().enumerate() {
                for m in 0..5 {
                    let mut acc = 0.0f32;
                    for i in 0..3 {
                        for j in 0..3 {
                            acc += e5[ia][i] * d_t[m][i][j] * e5[ib][j];
                        }
                    }
                    d6[q][m] = acc;
                    b02[q][m] = acc;
                }
            }
            for k in 0..4 {
                for m in 0..5 {
                    let mut acc = 0.0f32;
                    for i in 0..3 {
                        for j in 0..3 {
                            acc += q_sym[k][i][j] * d_t[m][i][j];
                        }
                    }
                    dq[k][m] = acc;
                    b02[6 + k][m] = acc;
                }
            }

            if self.need_12 {
                let mut idx = 0;
                for a in 0..3 {
                    for q in 0..6 {
                        for i in 0..3 {
                            for m in 0..5 {
                                b12[idx][i][m] = e5[a][i] * d6[q][m];
                            }
                        }
                        idx += 1;
                    }
                }
                for a in 0..3 {
                    for i in 0..3 {
                        for m in 0..5 {
                            let mut acc = 0.0f32;
                            for j in 0..3 {
                                acc += d_t[m][i][j] * e5[a][j];
                            }
                            b12[18 + a][i][m] = acc;
                        }
                    }
                }
            }

            if self.need_22 {
                for m in 0..5 {
                    b22[0][m][m] = 1.0;
                }
                let d5: [[f32; 5]; 5] = [d6[0], d6[1], d6[2], dq[0], dq[1]];
                let mut idx = 1;
                for p in 0..5 {
                    for q in 0..5 {
                        for m in 0..5 {
                            for n in 0..5 {
                                b22[idx][m][n] = d5[p][m] * d5[q][n];
                            }
                        }
                        idx += 1;
                    }
                }
                let mut te0 = [[0.0f32; 3]; 5];
                for m in 0..5 {
                    for i in 0..3 {
                        te0[m][i] = d_t[m][i][0] * e5[0][0]
                            + d_t[m][i][1] * e5[0][1]
                            + d_t[m][i][2] * e5[0][2];
                    }
                }
                for m in 0..5 {
                    for n in 0..5 {
                        b22[26][m][n] =
                            te0[m][0] * te0[n][0] + te0[m][1] * te0[n][1] + te0[m][2] * te0[n][2];
                    }
                }
                for k in 0..4 {
                    // temp[d][i][p] = sum_j d_t[d][i][j] * q_sym[k][j][p]
                    let mut tmp = [[[0.0f32; 3]; 3]; 5];
                    for m in 0..5 {
                        for i in 0..3 {
                            for p in 0..3 {
                                tmp[m][i][p] = d_t[m][i][0] * q_sym[k][0][p]
                                    + d_t[m][i][1] * q_sym[k][1][p]
                                    + d_t[m][i][2] * q_sym[k][2][p];
                            }
                        }
                    }
                    for m in 0..5 {
                        for n in 0..5 {
                            let mut acc = 0.0f32;
                            for i in 0..3 {
                                for p in 0..3 {
                                    acc += tmp[m][i][p] * d_t[n][p][i];
                                }
                            }
                            b22[27 + k][m][n] = acc;
                        }
                    }
                }
            }
        }

        let mut out = vec![0.0f32; self.n_ao_a * self.n_ao_b];
        let nb = self.n_ao_b;

        for grp in &self.groups {
            for (k, sp) in grp.items.iter().enumerate() {
                let w = &coeffs[grp.c0 + k * grp.bdim..grp.c0 + (k + 1) * grp.bdim];
                let mut blk = [[0.0f32; 5]; 5];
                match grp.key {
                    (0, 0) => blk[0][0] = w[0],
                    (0, 1) => {
                        for j in 0..3 {
                            let mut acc = 0.0f32;
                            for b in 0..5 {
                                acc += w[b] * e5[b][j];
                            }
                            blk[0][j] = acc;
                        }
                    }
                    (1, 0) => {
                        for i in 0..3 {
                            let mut acc = 0.0f32;
                            for b in 0..5 {
                                acc += w[b] * e5[b][i];
                            }
                            blk[i][0] = acc;
                        }
                    }
                    (1, 1) => {
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut acc = 0.0f32;
                                for b in 0..14 {
                                    acc += w[b] * b11[b][i][j];
                                }
                                blk[i][j] = acc;
                            }
                        }
                    }
                    (0, 2) => {
                        for j in 0..5 {
                            let mut acc = 0.0f32;
                            for b in 0..10 {
                                acc += w[b] * b02[b][j];
                            }
                            blk[0][j] = acc;
                        }
                    }
                    (2, 0) => {
                        for i in 0..5 {
                            let mut acc = 0.0f32;
                            for b in 0..10 {
                                acc += w[b] * b02[b][i];
                            }
                            blk[i][0] = acc;
                        }
                    }
                    (1, 2) => {
                        for i in 0..3 {
                            for j in 0..5 {
                                let mut acc = 0.0f32;
                                for b in 0..21 {
                                    acc += w[b] * b12[b][i][j];
                                }
                                blk[i][j] = acc;
                            }
                        }
                    }
                    (2, 1) => {
                        for i in 0..5 {
                            for j in 0..3 {
                                let mut acc = 0.0f32;
                                for b in 0..21 {
                                    acc += w[b] * b12[b][j][i];
                                }
                                blk[i][j] = acc;
                            }
                        }
                    }
                    (2, 2) => {
                        for i in 0..5 {
                            for j in 0..5 {
                                let mut acc = 0.0f32;
                                for b in 0..31 {
                                    acc += w[b] * b22[b][i][j];
                                }
                                blk[i][j] = acc;
                            }
                        }
                    }
                    _ => unreachable!(),
                }

                if self.symmetric {
                    if sp.ia == sp.ib {
                        for i in 0..sp.da {
                            for j in 0..sp.db {
                                out[(sp.oa + i) * nb + (sp.ob + j)] = 0.5 * (blk[i][j] + blk[j][i]);
                            }
                        }
                    } else {
                        for i in 0..sp.da {
                            for j in 0..sp.db {
                                out[(sp.oa + i) * nb + (sp.ob + j)] = blk[i][j];
                                out[(sp.ob + j) * nb + (sp.oa + i)] = blk[i][j];
                            }
                        }
                    }
                } else {
                    for i in 0..sp.da {
                        for j in 0..sp.db {
                            out[(sp.oa + i) * nb + (sp.ob + j)] = blk[i][j];
                        }
                    }
                }
            }
        }
        out
    }
}

/// Loaded pure-Rust `DeltaFockNet` ready for fast single- or multi-threaded inference.
#[derive(Debug, Clone)]
pub struct DeltaFockModel {
    pub config: DeltaFockConfig,
    element_shells: HashMap<u8, Vec<usize>>,
    l_masks: HashMap<u8, [Vec<usize>; 3]>,
    z_to_idx: HashMap<u8, usize>,
    embed: Vec<f32>, // [n_el, hidden]
    rbf_centers: Vec<f32>,
    rbf_gamma: f32,
    node_phys_enc_0: Option<Linear>,
    node_phys_enc_2: Option<Linear>,
    node_phys_vec_w: Option<Linear>,
    edge_phys_rbf: Option<Linear>,
    layers: Vec<PaiNNLayer>,
    node_v_proj: Linear,
    edge_v_proj_a: Linear,
    edge_v_proj_b: Linear,
    quad_node_0: Linear,
    quad_node_2: Linear,
    quad_rbf: Linear,
    edge_mlp_0: Linear,
    edge_mlp_2: Linear,
    onsite_heads: HashMap<u8, BlockHead>,
    offsite_heads: HashMap<(u8, u8), BlockHead>,
    d_tensors: [[[f32; 3]; 3]; 5],
}

impl DeltaFockModel {
    /// Load a `.dfnet` binary checkpoint exported by `ml/delta_fock/export_rust.py`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| Error(format!("read {}: {e}", path.as_ref().display())))?;
        Self::from_bytes(&bytes)
    }

    /// Load a `.dfnet` binary checkpoint from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 12 || &bytes[0..8] != MAGIC {
            bail!("invalid .dfnet magic header");
        }
        let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if bytes.len() < 12 + header_len {
            bail!("truncated .dfnet header");
        }
        let header: FileHeader = serde_json::from_slice(&bytes[12..12 + header_len])
            .map_err(|e| Error(format!("parse .dfnet header: {e}")))?;
        let payload_bytes = &bytes[12 + header_len..];
        if !payload_bytes.len().is_multiple_of(4) {
            bail!("misaligned .dfnet float32 payload");
        }
        let payload: Vec<f32> = payload_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        let mut tmap: HashMap<String, (&[usize], &[f32])> = HashMap::new();
        for td in &header.tensors {
            if td.offset + td.len > payload.len() {
                bail!("tensor '{}' out of bounds in .dfnet payload", td.name);
            }
            tmap.insert(
                td.name.clone(),
                (&td.shape, &payload[td.offset..td.offset + td.len]),
            );
        }

        let linear_params = |prefix: &str, has_bias: bool| {
            let w_name = format!("{prefix}.weight");
            let (shape, data) = *tmap
                .get(&w_name)
                .ok_or_else(|| Error(format!("missing tensor {w_name}")))?;
            if shape.len() != 2 {
                bail!("expected 2D weight for {w_name}, got {shape:?}");
            }
            let bias = if has_bias {
                let b_name = format!("{prefix}.bias");
                let (_, bd) = *tmap
                    .get(&b_name)
                    .ok_or_else(|| Error(format!("missing tensor {b_name}")))?;
                Some(bd)
            } else {
                None
            };
            if shape[0].checked_mul(shape[1]) != Some(data.len())
                || bias.is_some_and(|b| b.len() != shape[0])
            {
                bail!("tensor dimensions disagree with payload for {prefix}");
            }
            Ok((shape, data, bias))
        };
        let get_linear = |prefix: &str, has_bias: bool| -> Result<Linear> {
            let (shape, data, bias) = linear_params(prefix, has_bias)?;
            Ok(Linear::from_rows(shape[1], shape[0], data, bias))
        };

        let get_batched_linear = |prefix: &str| -> Result<BatchedLinear> {
            let (shape, data, bias) = linear_params(prefix, true)?;
            Ok(BatchedLinear {
                weight: Mat::from_fn(shape[0], shape[1], |i, j| data[i * shape[1] + j]),
                bias: bias.unwrap().to_vec(),
            })
        };

        let get_batched_mlp = |prefix: &str| -> Result<BatchedMlp> {
            Ok(BatchedMlp {
                hidden: get_batched_linear(&format!("{prefix}.0"))?,
                output: get_batched_linear(&format!("{prefix}.2"))?,
            })
        };

        let get_ln = |prefix: &str| -> Result<LayerNorm> {
            let (_, wd) = *tmap
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| Error(format!("missing {prefix}.weight")))?;
            let (_, bd) = *tmap
                .get(&format!("{prefix}.bias"))
                .ok_or_else(|| Error(format!("missing {prefix}.bias")))?;
            Ok(LayerNorm {
                weight: wd.to_vec(),
                bias: bd.to_vec(),
            })
        };

        let cfg = header.config;
        let mut elements: Vec<u8> = Vec::new();
        let mut element_shells: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut l_masks: HashMap<u8, [Vec<usize>; 3]> = HashMap::new();
        for (k, shs) in &cfg.element_shells {
            let z: u8 = k
                .parse()
                .map_err(|e| Error(format!("invalid Z '{k}': {e}")))?;
            elements.push(z);
            element_shells.insert(z, shs.clone());
            let mut lm = [Vec::new(), Vec::new(), Vec::new()];
            let mut off = 0;
            for &l in shs {
                let d = 2 * l + 1;
                for m in 0..d {
                    lm[l].push(off + m);
                }
                off += d;
            }
            l_masks.insert(z, lm);
        }
        elements.sort_unstable();
        let z_to_idx: HashMap<u8, usize> =
            elements.iter().enumerate().map(|(i, &z)| (z, i)).collect();

        let embed = tmap
            .get("embed.weight")
            .ok_or_else(|| Error("missing embed.weight".into()))?
            .1
            .to_vec();
        let rbf_centers = tmap
            .get("rbf.centers")
            .ok_or_else(|| Error("missing rbf.centers".into()))?
            .1
            .to_vec();
        let step = (cfg.cutoff - cfg.r_min) / (cfg.n_rbf as f32 - 1.0);
        let rbf_gamma = 0.5 / (step * step);

        let (node_phys_enc_0, node_phys_enc_2, node_phys_vec_w, edge_phys_rbf) = if cfg.use_phys_in
        {
            (
                Some(get_linear("node_phys_enc.0", true)?),
                Some(get_linear("node_phys_enc.2", true)?),
                Some(get_linear("node_phys_vec_w", false)?),
                Some(get_linear("edge_phys_rbf", true)?),
            )
        } else {
            (None, None, None, None)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("layers.{l}");
            let vector_weights = |name| -> Result<&[f32]> {
                let (shape, weights, _) = linear_params(&format!("{p}.{name}"), false)?;
                if shape != [cfg.hidden, cfg.hidden] {
                    bail!("unexpected vector projection shape in {p}.{name}: {shape:?}");
                }
                Ok(weights)
            };
            let u = vector_weights("vec_u")?;
            let w = vector_weights("vec_w")?;
            layers.push(PaiNNLayer {
                msg_node: get_batched_mlp(&format!("{p}.msg_node"))?,
                msg_rbf: get_batched_linear(&format!("{p}.msg_rbf"))?,
                vector_weight: Mat::from_fn(2 * cfg.hidden, cfg.hidden, |i, j| {
                    if i < cfg.hidden {
                        u[i * cfg.hidden + j]
                    } else {
                        w[(i - cfg.hidden) * cfg.hidden + j]
                    }
                }),
                update: get_batched_mlp(&format!("{p}.upd_mlp"))?,
                norm: if cfg.use_ln {
                    Some(get_ln(&format!("{p}.norm"))?)
                } else {
                    None
                },
            });
        }

        let mut onsite_heads = HashMap::new();
        let onsite_v_in = cfg.v_head + if cfg.use_phys_in { 2 } else { 0 };
        for &z in &elements {
            let p = format!("onsite_heads.{z}");
            let sh = &element_shells[&z];
            onsite_heads.insert(
                z,
                BlockHead::new(
                    sh,
                    sh,
                    onsite_v_in,
                    true,
                    get_linear(&format!("{p}.vec_mix"), false)?,
                    get_linear(&format!("{p}.coeff_head.0"), true)?,
                    get_linear(&format!("{p}.coeff_head.2"), true)?,
                ),
            );
        }

        let mut offsite_heads = HashMap::new();
        let offsite_v_in = 2 * cfg.v_head + 1;
        for (i, &za) in elements.iter().enumerate() {
            for &zb in &elements[i..] {
                let p = format!("offsite_heads.{za}_{zb}");
                offsite_heads.insert(
                    (za, zb),
                    BlockHead::new(
                        &element_shells[&za],
                        &element_shells[&zb],
                        offsite_v_in,
                        false,
                        get_linear(&format!("{p}.vec_mix"), false)?,
                        get_linear(&format!("{p}.coeff_head.0"), true)?,
                        get_linear(&format!("{p}.coeff_head.2"), true)?,
                    ),
                );
            }
        }

        Ok(Self {
            config: cfg,
            element_shells,
            l_masks,
            z_to_idx,
            embed,
            rbf_centers,
            rbf_gamma,
            node_phys_enc_0,
            node_phys_enc_2,
            node_phys_vec_w,
            edge_phys_rbf,
            layers,
            node_v_proj: get_linear("node_v_proj", false)?,
            edge_v_proj_a: get_linear("edge_v_proj_a", false)?,
            edge_v_proj_b: get_linear("edge_v_proj_b", false)?,
            quad_node_0: get_linear("quad_node.0", true)?,
            quad_node_2: get_linear("quad_node.2", true)?,
            quad_rbf: get_linear("quad_rbf", true)?,
            edge_mlp_0: get_linear("edge_mlp.0", true)?,
            edge_mlp_2: get_linear("edge_mlp.2", true)?,
            onsite_heads,
            offsite_heads,
            d_tensors: make_d_tensors(),
        })
    }

    #[inline]
    fn append_rbf(&self, d: f32, values: &mut Vec<f32>) -> f32 {
        let env = if d < self.config.cutoff {
            0.5 * ((PI * d.min(self.config.cutoff) / self.config.cutoff).cos() + 1.0)
        } else {
            0.0
        };
        values.extend(
            self.rbf_centers
                .iter()
                .map(|&c| (-self.rbf_gamma * (d - c) * (d - c)).exp() * env),
        );
        env
    }

    #[allow(clippy::type_complexity)]
    fn extract_node_phys(
        &self,
        z: &[u8],
        ao_off: &[usize],
        f_base: &Mat<f64>,
        s_mat: &Mat<f64>,
    ) -> (
        Vec<[f32; N_NODE_PHYS]>,
        Vec<[[f32; 3]; 2]>,
        Vec<[[[f32; 3]; 3]; 2]>,
    ) {
        let n = z.len();
        let mut node_s = vec![[0.0f32; N_NODE_PHYS]; n];
        let mut node_v = vec![[[0.0f32; 3]; 2]; n];
        let mut node_q = vec![[[[0.0f32; 3]; 3]; 2]; n];

        for i in 0..n {
            let o0 = ao_off[i];
            let o1 = ao_off[i + 1];
            let sz = o1 - o0;
            let shs = &self.element_shells[&z[i]];
            let mut soffs = Vec::with_capacity(shs.len() + 1);
            soffs.push(0usize);
            for &l in shs {
                soffs.push(soffs.last().unwrap() + 2 * l + 1);
            }

            let mut s_idx = Vec::new();
            let mut p_idx = Vec::new();
            let mut d_idx = Vec::new();
            let mut iso_diag = vec![0.0f32; sz];

            for (k, &l) in shs.iter().enumerate() {
                let a0 = soffs[k];
                let a1 = soffs[k + 1];
                let dim = 2 * l + 1;
                let mut tr_sum = 0.0f32;
                for m in a0..a1 {
                    tr_sum += f_base[(o0 + m, o0 + m)] as f32;
                }
                let tr_mean = tr_sum / (dim as f32);
                iso_diag[a0..a1].fill(tr_mean);
                let mut aniso_sq = 0.0f32;
                for r in a0..a1 {
                    for c in a0..a1 {
                        let v =
                            f_base[(o0 + r, o0 + c)] as f32 - if r == c { tr_mean } else { 0.0 };
                        aniso_sq += v * v;
                    }
                }
                if k < 6 {
                    node_s[i][k] = tr_mean.asinh();
                    node_s[i][6 + k] = aniso_sq.sqrt().asinh();
                }
                match l {
                    0 => s_idx.push((a0, a1)),
                    1 => p_idx.push((a0, a1)),
                    2 => d_idx.push((a0, a1)),
                    _ => {}
                }
            }

            let mut faa_sq = 0.0f32;
            let mut faa_noiso_sq = 0.0f32;
            let mut saa_noid_sq = 0.0f32;
            for r in 0..sz {
                for c in 0..sz {
                    let fv = f_base[(o0 + r, o0 + c)] as f32;
                    let sv = s_mat[(o0 + r, o0 + c)] as f32;
                    faa_sq += fv * fv;
                    let dfv = fv - if r == c { iso_diag[r] } else { 0.0 };
                    faa_noiso_sq += dfv * dfv;
                    let dsv = sv - if r == c { 1.0 } else { 0.0 };
                    saa_noid_sq += dsv * dsv;
                }
            }
            node_s[i][12] = faa_sq.sqrt().asinh();
            node_s[i][13] = faa_noiso_sq.sqrt().asinh();
            node_s[i][14] = saa_noid_sq.sqrt().asinh();

            let sector_norm = |la: &[(usize, usize)], lb: &[(usize, usize)]| -> f32 {
                if la.is_empty() || lb.is_empty() {
                    return 0.0;
                }
                let mut acc = 0.0f32;
                for &(a0, a1) in la {
                    for &(b0, b1) in lb {
                        for r in a0..a1 {
                            for c in b0..b1 {
                                let v = f_base[(o0 + r, o0 + c)] as f32;
                                acc += v * v;
                            }
                        }
                    }
                }
                (acc + 1e-12f32).sqrt().asinh()
            };
            node_s[i][15] = sector_norm(&s_idx, &p_idx);
            node_s[i][16] = sector_norm(&s_idx, &d_idx);
            node_s[i][17] = sector_norm(&p_idx, &d_idx);

            if !s_idx.is_empty() && !p_idx.is_empty() {
                for (pk, &(p0, _)) in p_idx.iter().take(2).enumerate() {
                    let mut v_sum = [0.0f32; 3];
                    for &(s0, _) in &s_idx {
                        for c in 0..3 {
                            v_sum[c] += f_base[(o0 + s0, o0 + p0 + c)] as f32;
                        }
                    }
                    let inv = 1.0f32
                        / (v_sum[0] * v_sum[0] + v_sum[1] * v_sum[1] + v_sum[2] * v_sum[2] + 1.0)
                            .sqrt();
                    node_v[i][pk] = [v_sum[0] * inv, v_sum[1] * inv, v_sum[2] * inv];
                }
            }

            for (pk, &(p0, _)) in p_idx.iter().take(2).enumerate() {
                let mut bpp = [[0.0f32; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        bpp[r][c] = 0.5
                            * (f_base[(o0 + p0 + r, o0 + p0 + c)] as f32
                                + f_base[(o0 + p0 + c, o0 + p0 + r)] as f32);
                    }
                }
                let tr = (bpp[0][0] + bpp[1][1] + bpp[2][2]) / 3.0;
                let mut qpp = bpp;
                qpp[0][0] -= tr;
                qpp[1][1] -= tr;
                qpp[2][2] -= tr;
                let mut sq = 0.0f32;
                for row in &qpp {
                    for &v in row {
                        sq += v * v;
                    }
                }
                let inv = 1.0f32 / (sq + 1.0).sqrt();
                for r in 0..3 {
                    for c in 0..3 {
                        node_q[i][pk][r][c] = qpp[r][c] * inv;
                    }
                }
            }
        }
        (node_s, node_v, node_q)
    }

    fn extract_pair_phys(
        &self,
        z: &[u8],
        ao_off: &[usize],
        a: usize,
        b: usize,
        f_base: &Mat<f64>,
        s_mat: &Mat<f64>,
    ) -> [f32; N_EDGE_PHYS] {
        let (oa0, oa1) = (ao_off[a], ao_off[a + 1]);
        let (ob0, ob1) = (ao_off[b], ao_off[b + 1]);
        let mut ss = 0.0f32;
        let mut ff = 0.0f32;
        let mut sf = 0.0f32;
        for r in oa0..oa1 {
            for c in ob0..ob1 {
                let sv = s_mat[(r, c)] as f32;
                let fv = f_base[(r, c)] as f32;
                ss += sv * sv;
                ff += fv * fv;
                sf += sv * fv;
            }
        }
        let sn = (ss + 1e-12f32).sqrt();
        let fn_ = (ff + 1e-12f32).sqrt();

        let ma = &self.l_masks[&z[a]];
        let mb = &self.l_masks[&z[b]];
        let sub_sq = |la: usize, lb: usize| -> f32 {
            let mut acc = 0.0f32;
            for &r in &ma[la] {
                for &c in &mb[lb] {
                    let v = f_base[(oa0 + r, ob0 + c)] as f32;
                    acc += v * v;
                }
            }
            acc
        };
        let d_tot = sub_sq(0, 2) + sub_sq(2, 0) + sub_sq(1, 2) + sub_sq(2, 1) + sub_sq(2, 2);
        [
            sn,
            sn.ln_1p(),
            fn_.asinh(),
            sf.asinh(),
            ss.asinh(),
            ff.asinh(),
            (sub_sq(0, 0) + 1e-12f32).sqrt().asinh(),
            (sub_sq(0, 1) + sub_sq(1, 0) + 1e-12f32).sqrt().asinh(),
            (sub_sq(1, 1) + 1e-12f32).sqrt().asinh(),
            (d_tot + 1e-12f32).sqrt().asinh(),
        ]
    }

    #[allow(clippy::needless_range_loop)]
    fn pass_messages(
        &self,
        edges: &[Edge],
        radial_features: &[f32],
        s: &mut [Vec<f32>],
        v: &mut [Vec<[f32; 3]>],
    ) {
        let n = s.len();
        let h_dim = self.config.hidden;
        let radial =
            MatRef::from_column_major_slice(radial_features, self.config.n_rbf, edges.len());
        const EDGE_BATCH: usize = 128;
        let mut vector_input = Mat::<f32>::zeros(h_dim, 3 * n);
        let mut vector_output = Mat::<f32>::zeros(2 * h_dim, 3 * n);
        for layer in &self.layers {
            // Precompute msg_node(s[i]) once per atom
            let node_input = Mat::from_fn(h_dim, n, |k, i| s[i][k]);
            let msg_s = layer.msg_node.forward(node_input.as_ref());

            let mut ds = vec![vec![0.0f32; h_dim]; n];
            let mut dv = vec![vec![[0.0f32; 3]; h_dim]; n];
            // Limit the filter scratch space while preserving edge reduction order.
            for (batch, edges) in edges.chunks(EDGE_BATCH).enumerate() {
                let filters = layer
                    .msg_rbf
                    .forward(radial.subcols(batch * EDGE_BATCH, edges.len()));
                for (j, e) in edges.iter().enumerate() {
                    let rbf_proj = filters.col_as_slice(j);
                    let ms = msg_s.col_as_slice(e.src);
                    let vs = &v[e.src];
                    let dsi = &mut ds[e.dst];
                    let dvi = &mut dv[e.dst];
                    for k in 0..h_dim {
                        let phi_s = ms[k] * rbf_proj[k];
                        let phi_vv = ms[h_dim + k] * rbf_proj[h_dim + k];
                        let phi_vs = ms[2 * h_dim + k] * rbf_proj[2 * h_dim + k];
                        dsi[k] += phi_s;
                        dvi[k][0] += phi_vv * vs[k][0] + phi_vs * e.u[0];
                        dvi[k][1] += phi_vv * vs[k][1] + phi_vs * e.u[1];
                        dvi[k][2] += phi_vv * vs[k][2] + phi_vs * e.u[2];
                    }
                }
            }
            for i in 0..n {
                for k in 0..h_dim {
                    s[i][k] += ds[i][k];
                    v[i][k][0] += dv[i][k][0];
                    v[i][k][1] += dv[i][k][1];
                    v[i][k][2] += dv[i][k][2];
                }
                if let Some(ln) = &layer.norm {
                    ln.apply_in_place(&mut s[i]);
                }

                for axis in 0..3 {
                    let col = vector_input.col_as_slice_mut(3 * i + axis);
                    for (dst, vec) in col.iter_mut().zip(&v[i]) {
                        *dst = vec[axis];
                    }
                }
            }
            // U and W act on each Cartesian component independently. Stack
            // the two weights and project all atoms in one multiplication.
            matmul(
                &mut vector_output,
                Accum::Replace,
                &layer.vector_weight,
                &vector_input,
                1.0,
                Par::Seq,
            );
            let mut update = Mat::<f32>::zeros(2 * h_dim, n);
            let mut dot_uw = Mat::<f32>::zeros(h_dim, n);
            for i in 0..n {
                let (ux, wx) = vector_output.col_as_slice(3 * i).split_at(h_dim);
                let (uy, wy) = vector_output.col_as_slice(3 * i + 1).split_at(h_dim);
                let (uz, wz) = vector_output.col_as_slice(3 * i + 2).split_at(h_dim);
                let upd_in = update.col_as_slice_mut(i);
                let uw = dot_uw.col_as_slice_mut(i);
                upd_in[..h_dim].copy_from_slice(&s[i]);
                for k in 0..h_dim {
                    upd_in[h_dim + k] =
                        (wx[k] * wx[k] + wy[k] * wy[k] + wz[k] * wz[k] + 1e-12f32).sqrt();
                    uw[k] = ux[k] * wx[k] + uy[k] * wy[k] + uz[k] * wz[k];
                }
            }
            let gates = layer.update.forward(update.as_ref());
            for i in 0..n {
                let a = gates.col_as_slice(i);
                let uw = dot_uw.col_as_slice(i);
                let ux = vector_output.col_as_slice(3 * i);
                let uy = vector_output.col_as_slice(3 * i + 1);
                let uz = vector_output.col_as_slice(3 * i + 2);
                for k in 0..h_dim {
                    s[i][k] += a[k] + a[h_dim + k] * uw[k];
                    let avv = a[2 * h_dim + k];
                    v[i][k][0] += avv * ux[k];
                    v[i][k][1] += avv * uy[k];
                    v[i][k][2] += avv * uz[k];
                }
                if let Some(ln) = &layer.norm {
                    ln.apply_in_place(&mut s[i]);
                }
            }
        }
    }

    /// Predict the symmetric AO-basis correction $\Delta F$ (`n_ao × n_ao`).
    ///
    /// Coordinates `pos_bohr` are in atomic units (bohr). When `config.use_phys_in`
    /// is true, `f_base` and `s_mat` must both be provided.
    #[allow(clippy::needless_range_loop)]
    pub fn predict(
        &self,
        z: &[u8],
        pos_bohr: &[[f64; 3]],
        f_base: Option<&Mat<f64>>,
        s_mat: Option<&Mat<f64>>,
    ) -> Result<Mat<f64>> {
        let n = z.len();
        if pos_bohr.len() != n {
            bail!("z and pos_bohr length mismatch ({n} vs {})", pos_bohr.len());
        }
        if self.config.use_phys_in && (f_base.is_none() || s_mat.is_none()) {
            bail!("model requires f_base and s_mat (use_phys_in=true)");
        }

        let mut ao_off = Vec::with_capacity(n + 1);
        ao_off.push(0usize);
        for &zi in z {
            let shs = self
                .element_shells
                .get(&zi)
                .ok_or_else(|| Error(format!("unsupported element Z={zi}")))?;
            let sz: usize = shs.iter().map(|&l| 2 * l + 1).sum();
            ao_off.push(ao_off.last().unwrap() + sz);
        }
        let n_ao = *ao_off.last().unwrap();
        let h_dim = self.config.hidden;
        let cutoff = self.config.cutoff;

        // Directed neighbor graph within cutoff
        let mut radial_features = Vec::new();
        let mut edges: Vec<Edge> = Vec::new();
        let mut phys_projection = vec![0.0; self.config.n_rbf];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = (pos_bohr[j][0] - pos_bohr[i][0]) as f32;
                let dy = (pos_bohr[j][1] - pos_bohr[i][1]) as f32;
                let dz = (pos_bohr[j][2] - pos_bohr[i][2]) as f32;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d < cutoff {
                    let offset = radial_features.len();
                    self.append_rbf(d, &mut radial_features);
                    if let (Some(e_rbf), Some(fb), Some(sm)) = (&self.edge_phys_rbf, f_base, s_mat)
                    {
                        let ep = self.extract_pair_phys(z, &ao_off, i, j, fb, sm);
                        e_rbf.forward(&ep, &mut phys_projection);
                        for (r, a) in radial_features[offset..].iter_mut().zip(&phys_projection) {
                            *r += *a;
                        }
                    }
                    edges.push(Edge {
                        src: i,
                        dst: j,
                        u: [dx / d, dy / d, dz / d],
                    });
                }
            }
        }

        // Initial scalar and vector states
        let mut s = vec![vec![0.0f32; h_dim]; n];
        let mut v = vec![vec![[0.0f32; 3]; h_dim]; n];
        for i in 0..n {
            let idx = self.z_to_idx[&z[i]];
            s[i].copy_from_slice(&self.embed[idx * h_dim..(idx + 1) * h_dim]);
        }

        let mut node_v_phys: Option<Vec<[[f32; 3]; 2]>> = None;
        let mut node_q_phys: Option<Vec<[[[f32; 3]; 3]; 2]>> = None;
        if self.config.use_phys_in {
            let (ns, nv, nq) = self.extract_node_phys(z, &ao_off, f_base.unwrap(), s_mat.unwrap());
            let enc0 = self.node_phys_enc_0.as_ref().unwrap();
            let enc2 = self.node_phys_enc_2.as_ref().unwrap();
            let vw = self.node_phys_vec_w.as_ref().unwrap();
            let mut tmp_v = vec![[0.0f32; 3]; h_dim];
            for i in 0..n {
                let mut h0 = enc0.forward_vec(&ns[i]);
                for x in &mut h0 {
                    *x = silu(*x);
                }
                let h1 = enc2.forward_vec(&h0);
                for (si, &hi) in s[i].iter_mut().zip(&h1) {
                    *si += hi;
                }
                vw.mix_vecs(&nv[i], &mut tmp_v);
                for k in 0..h_dim {
                    v[i][k][0] += tmp_v[k][0];
                    v[i][k][1] += tmp_v[k][1];
                    v[i][k][2] += tmp_v[k][2];
                }
            }
            node_v_phys = Some(nv);
            node_q_phys = Some(nq);
        }

        self.pass_messages(&edges, &radial_features, &mut s, &mut v);

        // Learned quadrupole tensors per atom
        let q_node_s: Vec<[f32; 4]> = s
            .iter()
            .map(|si| {
                let mut h0 = self.quad_node_0.forward_vec(si);
                for x in &mut h0 {
                    *x = silu(*x);
                }
                let out = self.quad_node_2.forward_vec(&h0);
                [out[0], out[1], out[2], out[3]]
            })
            .collect();
        let mut q_node = vec![[[[0.0f32; 3]; 3]; 4]; n];
        let mut qr = [0.0f32; 4];
        for (e, rbf) in edges
            .iter()
            .zip(radial_features.chunks_exact(self.config.n_rbf))
        {
            self.quad_rbf.forward(rbf, &mut qr);
            let qn = &q_node_s[e.src];
            for k in 0..4 {
                let w = qn[k] * qr[k];
                for a in 0..3 {
                    for b in 0..3 {
                        q_node[e.dst][k][a][b] += w * e.u[a] * e.u[b];
                    }
                }
            }
        }
        for i in 0..n {
            for k in 0..4 {
                let mut sq = 0.0f32;
                for a in 0..3 {
                    for b in 0..3 {
                        sq += q_node[i][k][a][b] * q_node[i][k][a][b];
                    }
                }
                let inv = 1.0f32 / (sq + 1.0).sqrt();
                for a in 0..3 {
                    for b in 0..3 {
                        q_node[i][k][a][b] *= inv;
                    }
                }
            }
            if let Some(nqp) = &node_q_phys {
                q_node[i][2] = nqp[i][0];
                q_node[i][3] = nqp[i][1];
            }
        }

        // Vector projections for heads
        let vh = self.config.v_head;
        let mut v_node_in: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
        let mut va_all: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
        let mut vb_all: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut vn = vec![[0.0f32; 3]; vh];
            let mut va = vec![[0.0f32; 3]; vh];
            let mut vb = vec![[0.0f32; 3]; vh];
            self.node_v_proj.mix_vecs(&v[i], &mut vn);
            self.edge_v_proj_a.mix_vecs(&v[i], &mut va);
            self.edge_v_proj_b.mix_vecs(&v[i], &mut vb);
            if let Some(nvp) = &node_v_phys {
                vn.push(nvp[i][0]);
                vn.push(nvp[i][1]);
            }
            v_node_in.push(vn);
            va_all.push(va);
            vb_all.push(vb);
        }

        // 1. On-site blocks (parallel across atoms)
        let onsite_blks: Vec<(usize, usize, Vec<f32>)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let head = &self.onsite_heads[&z[i]];
                let blk = head.forward_one(&s[i], &v_node_in[i], &q_node[i], &self.d_tensors);
                (ao_off[i], head.n_ao_a, blk)
            })
            .collect();

        // 2. Off-site blocks within cutoff (parallel across unordered pairs i < j)
        let pair_jobs: Vec<_> = edges
            .iter()
            .filter(|e| (z[e.src], e.src) < (z[e.dst], e.dst))
            .map(|e| (e.src, e.dst, z[e.src], z[e.dst]))
            .collect();

        let eval_dir =
            |i1: usize, i2: usize, u_dir: [f32; 3], rbf_ab: &[f32], head: &BlockHead| -> Vec<f32> {
                let v1 = &va_all[i1];
                let v2 = &vb_all[i2];
                let q_pair = [q_node[i1][0], q_node[i1][1], q_node[i2][0], q_node[i2][1]];
                let mut feats =
                    Vec::with_capacity(2 * h_dim + self.config.n_rbf + 3 * vh + N_EDGE_PHYS);
                feats.extend_from_slice(&s[i1]);
                feats.extend_from_slice(&s[i2]);
                feats.extend_from_slice(rbf_ab);
                for k in 0..vh {
                    feats.push(v1[k][0] * u_dir[0] + v1[k][1] * u_dir[1] + v1[k][2] * u_dir[2]);
                }
                for k in 0..vh {
                    feats.push(v2[k][0] * u_dir[0] + v2[k][1] * u_dir[1] + v2[k][2] * u_dir[2]);
                }
                for k in 0..vh {
                    feats.push(v1[k][0] * v2[k][0] + v1[k][1] * v2[k][1] + v1[k][2] * v2[k][2]);
                }
                if self.config.use_phys_in {
                    let ep =
                        self.extract_pair_phys(z, &ao_off, i1, i2, f_base.unwrap(), s_mat.unwrap());
                    feats.extend_from_slice(&ep);
                }
                let mut e0 = self.edge_mlp_0.forward_vec(&feats);
                for x in &mut e0 {
                    *x = silu(*x);
                }
                let mut es = self.edge_mlp_2.forward_vec(&e0);
                for x in &mut es {
                    *x = silu(*x);
                }
                let mut ev = Vec::with_capacity(1 + 2 * vh);
                ev.push(u_dir);
                ev.extend_from_slice(v1);
                ev.extend_from_slice(v2);
                head.forward_one(&es, &ev, &q_pair, &self.d_tensors)
            };

        let offsite_blks: Vec<(usize, usize, usize, usize, Vec<f32>)> = pair_jobs
            .par_iter()
            .map(|&(a, b, za, zb)| {
                let dx = (pos_bohr[b][0] - pos_bohr[a][0]) as f32;
                let dy = (pos_bohr[b][1] - pos_bohr[a][1]) as f32;
                let dz = (pos_bohr[b][2] - pos_bohr[a][2]) as f32;
                let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12f32);
                let u_ab = [dx / d, dy / d, dz / d];
                let mut rbf_ab = Vec::with_capacity(self.config.n_rbf);
                let env_ab = self.append_rbf(d, &mut rbf_ab);
                let head = &self.offsite_heads[&(za, zb)];
                let mut blk = eval_dir(a, b, u_ab, &rbf_ab, head);
                if za == zb {
                    let blk_rev = eval_dir(b, a, [-u_ab[0], -u_ab[1], -u_ab[2]], &rbf_ab, head);
                    let na = head.n_ao_a;
                    let nb = head.n_ao_b;
                    for r in 0..na {
                        for c in 0..nb {
                            blk[r * nb + c] =
                                0.5 * (blk[r * nb + c] + blk_rev[c * na + r]) * env_ab;
                        }
                    }
                } else {
                    for x in &mut blk {
                        *x *= env_ab;
                    }
                }
                (ao_off[a], head.n_ao_a, ao_off[b], head.n_ao_b, blk)
            })
            .collect();

        // Assemble full symmetric AO matrix
        let mut out = Mat::<f64>::zeros(n_ao, n_ao);
        for (o0, sz, blk) in onsite_blks {
            for r in 0..sz {
                for c in 0..sz {
                    out[(o0 + r, o0 + c)] = blk[r * sz + c] as f64;
                }
            }
        }
        for (oa, da, ob, db, blk) in offsite_blks {
            for r in 0..da {
                for c in 0..db {
                    let v = blk[r * db + c] as f64;
                    out[(oa + r, ob + c)] = v;
                    out[(ob + c, oa + r)] = v;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_projections_match_row_major_dot_products() {
        let in_dim = 7;
        for out_dim in [1, OUTPUT_TILE - 1, OUTPUT_TILE, OUTPUT_TILE + 3] {
            let rows: Vec<_> = (0..out_dim * in_dim)
                .map(|i| ((i * 19 % 31) as f32 - 15.0) / 7.0)
                .collect();
            let bias: Vec<_> = (0..out_dim).map(|i| i as f32 / 9.0).collect();
            let x: Vec<_> = (0..in_dim).map(|i| i as f32 / 3.0 - 1.0).collect();
            let vecs: Vec<_> = x.iter().map(|&v| [v, 3.0 - v, v * v]).collect();
            let layer = Linear::from_rows(in_dim, out_dim, &rows, Some(&bias));
            let scalar = layer.forward_vec(&x);
            let mut vectors = vec![[0.0; 3]; out_dim];
            layer.mix_vecs(&vecs, &mut vectors);
            for (o, row) in rows.chunks_exact(in_dim).enumerate() {
                let mut expected_scalar = bias[o];
                let mut expected_vec = [0.0; 3];
                for i in 0..in_dim {
                    expected_scalar += row[i] * x[i];
                    for (axis, val) in expected_vec.iter_mut().enumerate() {
                        *val += row[i] * vecs[i][axis];
                    }
                }
                assert_eq!(scalar[o], expected_scalar);
                assert_eq!(vectors[o], expected_vec);
            }
        }
    }
}
