//! One-shot Rust prediction for the PySCF wall-clock experiment.
use delta_fock::DeltaFockModel;
use faer::Mat;
use serde::Deserialize;
use std::io::{self, Write};

#[derive(Deserialize)]
struct Input {
    z: Vec<u8>,
    pos: Vec<[f64; 3]>,
    f: Vec<Vec<f64>>,
    s: Vec<Vec<f64>>,
}

fn main() {
    let input: Input = serde_json::from_reader(io::stdin().lock()).unwrap();
    let matrix = |rows: &[Vec<f64>]| Mat::from_fn(rows.len(), rows.len(), |i, j| rows[i][j]);
    let model = DeltaFockModel::load(std::env::args().nth(1).unwrap()).unwrap();
    let df = model
        .predict(
            &input.z,
            &input.pos,
            Some(&matrix(&input.f)),
            Some(&matrix(&input.s)),
        )
        .unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for i in 0..df.nrows() {
        for j in 0..df.ncols() {
            output.write_all(&df[(i, j)].to_le_bytes()).unwrap();
        }
    }
}
