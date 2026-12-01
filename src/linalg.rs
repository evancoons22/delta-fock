//! Thin helpers over `faer` for the handful of dense operations SCF needs.

use faer::{Mat, Side};

/// Eigen-decomposition of a symmetric matrix: eigenvalues in ascending order
/// and eigenvectors as columns.
pub fn sym_eigen(m: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let evd = m
        .self_adjoint_eigen(Side::Lower)
        .expect("symmetric eigendecomposition failed");
    let values = evd.S().column_vector().iter().copied().collect();
    (values, evd.U().to_owned())
}

/// Eigenvalues of a symmetric matrix in ascending order, without computing eigenvectors.
pub fn sym_eigenvalues(m: &Mat<f64>) -> Vec<f64> {
    m.self_adjoint_eigenvalues(Side::Lower)
        .expect("symmetric eigenvalue computation failed")
}

/// Orthogonalising transformation X with Xᵀ S X = 1.
///
/// Diagonalise S = U s Uᵀ. If no eigenvalue is below `threshold`, use
/// **symmetric (Löwdin)** orthogonalisation X = U s^{-1/2} Uᵀ, which keeps the
/// new functions as close as possible to the original ones. Otherwise the basis
/// is nearly linearly dependent, so use **canonical** orthogonalisation
/// X = U s^{-1/2} with the small-eigenvalue columns dropped (X is then N × M, M < N).
pub fn orthogonalizer(s: &Mat<f64>, threshold: f64) -> Mat<f64> {
    let (vals, u) = sym_eigen(s);
    let n = s.nrows();
    let keep: Vec<usize> = (0..n).filter(|&k| vals[k] > threshold).collect();
    let canonical = Mat::from_fn(n, keep.len(), |i, c| u[(i, keep[c])] / vals[keep[c]].sqrt());
    if keep.len() == n {
        &canonical * u.transpose()
    } else {
        canonical
    }
}

/// Σ_ij A_ij B_ij (the Frobenius inner product, = Tr(Aᵀ B)).
pub fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut s = 0.0;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            s += a[(i, j)] * b[(i, j)];
        }
    }
    s
}

/// Largest absolute element.
pub fn max_abs(a: &Mat<f64>) -> f64 {
    let mut m = 0.0f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            m = m.max(a[(i, j)].abs());
        }
    }
    m
}

/// Solve the small dense system A x = b by Gaussian elimination with partial
/// pivoting. Returns `None` if A is (numerically) singular. Used for DIIS,
/// where A is at most ~10 × 10.
#[allow(clippy::needless_range_loop)]
pub fn solve_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    let scale = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() <= 1e-14 * scale {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonalizer_makes_s_identity() {
        let s = Mat::from_fn(3, 3, |i, j| {
            if i == j {
                1.0
            } else {
                0.3 / (1 + i + j) as f64
            }
        });
        let x = orthogonalizer(&s, 1e-10);
        let id = x.transpose() * &s * &x;
        for i in 0..3 {
            for j in 0..3 {
                assert!((id[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn solve_small_works() {
        let x = solve_small(vec![vec![2.0, 1.0], vec![1.0, 3.0]], vec![3.0, 5.0]).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-14 && (x[1] - 1.4).abs() < 1e-14);
    }
}
