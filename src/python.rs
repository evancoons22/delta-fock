//! PyO3 Python bindings exposing the pure-Rust `DeltaFockModel` as `delta_fock._native`.

use std::collections::HashMap;

use faer::Mat;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2, ndarray::Array2};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use crate::DeltaFockModel as RustDeltaFockModel;

fn to_py_err(err: crate::Error) -> PyErr {
    PyValueError::new_err(err.0)
}

fn mat_from_array2(arr: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Mat<f64>> {
    let view = arr.as_array();
    let (nrows, ncols) = view.dim();
    if nrows != ncols {
        return Err(PyValueError::new_err(format!(
            "{name} must be square, got shape ({nrows}, {ncols})"
        )));
    }
    Ok(Mat::from_fn(nrows, ncols, |r, c| view[[r, c]]))
}

/// Pure-Rust O(3)-equivariant DeltaFockNet inference engine.
#[pyclass(name = "DeltaFockModel")]
struct PyDeltaFockModel {
    inner: RustDeltaFockModel,
}

#[pymethods]
impl PyDeltaFockModel {
    /// Load a `.dfnet` binary checkpoint from disk.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let inner = RustDeltaFockModel::load(path).map_err(|e| PyIOError::new_err(e.0))?;
        Ok(Self { inner })
    }

    /// Load a `.dfnet` binary checkpoint from an in-memory bytes object.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = RustDeltaFockModel::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn method(&self) -> &str {
        &self.inner.config.method
    }

    #[getter]
    fn basis(&self) -> &str {
        &self.inner.config.basis
    }

    #[getter]
    fn base(&self) -> &str {
        &self.inner.config.base
    }

    #[getter]
    fn use_phys_in(&self) -> bool {
        self.inner.config.use_phys_in
    }

    #[getter]
    fn cutoff(&self) -> f32 {
        self.inner.config.cutoff
    }

    #[getter]
    fn element_shells(&self) -> PyResult<HashMap<u8, Vec<usize>>> {
        let mut out = HashMap::new();
        for (k, v) in &self.inner.config.element_shells {
            let z: u8 = k
                .parse()
                .map_err(|e| PyValueError::new_err(format!("invalid Z '{k}': {e}")))?;
            out.insert(z, v.clone());
        }
        Ok(out)
    }

    /// Predict the symmetric AO-basis Delta-Fock correction matrix `dF` (in Hartree).
    ///
    /// Parameters
    /// ----------
    /// z : ndarray[uint8], shape (N,)
    ///     Atomic numbers.
    /// pos_bohr : ndarray[float64], shape (N, 3)
    ///     Nuclear coordinates in bohr.
    /// f_base : ndarray[float64], shape (N_ao, N_ao), optional
    ///     Screened anchor Fock/KS matrix (required when `use_phys_in` is True).
    /// s : ndarray[float64], shape (N_ao, N_ao), optional
    ///     AO overlap matrix (required when `use_phys_in` is True).
    #[pyo3(signature = (z, pos_bohr, f_base=None, s=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        z: PyReadonlyArray1<'py, u8>,
        pos_bohr: PyReadonlyArray2<'py, f64>,
        f_base: Option<PyReadonlyArray2<'py, f64>>,
        s: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z_vec: Vec<u8> = z.as_array().iter().copied().collect();
        let pos_view = pos_bohr.as_array();
        let (n_atoms, n_dims) = pos_view.dim();
        if n_dims != 3 {
            return Err(PyValueError::new_err(format!(
                "pos_bohr must have shape (N, 3), got ({n_atoms}, {n_dims})"
            )));
        }
        if z_vec.len() != n_atoms {
            return Err(PyValueError::new_err(format!(
                "z length ({}) does not match pos_bohr rows ({n_atoms})",
                z_vec.len()
            )));
        }
        let coords: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| [pos_view[[i, 0]], pos_view[[i, 1]], pos_view[[i, 2]]])
            .collect();

        let f_mat = match f_base.as_ref() {
            Some(arr) => Some(mat_from_array2(arr, "f_base")?),
            None => None,
        };
        let s_mat = match s.as_ref() {
            Some(arr) => Some(mat_from_array2(arr, "s")?),
            None => None,
        };

        let df = py
            .allow_threads(|| {
                self.inner
                    .predict(&z_vec, &coords, f_mat.as_ref(), s_mat.as_ref())
            })
            .map_err(to_py_err)?;

        let n_ao = df.nrows();
        let mut out = Vec::with_capacity(n_ao * n_ao);
        for r in 0..n_ao {
            for c in 0..n_ao {
                out.push(df[(r, c)]);
            }
        }
        let arr = Array2::from_shape_vec((n_ao, n_ao), out)
            .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;
        Ok(PyArray2::from_owned_array(py, arr))
    }

    fn __repr__(&self) -> String {
        let cfg = &self.inner.config;
        format!(
            "DeltaFockModel(method={:?}, basis={:?}, base={:?}, cutoff={})",
            cfg.method, cfg.basis, cfg.base, cfg.cutoff
        )
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyDeltaFockModel>()?;
    Ok(())
}
