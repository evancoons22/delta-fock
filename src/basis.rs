//! Contracted Gaussian basis sets.
//!
//! A **shell** is a set of basis functions that share a centre, angular
//! momentum `l`, exponents and contraction coefficients:
//!
//! ```text
//! χ(r) = Σ_k c_k · x_A^{lx} y_A^{ly} z_A^{lz} · exp(−α_k |r − A|²),   lx + ly + lz = l
//! ```
//!
//! There are (l+1)(l+2)/2 Cartesian components per shell (1 s, 3 p, 6 d). In
//! *spherical* (a.k.a. "pure") mode, the 6 Cartesian d functions are
//! recombined into 5 real solid harmonics, removing the contaminant
//! `x² + y² + z²` (an s-like function). Integrals are always computed in the
//! Cartesian basis first and transformed afterwards, using `cart_to_func`.
//!
//! Basis data is in the Basis Set Exchange (BSE) JSON format. A few common
//! basis sets are embedded in the binary; others can be loaded with
//! [`BasisSet::from_bse_json`].

use serde_json::Value;

use crate::integrals::one_electron::overlap_cartesian;
use crate::molecule::{Molecule, element_symbol};
use crate::{Error, Result, bail};

/// Whether d (and higher) shells use Cartesian or spherical-harmonic functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngularForm {
    /// (l+1)(l+2)/2 functions per shell. Conventional for Pople basis sets such as 6-31G*.
    Cartesian,
    /// 2l+1 functions per shell. Conventional for Dunning (cc-pVXZ) and def2 basis sets, and PySCF's default.
    Spherical,
}

/// One contracted shell on one atom.
#[derive(Debug, Clone)]
pub struct Shell {
    pub l: usize,
    /// Index of the atom this shell sits on.
    pub atom: usize,
    /// Centre in bohr.
    pub center: [f64; 3],
    pub exponents: Vec<f64>,
    /// Contraction coefficients with the primitive normalisation already
    /// multiplied in, scaled so that the x^l component has unit norm.
    pub coefficients: Vec<f64>,
    /// Number of basis functions this shell contributes (after any Cartesian → spherical transform).
    pub n_functions: usize,
    /// Row-major `n_cartesian × n_functions` matrix that maps Cartesian
    /// components to final basis functions. `None` means identity (Cartesian mode, or l ≤ 1).
    pub cart_to_func: Option<Vec<f64>>,
}

impl Shell {
    pub fn n_cartesian(&self) -> usize {
        n_cartesian(self.l)
    }
}

/// Number of Cartesian components of angular momentum `l`.
pub const fn n_cartesian(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// The Cartesian exponent triples (lx, ly, lz) of a shell, in the standard
/// order used by PySCF/libcint: xx, xy, xz, yy, yz, zz for l = 2.
pub fn cartesian_components(l: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(n_cartesian(l));
    for lx in (0..=l).rev() {
        for ly in (0..=l - lx).rev() {
            out.push([lx, ly, l - lx - ly]);
        }
    }
    out
}

/// A complete basis for one molecule.
#[derive(Debug, Clone)]
pub struct BasisSet {
    pub name: String,
    pub form: AngularForm,
    pub shells: Vec<Shell>,
    /// `offsets[s]` = index of the first basis function of shell `s`.
    pub offsets: Vec<usize>,
    pub n_basis: usize,
}

/// Basis sets shipped with delta-fock (downloaded from basissetexchange.org, elements H–Ne).
const BUILTIN: &[(&str, &str)] = &[
    ("sto-3g", include_str!("../data/basis/sto-3g.json")),
    ("6-31g", include_str!("../data/basis/6-31g.json")),
    ("6-31g*", include_str!("../data/basis/6-31g_st.json")),
    ("cc-pvdz", include_str!("../data/basis/cc-pvdz.json")),
];

/// Names accepted by [`BasisSet::new`].
pub fn builtin_basis_names() -> Vec<&'static str> {
    BUILTIN.iter().map(|(n, _)| *n).collect()
}

impl BasisSet {
    /// Build a built-in basis (`"sto-3g"`, `"6-31g"`, `"6-31g*"`, `"cc-pvdz"`; case-insensitive) for `mol`.
    pub fn new(mol: &Molecule, name: &str, form: AngularForm) -> Result<Self> {
        let key = name.to_ascii_lowercase().replace("6-31g_st", "6-31g*");
        let Some((canonical, json)) = BUILTIN.iter().find(|(n, _)| *n == key) else {
            bail!(
                "unknown basis '{name}' (built-in: {})",
                builtin_basis_names().join(", ")
            );
        };
        let mut basis = Self::from_bse_json(mol, json, form)?;
        basis.name = canonical.to_string();
        Ok(basis)
    }

    /// Build a basis from a Basis Set Exchange JSON document.
    pub fn from_bse_json(mol: &Molecule, json: &str, form: AngularForm) -> Result<Self> {
        let doc: Value =
            serde_json::from_str(json).map_err(|e| Error(format!("basis JSON: {e}")))?;
        let name = doc["name"].as_str().unwrap_or("custom").to_string();
        let elements = &doc["elements"];

        let mut shells = Vec::new();
        for (iatom, atom) in mol.atoms.iter().enumerate() {
            let Some(el) = elements.get(atom.z.to_string()) else {
                bail!(
                    "basis '{name}' has no data for element {}",
                    element_symbol(atom.z)
                );
            };
            let mut atom_shells = Vec::new();
            for sh in el["electron_shells"].as_array().into_iter().flatten() {
                let exps = parse_f64_list(&sh["exponents"])?;
                let ams: Vec<usize> = sh["angular_momentum"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_u64().map(|l| l as usize))
                    .collect();
                let coef_rows: Vec<Vec<f64>> = sh["coefficients"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(parse_f64_list)
                    .collect::<Result<_>>()?;

                // Two layouts appear in BSE files:
                //  * one angular momentum + several coefficient rows  -> a *general contraction*:
                //    several shells sharing the same exponents (cc-pVDZ's s shells).
                //  * several angular momenta ("SP" shells in Pople bases) -> row k belongs to ams[k].
                for (k, row) in coef_rows.iter().enumerate() {
                    let l = if ams.len() == 1 { ams[0] } else { ams[k] };
                    atom_shells.push(make_shell(l, iatom, atom.position, &exps, row, form)?);
                }
            }
            // Order shells by angular momentum within each atom (s, s, ..., p, p, ..., d),
            // matching PySCF so that matrices can be compared element by element.
            atom_shells.sort_by_key(|s: &Shell| s.l);
            shells.extend(atom_shells);
        }

        let mut offsets = Vec::with_capacity(shells.len());
        let mut n_basis = 0;
        for s in &shells {
            offsets.push(n_basis);
            n_basis += s.n_functions;
        }
        Ok(Self {
            name,
            form,
            shells,
            offsets,
            n_basis,
        })
    }

    /// The same basis placed on a displaced copy of the molecule (same atoms, same
    /// order, new positions). Used by geometry optimisation and finite differences.
    pub fn with_geometry(&self, mol: &Molecule) -> Self {
        let mut moved = self.clone();
        for shell in &mut moved.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        moved
    }

    /// Atom index of every basis function (used for population analysis).
    pub fn function_atoms(&self) -> Vec<usize> {
        self.shells
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.atom, s.n_functions))
            .collect()
    }

    /// Human-readable label of every basis function, e.g. `"0 O 2p_x"`.
    pub fn function_labels(&self, mol: &Molecule) -> Vec<String> {
        let mut labels = Vec::with_capacity(self.n_basis);
        for s in &self.shells {
            let sym = element_symbol(mol.atoms[s.atom].z);
            let names: Vec<String> = if s.cart_to_func.is_some() && s.l == 2 {
                ["d_xy", "d_yz", "d_z2", "d_xz", "d_x2-y2"]
                    .iter()
                    .map(|x| x.to_string())
                    .collect()
            } else {
                cartesian_components(s.l)
                    .iter()
                    .map(|c| {
                        let mut name = String::from(['s', 'p', 'd', 'f', 'g'][s.l.min(4)]);
                        if s.l > 0 {
                            name.push('_');
                            for (axis, &n) in ['x', 'y', 'z'].iter().zip(c) {
                                (0..n).for_each(|_| name.push(*axis));
                            }
                        }
                        name
                    })
                    .collect()
            };
            labels.extend(names.into_iter().map(|n| format!("{} {sym} {n}", s.atom)));
        }
        labels
    }
}

fn parse_f64_list(v: &Value) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or_else(|| Error("basis JSON: expected a list of numbers".into()))?
        .iter()
        .map(|x| {
            x.as_str()
                .and_then(|s| s.trim().replace(['D', 'd'], "E").parse::<f64>().ok())
                .or_else(|| x.as_f64())
                .ok_or_else(|| Error(format!("basis JSON: bad number {x}")))
        })
        .collect()
}

/// Double factorial n!! with (-1)!! = 1.
pub(crate) fn double_factorial(n: i64) -> f64 {
    let mut r = 1.0;
    let mut k = n;
    while k > 1 {
        r *= k as f64;
        k -= 2;
    }
    r
}

fn make_shell(
    l: usize,
    atom: usize,
    center: [f64; 3],
    exps: &[f64],
    coefs: &[f64],
    form: AngularForm,
) -> Result<Shell> {
    // Drop primitives with zero weight (common in general contractions).
    let (exponents, raw): (Vec<f64>, Vec<f64>) = exps
        .iter()
        .zip(coefs)
        .filter(|&(_, &c)| c != 0.0)
        .map(|(&a, &c)| (a, c))
        .unzip();

    // Normalise each primitive x^l exp(-α r²):
    //   N(α, l) = (2α/π)^{3/4} (4α)^{l/2} / sqrt((2l-1)!!)
    let dfact = double_factorial(2 * l as i64 - 1);
    let mut coefficients: Vec<f64> = exponents
        .iter()
        .zip(&raw)
        .map(|(&a, &c)| {
            c * (2.0 * a / std::f64::consts::PI).powf(0.75) * (4.0 * a).powf(l as f64 / 2.0)
                / dfact.sqrt()
        })
        .collect();

    // Then normalise the contraction: <χ|χ> = Σ_ij c_i c_j (π/p)^{3/2} (2l-1)!! / (2p)^l, p = α_i + α_j.
    let mut norm2 = 0.0;
    for (&ai, &ci) in exponents.iter().zip(&coefficients) {
        for (&aj, &cj) in exponents.iter().zip(&coefficients) {
            let p = ai + aj;
            norm2 +=
                ci * cj * (std::f64::consts::PI / p).powf(1.5) * dfact / (2.0 * p).powi(l as i32);
        }
    }
    coefficients.iter_mut().for_each(|c| *c /= norm2.sqrt());

    let mut shell = Shell {
        l,
        atom,
        center,
        exponents,
        coefficients,
        n_functions: n_cartesian(l),
        cart_to_func: None,
    };
    if form == AngularForm::Spherical && l >= 2 {
        let t = spherical_transform(&shell)?;
        shell.n_functions = 2 * l + 1;
        shell.cart_to_func = Some(t);
    }
    Ok(shell)
}

/// Cartesian → real-solid-harmonic transformation for one shell (row-major, n_cart × (2l+1)).
///
/// Functions are in PySCF order m = −l..l. For d:
/// `d_xy, d_yz, d_z² (∝ 2z² − x² − y²), d_xz, d_x²−y²`.
/// Each column is then normalised numerically with the shell's own Cartesian overlap,
/// so only the *shape* of each harmonic has to be written down here.
fn spherical_transform(shell: &Shell) -> Result<Vec<f64>> {
    // rows: xx xy xz yy yz zz
    let cols: Vec<[f64; 6]> = match shell.l {
        2 => vec![
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],   // xy
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],   // yz
            [-1.0, 0.0, 0.0, -1.0, 0.0, 2.0], // 2zz - xx - yy
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],   // xz
            [1.0, 0.0, 0.0, -1.0, 0.0, 0.0],  // xx - yy
        ],
        l => bail!(
            "spherical functions are only implemented up to l = 2 (got l = {l}); use AngularForm::Cartesian"
        ),
    };
    let nc = shell.n_cartesian();
    let nf = cols.len();
    let s = overlap_cartesian(shell, shell);
    let mut t = vec![0.0; nc * nf];
    for (m, col) in cols.iter().enumerate() {
        // <Y_m|Y_m> = colᵀ S col
        let mut norm2 = 0.0;
        for i in 0..nc {
            for j in 0..nc {
                norm2 += col[i] * s[i * nc + j] * col[j];
            }
        }
        for i in 0..nc {
            t[i * nf + m] = col[i] / norm2.sqrt();
        }
    }
    Ok(t)
}
