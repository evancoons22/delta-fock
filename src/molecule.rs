//! Molecular geometry: atoms, charge, and the nuclear repulsion energy.

use crate::units::ANGSTROM_TO_BOHR;
use crate::{Error, Result, bail};

const SYMBOLS: [&str; 19] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar",
];

/// Atomic number for an element symbol (case-insensitive), e.g. `"o"` → 8.
pub fn atomic_number(symbol: &str) -> Option<u32> {
    SYMBOLS
        .iter()
        .skip(1)
        .position(|s| s.eq_ignore_ascii_case(symbol))
        .map(|i| i as u32 + 1)
}

/// Element symbol for an atomic number, e.g. 8 → `"O"`.
pub fn element_symbol(z: u32) -> &'static str {
    SYMBOLS.get(z as usize).copied().unwrap_or("?")
}

/// A nucleus: atomic number and position in **bohr**.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub z: u32,
    pub position: [f64; 3],
}

/// A molecule: a list of nuclei plus the total charge.
#[derive(Debug, Clone, PartialEq)]
pub struct Molecule {
    pub atoms: Vec<Atom>,
    pub charge: i32,
}

impl Molecule {
    /// Build from `(symbol, [x, y, z])` tuples given in **ångström**.
    pub fn from_angstrom(atoms: &[(&str, [f64; 3])], charge: i32) -> Result<Self> {
        let atoms = atoms
            .iter()
            .map(|(sym, r)| {
                let z =
                    atomic_number(sym).ok_or_else(|| Error(format!("unknown element '{sym}'")))?;
                Ok(Atom {
                    z,
                    position: r.map(|x| x * ANGSTROM_TO_BOHR),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { atoms, charge })
    }

    /// Parse an XYZ file body (coordinates in ångström).
    ///
    /// ```text
    /// 3
    /// charge=0            <- optional; anything else on this line is ignored
    /// O 0.0 0.0  0.1173
    /// H 0.0 0.7572 -0.4692
    /// H 0.0 -0.7572 -0.4692
    /// ```
    pub fn from_xyz(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let n: usize = match lines.next().map(|l| l.trim().parse()) {
            Some(Ok(n)) => n,
            _ => bail!("XYZ: first line must be the number of atoms"),
        };
        let comment = lines.next().unwrap_or("");
        let charge = comment
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("charge="))
            .map(|c| {
                c.parse::<i32>()
                    .map_err(|_| Error(format!("XYZ: bad charge '{c}'")))
            })
            .transpose()?
            .unwrap_or(0);

        let mut atoms = Vec::with_capacity(n);
        for (i, line) in lines.filter(|l| !l.trim().is_empty()).take(n).enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 4 {
                bail!("XYZ: atom line {} needs 'symbol x y z': '{line}'", i + 1);
            }
            let mut r = [0.0; 3];
            for (k, f) in fields[1..4].iter().enumerate() {
                r[k] = f
                    .parse()
                    .map_err(|_| Error(format!("XYZ: bad coordinate '{f}'")))?;
            }
            atoms.push((fields[0], r));
        }
        if atoms.len() != n {
            bail!("XYZ: expected {n} atoms, found {}", atoms.len());
        }
        Self::from_angstrom(&atoms, charge)
    }

    pub fn from_xyz_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::from_xyz(&text)
    }

    /// Number of electrons: Σ Z − charge.
    pub fn n_electrons(&self) -> usize {
        let total: i64 = self.atoms.iter().map(|a| a.z as i64).sum::<i64>() - self.charge as i64;
        total.max(0) as usize
    }

    /// Classical repulsion between nuclei, E_nn = Σ_{A<B} Z_A Z_B / R_AB (hartree).
    pub fn nuclear_repulsion(&self) -> f64 {
        let mut e = 0.0;
        for (i, a) in self.atoms.iter().enumerate() {
            for b in &self.atoms[..i] {
                e += (a.z * b.z) as f64 / distance(a.position, b.position);
            }
        }
        e
    }

    /// Point charges (Z_A, R_A) used by the nuclear-attraction integrals.
    pub fn point_charges(&self) -> Vec<(f64, [f64; 3])> {
        self.atoms
            .iter()
            .map(|a| (a.z as f64, a.position))
            .collect()
    }
}

pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xyz_and_counts_electrons() {
        let m = Molecule::from_xyz("2\ncharge=1\nHe 0 0 0\nH 0 0 0.7743\n").unwrap();
        assert_eq!(m.atoms.len(), 2);
        assert_eq!(m.charge, 1);
        assert_eq!(m.n_electrons(), 2);
    }

    #[test]
    fn h2_nuclear_repulsion_is_one_over_r() {
        let m = Molecule::from_angstrom(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 0.74])], 0).unwrap();
        let r = 0.74 * ANGSTROM_TO_BOHR;
        assert!((m.nuclear_repulsion() - 1.0 / r).abs() < 1e-15);
    }
}
