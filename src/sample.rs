//! Random distorted geometries, for machine-learning datasets and RL start states.
//!
//! A distortion adds independent Gaussian noise of width σ (bohr) to every Cartesian
//! coordinate. Small σ samples the harmonic well around the reference geometry; large
//! σ reaches stretched and bent structures. Samples whose interatomic distances leave
//! a window around the reference distances are rejected: atoms on top of each other
//! make the SCF blow up, and widely separated fragments are badly described by RHF.

use crate::molecule::{Molecule, distance};

/// Small deterministic PRNG (SplitMix64), so datasets are reproducible from a seed
/// without an external dependency.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal, by the Box–Muller transform.
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// Log-uniform in [lo, hi]: equal weight to every order of magnitude.
    pub fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        (lo.ln() + self.uniform() * (hi.ln() - lo.ln())).exp()
    }
}

/// Accept a geometry only if every interatomic distance is within
/// `[min_ratio, max_ratio]` × the corresponding distance in `reference`.
pub fn within_distance_window(
    mol: &Molecule,
    reference: &Molecule,
    min_ratio: f64,
    max_ratio: f64,
) -> bool {
    for i in 0..mol.atoms.len() {
        for j in 0..i {
            let d = distance(mol.atoms[i].position, mol.atoms[j].position);
            let d0 = distance(reference.atoms[i].position, reference.atoms[j].position);
            if d < min_ratio * d0 || d > max_ratio * d0 {
                return false;
            }
        }
    }
    true
}

/// `reference` with N(0, σ²) noise (bohr) on every coordinate, resampled until it
/// passes [`within_distance_window`].
pub fn distort(
    reference: &Molecule,
    sigma: f64,
    min_ratio: f64,
    max_ratio: f64,
    rng: &mut Rng,
) -> Molecule {
    loop {
        let mut m = reference.clone();
        for atom in &mut m.atoms {
            for x in &mut atom.position {
                *x += sigma * rng.normal();
            }
        }
        if within_distance_window(&m, reference, min_ratio, max_ratio) {
            return m;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_has_unit_variance_and_is_reproducible() {
        let mut rng = Rng::new(7);
        let xs: Vec<f64> = (0..20_000).map(|_| rng.normal()).collect();
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05);
        assert_eq!(Rng::new(7).next_u64(), Rng::new(7).next_u64());
    }

    #[test]
    fn distortions_respect_the_distance_window() {
        let mol = Molecule::from_xyz_file("data/molecules/h2o.xyz").unwrap();
        let mut rng = Rng::new(1);
        for _ in 0..200 {
            let d = distort(&mol, 0.4, 0.6, 1.7, &mut rng);
            assert!(within_distance_window(&d, &mol, 0.6, 1.7));
            assert_ne!(d, mol);
        }
    }
}
