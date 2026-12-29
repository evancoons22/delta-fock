//! Analytic nuclear gradients of the RHF energy (milestone M5).
//!
//! The force on a nucleus is F_A = −dE/dR_A. Differentiating
//! E = Σ P_μν H_μν + ½ Σ Γ_μνλσ (μν|λσ) + E_nn with respect to a nuclear coordinate X
//! gives
//!
//! ```text
//! dE/dX = Σ_μν P_μν ∂H_μν/∂X                         (core Hamiltonian)
//!       + ½ Σ_μνλσ Γ_μνλσ ∂(μν|λσ)/∂X                 (electron repulsion)
//!       − Σ_μν W_μν ∂S_μν/∂X                          (overlap / "Pulay" term)
//!       + ∂E_nn/∂X                                    (nuclear repulsion)
//!
//! W_μν = 2 Σ_{i ∈ occ} ε_i C_μi C_νi                  (energy-weighted density)
//! ```
//!
//! **Why no ∂C/∂X term?** The energy is *stationary* with respect to the MO
//! coefficients, so their first-order change does not affect E. The only catch
//! is that the orbitals must stay orthonormal (CᵀSC = 1), and S itself moves
//! with the atoms. Enforcing that constraint is what produces the −W·∂S term.
//!
//! **Why does the basis move at all?** The basis functions are centred on atoms,
//! so moving an atom drags its functions with it. The terms involving ∂χ are
//! sometimes called *Pulay forces*. With a complete basis they would vanish,
//! leaving only the Hellmann–Feynman force (the electrostatic pull of the
//! electron cloud on the nucleus).

use faer::Mat;
use rayon::prelude::*;

use crate::Result;
use crate::basis::{BasisSet, Shell};
use crate::integrals::cartesian_to_functions;
use crate::integrals::one_electron::{
    kinetic_bra_derivative, nuclear_bra_derivative, overlap_bra_derivative,
};
use crate::integrals::two_electron::eri_gradient;
use crate::molecule::{Molecule, distance};
use crate::scf::{InitialGuess, Rhf, RhfResult, ScfOptions};

/// One `[d/dx, d/dy, d/dz]` per atom, in hartree/bohr.
pub type Gradient = Vec<[f64; 3]>;

/// The gradient split into its physical contributions, which is useful for learning and debugging.
#[derive(Debug, Clone)]
pub struct GradientTerms {
    pub nuclear_repulsion: Gradient,
    /// Σ P ∂(T + V)/∂X, including the Hellmann–Feynman part ⟨∂V/∂R_C⟩.
    pub core_hamiltonian: Gradient,
    /// −Σ W ∂S/∂X.
    pub overlap: Gradient,
    /// ½ Σ Γ ∂(μν|λσ)/∂X.
    pub two_electron: Gradient,
    /// External point charges (zero without embedding): basis functions moving
    /// through their potential, plus nucleus–charge repulsion.
    pub embedding: Gradient,
}

impl GradientTerms {
    pub fn total(&self) -> Gradient {
        let mut g = self.nuclear_repulsion.clone();
        for part in [
            &self.core_hamiltonian,
            &self.overlap,
            &self.two_electron,
            &self.embedding,
        ] {
            add(&mut g, part, 1.0);
        }
        g
    }
}

fn add(acc: &mut Gradient, other: &Gradient, scale: f64) {
    for (a, b) in acc.iter_mut().zip(other) {
        for k in 0..3 {
            a[k] += scale * b[k];
        }
    }
}

/// dE_nn/dX_A = −Σ_{B≠A} Z_A Z_B (X_A − X_B) / R_AB³.
pub fn nuclear_repulsion_gradient(mol: &Molecule) -> Gradient {
    let mut g = vec![[0.0; 3]; mol.atoms.len()];
    for (i, (a, ga)) in mol.atoms.iter().zip(&mut g).enumerate() {
        for (j, b) in mol.atoms.iter().enumerate() {
            if i != j {
                let r = distance(a.position, b.position);
                for (k, gk) in ga.iter_mut().enumerate() {
                    *gk -= (a.z * b.z) as f64 * (a.position[k] - b.position[k]) / r.powi(3);
                }
            }
        }
    }
    g
}

/// Σ_{μ ∈ a, ν ∈ b} D_μν · block_μν for a block in final basis functions.
fn contract(block: &[f64], d: &Mat<f64>, oa: usize, na: usize, ob: usize, nb: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..na {
        for j in 0..nb {
            s += d[(oa + i, ob + j)] * block[i * nb + j];
        }
    }
    s
}

/// Analytic RHF gradient, term by term, for a converged SCF `result`.
pub fn rhf_gradient_terms(rhf: &Rhf, result: &RhfResult) -> GradientTerms {
    let mol = &rhf.molecule;
    let basis = &rhf.basis;
    let n_atoms = mol.atoms.len();
    let nocc = result.n_occupied;

    // Density and energy-weighted density from the same set of orbitals.
    let c = &result.coefficients;
    let occ = c.subcols(0, nocc);
    let p: Mat<f64> = 2.0 * occ * occ.transpose();
    let eps_occ = Mat::from_fn(nocc, nocc, |i, j| {
        if i == j {
            result.orbital_energies[i]
        } else {
            0.0
        }
    });
    let w: Mat<f64> = 2.0 * occ * &eps_occ * occ.transpose();

    let mut core = vec![[0.0; 3]; n_atoms];
    let mut overlap = vec![[0.0; 3]; n_atoms];
    let mut embedding = nuclear_external_gradient(mol, &rhf.external_charges).0;
    let charges = mol.point_charges();

    // One-electron terms. ∂X_μν/∂R_A has a bra part (μ on A) and a ket part (ν on A).
    // Because X and the densities are symmetric, the ket part of the pair (a, b) equals
    // the bra part of (b, a). So sum bra derivatives over *all* ordered pairs, times 2.
    let one_shell = |(ia, sa): (usize, &Shell)| {
        let zero = || vec![[0.0; 3]; n_atoms];
        let (mut core, mut overlap, mut embedding) = (zero(), zero(), zero());
        for (ib, sb) in basis.shells.iter().enumerate() {
            let (oa, ob) = (basis.offsets[ia], basis.offsets[ib]);
            let (na, nb) = (sa.n_functions, sb.n_functions);
            let to_functions =
                |blocks: [Vec<f64>; 3]| blocks.map(|b| cartesian_to_functions(b, &[sa, sb]));

            let ds = to_functions(overlap_bra_derivative(sa, sb));
            let dt = to_functions(kinetic_bra_derivative(sa, sb));
            for k in 0..3 {
                overlap[sa.atom][k] -= 2.0 * contract(&ds[k], &w, oa, na, ob, nb);
                core[sa.atom][k] += 2.0 * contract(&dt[k], &p, oa, na, ob, nb);
            }

            for (ic, &charge) in charges.iter().enumerate() {
                let dv = to_functions(nuclear_bra_derivative(sa, sb, charge));
                for k in 0..3 {
                    let v = contract(&dv[k], &p, oa, na, ob, nb);
                    // Basis functions moving with atom A ...
                    core[sa.atom][k] += 2.0 * v;
                    // ... and the nucleus C moving under fixed functions (Hellmann–Feynman).
                    // Translational invariance: ∂/∂C = −(∂/∂A + ∂/∂B), and summed over ordered
                    // pairs the ∂/∂B part equals the ∂/∂A part.
                    core[ic][k] -= 2.0 * v;
                }
            }
            // External charges carry no basis functions: only the basis-function part
            // acts on the molecule (the Hellmann–Feynman part is a force on the charge).
            for &charge in &rhf.external_charges {
                let dv = to_functions(nuclear_bra_derivative(sa, sb, charge));
                for k in 0..3 {
                    embedding[sa.atom][k] += 2.0 * contract(&dv[k], &p, oa, na, ob, nb);
                }
            }
        }
        (core, overlap, embedding)
    };
    let parts: Vec<_> = (basis.shells.par_iter().enumerate())
        .map(one_shell)
        .collect();
    for (c, o, e) in &parts {
        add(&mut core, c, 1.0);
        add(&mut overlap, o, 1.0);
        add(&mut embedding, e, 1.0);
    }

    GradientTerms {
        nuclear_repulsion: nuclear_repulsion_gradient(mol),
        core_hamiltonian: core,
        overlap,
        two_electron: eri_gradient(basis, &p, n_atoms),
        embedding,
    }
}

/// Gradient of Σ_A Σ_k Z_A q_k / |R_A − r_k| with respect to the nuclei and to the charges.
fn nuclear_external_gradient(mol: &Molecule, charges: &[(f64, [f64; 3])]) -> (Gradient, Gradient) {
    let mut g_atoms = vec![[0.0; 3]; mol.atoms.len()];
    let mut g_charges = vec![[0.0; 3]; charges.len()];
    for (a, ga) in mol.atoms.iter().zip(&mut g_atoms) {
        for (&(q, r), gc) in charges.iter().zip(&mut g_charges) {
            let d = distance(a.position, r);
            for k in 0..3 {
                let v = a.z as f64 * q * (a.position[k] - r[k]) / d.powi(3);
                ga[k] -= v;
                gc[k] += v;
            }
        }
    }
    (g_atoms, g_charges)
}

/// dE/dr_k for each external point charge (hartree/bohr): minus the force the
/// molecule's electrons and nuclei exert on it. This is pure Hellmann–Feynman,
/// since the charges carry no basis functions.
pub fn external_charge_gradient(rhf: &Rhf, result: &RhfResult) -> Gradient {
    let basis = &rhf.basis;
    let p = &result.density;
    let mut g = nuclear_external_gradient(&rhf.molecule, &rhf.external_charges).1;
    for (ia, sa) in basis.shells.iter().enumerate() {
        for (ib, sb) in basis.shells.iter().enumerate() {
            let (oa, ob) = (basis.offsets[ia], basis.offsets[ib]);
            let (na, nb) = (sa.n_functions, sb.n_functions);
            for (gc, &charge) in g.iter_mut().zip(&rhf.external_charges) {
                let dv = nuclear_bra_derivative(sa, sb, charge)
                    .map(|b| cartesian_to_functions(b, &[sa, sb]));
                for k in 0..3 {
                    gc[k] -= 2.0 * contract(&dv[k], p, oa, na, ob, nb);
                }
            }
        }
    }
    g
}

/// Analytic RHF gradient dE/dR (hartree/bohr), one `[x, y, z]` per atom.
pub fn rhf_gradient(rhf: &Rhf, result: &RhfResult) -> Gradient {
    rhf_gradient_terms(rhf, result).total()
}

/// Gradient by central finite differences, [E(X + h) − E(X − h)] / 2h.
///
/// It needs 6 × N_atoms SCF calculations and has O(h²) truncation error. It is
/// useful only to check the analytic gradient.
pub fn numerical_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    opts: &ScfOptions,
    step: f64,
) -> Result<Gradient> {
    let reference = Rhf::new(mol, basis)?.run(opts)?;
    let mut g = vec![[0.0; 3]; mol.atoms.len()];
    for (atom, ga) in g.iter_mut().enumerate() {
        for (k, gk) in ga.iter_mut().enumerate() {
            let mut energies = [0.0; 2];
            for (e, sign) in energies.iter_mut().zip([1.0, -1.0]) {
                let mut displaced = mol.clone();
                displaced.atoms[atom].position[k] += sign * step;
                let rhf = Rhf::new(&displaced, &basis.with_geometry(&displaced))?;
                let run_opts = ScfOptions {
                    guess: InitialGuess::Density(reference.density.clone()),
                    ..opts.clone()
                };
                *e = rhf.run(&run_opts)?.energy;
            }
            *gk = (energies[0] - energies[1]) / (2.0 * step);
        }
    }
    Ok(g)
}

/// Largest absolute component of a gradient.
pub fn max_component(g: &Gradient) -> f64 {
    g.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Root-mean-square component of a gradient.
pub fn rms(g: &Gradient) -> f64 {
    let n = g.len() * 3;
    (g.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt()
}
