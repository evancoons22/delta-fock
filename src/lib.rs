//! delta-fock: quantum chemistry from scratch, in Rust.
//!
//! The pipeline for a Hartree–Fock calculation:
//!
//! 1. [`molecule`]: read nuclear positions and charge.
//! 2. [`basis`]: place contracted Gaussian shells on every atom.
//! 3. [`integrals`]: compute S, T, V and the electron-repulsion integrals.
//! 4. [`scf`]: iterate the Roothaan–Hall equations to self-consistency.
//!
//! ```no_run
//! use delta_fock::{AngularForm, BasisSet, Molecule, Rhf, ScfOptions};
//!
//! let mol = Molecule::from_xyz_file("data/molecules/h2o.xyz").unwrap();
//! let basis = BasisSet::new(&mol, "cc-pvdz", AngularForm::Spherical).unwrap();
//! let result = Rhf::new(&mol, &basis).unwrap().run(&ScfOptions::default()).unwrap();
//! println!("E(RHF) = {:.10} Eh", result.energy);
//! ```

pub mod basis;
pub mod boys;
pub mod delta_fock;
mod error;
pub mod gradient;
pub mod hessian;
pub mod integrals;
pub mod linalg;
pub mod molecule;
pub mod optimize;
#[cfg(feature = "python")]
mod python;
pub mod response;
pub mod saddle;
pub mod sample;
pub mod scf;
pub mod units;

pub use basis::{AngularForm, BasisSet};
pub use delta_fock::{DeltaFockConfig, DeltaFockModel};
pub use error::{Error, Result};
pub use molecule::Molecule;
pub use scf::{BracketGatedResult, HarrisBracketResult, InitialGuess, Rhf, RhfResult, ScfOptions};
