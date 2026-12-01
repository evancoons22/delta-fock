//! Physical constants and unit conversions.
//!
//! Everything inside delta-fock is in **atomic units**: lengths in bohr, energies
//! in hartree, masses in electron masses, and ħ = e = mₑ = 4πε₀ = 1. Convert
//! only when reading input or printing output.

/// One bohr expressed in ångström (same value PySCF uses, so geometries agree bit-for-bit).
pub const BOHR_IN_ANGSTROM: f64 = 0.52917721092;

/// Multiply ångström by this to get bohr.
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / BOHR_IN_ANGSTROM;

/// One hartree expressed in electron-volts (CODATA 2018).
pub const HARTREE_TO_EV: f64 = 27.211386245988;

/// One hartree expressed in kcal/mol.
pub const HARTREE_TO_KCAL_MOL: f64 = 627.509474;
