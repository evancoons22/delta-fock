//! Shared helpers for the integration tests.
#![allow(dead_code)]

use delta_fock::{AngularForm, BasisSet, Molecule};
use serde_json::Value;

pub fn reference(name: &str) -> Value {
    let path = format!("{}/tests/reference/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

pub fn molecule(name: &str) -> Molecule {
    Molecule::from_xyz_file(format!(
        "{}/data/molecules/{name}.xyz",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// Molecule and basis for a reference "case" object with molecule/basis/cartesian keys.
pub fn system(case: &Value) -> (Molecule, BasisSet) {
    let mol = molecule(case["molecule"].as_str().unwrap());
    let form = if case["cartesian"].as_bool().unwrap() {
        AngularForm::Cartesian
    } else {
        AngularForm::Spherical
    };
    let basis = BasisSet::new(&mol, case["basis"].as_str().unwrap(), form).unwrap();
    (mol, basis)
}

pub fn label(case: &Value) -> String {
    format!(
        "{}/{}{}",
        case["molecule"].as_str().unwrap(),
        case["basis"].as_str().unwrap(),
        if case["cartesian"].as_bool().unwrap() {
            " (cart)"
        } else {
            ""
        }
    )
}

pub fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

pub fn matrix(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(f64s).collect()
}
