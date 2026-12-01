//! Hartree–Fock "oracle" server: lets an external program (the Python RL / ML code in
//! `ml/`) ask for energies, gradients and BFGS optimisations over a pipe.
//!
//! One JSON request per line on stdin, one JSON reply per line on stdout. All
//! quantities are in atomic units (bohr, hartree, hartree/bohr).
//!
//! ```text
//! {"cmd":"init","z":[8,1,1],"charge":0,"basis":"6-31g"}
//!   -> {"ok":true,"n_basis":13}
//! {"cmd":"eval","pos":[[[x,y,z],...],...],"slots":[0,1,...]}
//!   -> {"ok":true,"energy":[...],"grad":[[[..]]],"converged":[...],"evaluations":N}
//! {"cmd":"optimize","pos":[[x,y,z],...],"hinv":[...],"gtol":1e-5,"max_step":0.3,"max_steps":100}
//!   -> {"ok":true,"converged":true,"evaluations":5,"energy":E,"pos":[...],"max_gradient":[...]}
//! ```
//!
//! `eval` takes a *batch* of geometries and evaluates them in parallel. `slots` is
//! optional: geometries sharing a slot id across calls warm-start the SCF from that
//! slot's last converged density, exactly as the BFGS optimiser does between steps.
//! `evaluations` is the running count of energy+gradient calls, the currency every
//! optimiser is charged in.

use std::collections::HashMap;
use std::io::{BufRead, Write};

use delta_fock::molecule::{Atom, Molecule};
use delta_fock::optimize::{OptimizeOptions, optimize_geometry, single_point};
use delta_fock::{AngularForm, BasisSet, Error, Result, ScfOptions, bail};
use faer::Mat;
use rayon::prelude::*;
use serde_json::{Value, json};

struct Session {
    template: Molecule,
    basis: BasisSet,
    scf: ScfOptions,
    densities: HashMap<i64, Mat<f64>>,
    evaluations: usize,
}

fn field<T: serde::de::DeserializeOwned>(req: &Value, key: &str) -> Result<T> {
    serde_json::from_value(req[key].clone()).map_err(|e| Error(format!("field '{key}': {e}")))
}

impl Session {
    fn init(req: &Value) -> Result<Self> {
        let z: Vec<u32> = field(req, "z")?;
        let basis_name: String = field(req, "basis")?;
        let template = Molecule {
            // Placeholder positions: the basis only needs the elements.
            atoms: z
                .iter()
                .enumerate()
                .map(|(i, &z)| Atom {
                    z,
                    position: [0.0, 0.0, 2.0 * i as f64],
                })
                .collect(),
            charge: req["charge"].as_i64().unwrap_or(0) as i32,
        };
        let basis = BasisSet::new(&template, &basis_name, AngularForm::Spherical)?;
        Ok(Self {
            template,
            basis,
            scf: ScfOptions::default(),
            densities: HashMap::new(),
            evaluations: 0,
        })
    }

    fn molecule(&self, pos: &[[f64; 3]]) -> Result<Molecule> {
        if pos.len() != self.template.atoms.len() {
            bail!(
                "expected {} atoms, got {}",
                self.template.atoms.len(),
                pos.len()
            );
        }
        let mut m = self.template.clone();
        for (a, p) in m.atoms.iter_mut().zip(pos) {
            a.position = *p;
        }
        Ok(m)
    }

    fn eval(&mut self, req: &Value) -> Result<Value> {
        let pos: Vec<Vec<[f64; 3]>> = field(req, "pos")?;
        let slots: Option<Vec<i64>> = if req["slots"].is_null() {
            None
        } else {
            Some(field(req, "slots")?)
        };
        if slots.as_ref().is_some_and(|s| s.len() != pos.len()) {
            bail!("'slots' must have one entry per geometry");
        }
        let mols = pos
            .iter()
            .map(|p| self.molecule(p))
            .collect::<Result<Vec<_>>>()?;
        let points: Vec<_> = mols
            .par_iter()
            .enumerate()
            .map(|(i, mol)| {
                let warm = slots.as_ref().and_then(|s| self.densities.get(&s[i]));
                // A warm start from a far-away geometry can stall; retry from scratch.
                warm.and_then(|d| single_point(mol, &self.basis, &self.scf, Some(d)).ok())
                    .or_else(|| single_point(mol, &self.basis, &self.scf, None).ok())
            })
            .collect();
        self.evaluations += points.len();

        let n = self.template.atoms.len();
        let (mut energy, mut grad, mut converged) = (vec![], vec![], vec![]);
        for (i, p) in points.into_iter().enumerate() {
            converged.push(p.is_some());
            match p {
                Some(p) => {
                    energy.push(p.energy);
                    grad.push(p.gradient);
                    if let Some(s) = &slots {
                        self.densities.insert(s[i], p.density);
                    }
                }
                None => {
                    energy.push(0.0);
                    grad.push(vec![[0.0; 3]; n]);
                }
            }
        }
        Ok(
            json!({"ok": true, "energy": energy, "grad": grad, "converged": converged,
                  "evaluations": self.evaluations}),
        )
    }

    fn optimize(&mut self, req: &Value) -> Result<Value> {
        let pos: Vec<[f64; 3]> = field(req, "pos")?;
        let mol = self.molecule(&pos)?;
        let mut opts = OptimizeOptions::default();
        if let Some(v) = req["gtol"].as_f64() {
            opts.gradient_tolerance = v;
        }
        if let Some(v) = req["max_step"].as_f64() {
            opts.max_step = v;
        }
        if let Some(v) = req["max_steps"].as_u64() {
            opts.max_steps = v as usize;
        }
        if !req["hinv"].is_null() {
            opts.initial_inverse_hessian = Some(field(req, "hinv")?);
        }
        let r = optimize_geometry(&mol, &self.basis, &self.scf, &opts)?;
        self.evaluations += r.evaluations;
        Ok(json!({
            "ok": true, "converged": r.converged, "evaluations": r.evaluations,
            "energy": r.energy,
            "pos": r.molecule.atoms.iter().map(|a| a.position).collect::<Vec<_>>(),
            "max_gradient": r.history.iter().map(|h| h.max_gradient).collect::<Vec<_>>(),
        }))
    }
}

fn handle(session: &mut Option<Session>, line: &str) -> Result<Value> {
    let req: Value = serde_json::from_str(line).map_err(|e| Error(format!("bad JSON: {e}")))?;
    let cmd = req["cmd"].as_str().unwrap_or("");
    if cmd == "init" {
        let s = Session::init(&req)?;
        let n_basis = s.basis.n_basis;
        *session = Some(s);
        return Ok(json!({"ok": true, "n_basis": n_basis}));
    }
    let Some(s) = session.as_mut() else {
        bail!("send an 'init' command first");
    };
    match cmd {
        "eval" => s.eval(&req),
        "optimize" => s.optimize(&req),
        other => bail!("unknown command '{other}'"),
    }
}

fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut session = None;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let reply = handle(&mut session, &line)
            .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()}));
        if writeln!(stdout, "{reply}")
            .and_then(|_| stdout.flush())
            .is_err()
        {
            break;
        }
    }
}
