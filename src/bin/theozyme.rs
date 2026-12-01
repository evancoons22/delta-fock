//! Theozyme server: Hartree–Fock for designing electrostatic "active sites" around a
//! reacting molecule. The Python side (`ml/theozyme`) decides where charges go; this
//! program says what they do to the reactant and transition state.
//!
//! One JSON request per line on stdin, one JSON reply per line on stdout, atomic units.
//! A design is a sparse list of `[point_index, charge]` on the points given to `model`.
//!
//! ```text
//! {"cmd":"init","z":[1,6,7],"charge":0,"basis":"6-31g*"}
//! {"cmd":"energies","pos":[geometry, ...]}                         gas-phase single points
//! {"cmd":"optimize","pos":g,"charges":[[q,[x,y,z]],..],"freeze":true}
//! {"cmd":"saddle","pos":g,"follow":[3N],"hessian":[[..]],"charges":[..],"verify":true}
//! {"cmd":"hessian","pos":g}
//! {"cmd":"model","states":[{"name":"R","kind":"min","pos":g},{"name":"TS","kind":"ts","pos":g,
//!        "hessian":[[..]],"mode":[3N]}],"points":[[x,y,z],..],"geometric":true}
//!   -> per state: energy, φ, Π, (∂φ/∂x and Hessian if geometric)
//! {"cmd":"eval","designs":[[[k,q],..],..],"ladder":true}
//!   -> per design and state: vertical SCF energy, Harris energies from the gas-phase and
//!      linear-response densities, one-step energy, SCF iteration counts
//! {"cmd":"relax","designs":[...],"verify":false}
//!   -> per design and state: energy after relaxing in the field (rigid-body frozen)
//! ```

use std::io::{BufRead, Write};
use std::time::Instant;

use delta_fock::gradient::max_component;
use delta_fock::hessian::{
    harmonic_frequencies, internal_projector, numerical_hessian, numerical_hessian_with_guess,
};
use delta_fock::linalg::sym_eigen;
use delta_fock::molecule::{Atom, Molecule};
use delta_fock::optimize::{OptimizeOptions, optimize_geometry, single_point_embedded};
use delta_fock::response::{
    charge_response_with_densities, electrostatic_potential, stability, unit_charge_matrices,
};
use delta_fock::saddle::{SaddleOptions, optimize_saddle};
use delta_fock::{
    AngularForm, BasisSet, Error, InitialGuess, Result, Rhf, RhfResult, ScfOptions, bail,
};
use faer::Mat;
use rayon::prelude::*;
use serde_json::{Value, json};

type Charges = Vec<(f64, [f64; 3])>;

fn field<T: serde::de::DeserializeOwned>(req: &Value, key: &str) -> Result<T> {
    serde_json::from_value(req[key].clone()).map_err(|e| Error(format!("field '{key}': {e}")))
}

fn mat_json(m: &Mat<f64>) -> Value {
    json!(
        (0..m.nrows())
            .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}

fn mat_from(v: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(v.len(), v[0].len(), |i, j| v[i][j])
}

fn positions(m: &Molecule) -> Vec<[f64; 3]> {
    m.atoms.iter().map(|a| a.position).collect()
}

/// One molecular state (reactant minimum, transition state, ...) with everything the
/// design loop reuses: integrals, gas-phase SCF, unit-charge matrices, response densities.
struct State {
    name: String,
    is_ts: bool,
    mol: Molecule,
    rhf: Rhf,
    gas: RhfResult,
    x: Mat<f64>,
    unit: Vec<Mat<f64>>,
    dp: Vec<Mat<f64>>,
    hessian: Option<Mat<f64>>,
    mode: Option<Vec<f64>>,
}

struct Session {
    template: Molecule,
    basis: BasisSet,
    scf: ScfOptions,
    states: Vec<State>,
    points: Vec<[f64; 3]>,
}

impl Session {
    fn init(req: &Value) -> Result<Self> {
        let z: Vec<u32> = field(req, "z")?;
        let basis_name: String = field(req, "basis")?;
        let template = Molecule {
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
        let scf = ScfOptions {
            max_iterations: 200,
            ..ScfOptions::default()
        };
        Ok(Self {
            template,
            basis,
            scf,
            states: Vec::new(),
            points: Vec::new(),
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

    fn charges(req: &Value) -> Result<Charges> {
        if req["charges"].is_null() {
            return Ok(Vec::new());
        }
        let raw: Vec<(f64, [f64; 3])> = field(req, "charges")?;
        Ok(raw)
    }

    fn energies(&self, req: &Value) -> Result<Value> {
        let pos: Vec<Vec<[f64; 3]>> = field(req, "pos")?;
        let charges = Self::charges(req)?;
        let out: Vec<(f64, bool)> = pos
            .par_iter()
            .map(|p| {
                let mol = self.molecule(p).ok()?;
                single_point_embedded(&mol, &self.basis, &self.scf, None, &charges).ok()
            })
            .map(|r| r.map_or((f64::NAN, false), |sp| (sp.energy, true)))
            .collect();
        Ok(
            json!({"ok": true, "energy": out.iter().map(|o| o.0).collect::<Vec<_>>(),
                  "converged": out.iter().map(|o| o.1).collect::<Vec<_>>()}),
        )
    }

    fn optimize(&self, req: &Value) -> Result<Value> {
        let mol = self.molecule(&field::<Vec<[f64; 3]>>(req, "pos")?)?;
        let opts = OptimizeOptions {
            external_charges: Self::charges(req)?,
            freeze_rigid_body: req["freeze"].as_bool().unwrap_or(false),
            gradient_tolerance: req["gtol"].as_f64().unwrap_or(1e-5),
            max_steps: req["max_steps"].as_u64().unwrap_or(200) as usize,
            verbose: req["verbose"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        let r = optimize_geometry(&mol, &self.basis, &self.scf, &opts)?;
        Ok(
            json!({"ok": true, "converged": r.converged, "energy": r.energy,
                  "pos": positions(&r.molecule), "evaluations": r.evaluations}),
        )
    }

    fn saddle(&self, req: &Value) -> Result<Value> {
        let mol = self.molecule(&field::<Vec<[f64; 3]>>(req, "pos")?)?;
        let hessian = if req["hessian"].is_null() {
            None
        } else {
            Some(mat_from(&field::<Vec<Vec<f64>>>(req, "hessian")?))
        };
        let opts = SaddleOptions {
            external_charges: Self::charges(req)?,
            follow: if req["follow"].is_null() {
                None
            } else {
                Some(field(req, "follow")?)
            },
            final_hessian: req["verify"].as_bool().unwrap_or(true),
            recompute_hessian_every: req["recompute"].as_u64().unwrap_or(0) as usize,
            max_steps: req["max_steps"].as_u64().unwrap_or(100) as usize,
            verbose: req["verbose"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        let r = optimize_saddle(&mol, &self.basis, &self.scf, &opts, hessian)?;
        Ok(
            json!({"ok": true, "converged": r.converged, "energy": r.energy,
                  "pos": positions(&r.molecule), "frequencies": r.frequencies,
                  "mode": r.reaction_mode, "hessian": mat_json(&r.hessian),
                  "steps": r.steps, "evaluations": r.evaluations}),
        )
    }

    fn hessian(&self, req: &Value) -> Result<Value> {
        let mol = self.molecule(&field::<Vec<[f64; 3]>>(req, "pos")?)?;
        let h = numerical_hessian(&mol, &self.basis, &self.scf, &Self::charges(req)?, 1e-3)?;
        let (freqs, modes) = harmonic_frequencies(&mol, &h);
        Ok(json!({"ok": true, "hessian": mat_json(&h), "frequencies": freqs, "modes": modes}))
    }

    /// Build the second-order response model of every state for charges on `points`.
    fn model(&mut self, req: &Value) -> Result<Value> {
        let t0 = Instant::now();
        let specs: Vec<Value> = field(req, "states")?;
        self.points = field(req, "points")?;
        let geometric = req["geometric"].as_bool().unwrap_or(false);
        let mut out = Vec::new();
        self.states.clear();
        for spec in specs {
            let mol = self.molecule(&field::<Vec<[f64; 3]>>(&spec, "pos")?)?;
            let rhf = Rhf::new(&mol, &self.basis.with_geometry(&mol))?;
            let gas = rhf.run(&self.scf)?;
            if !gas.converged {
                bail!("gas-phase SCF did not converge for a state");
            }
            let (resp, dp) = charge_response_with_densities(&rhf, &gas, &self.points)?;
            let unit = unit_charge_matrices(&rhf, &self.points);
            let x = rhf.orthogonalizer(self.scf.lindep_threshold);
            let mut hessian = if spec["hessian"].is_null() {
                None
            } else {
                Some(mat_from(&field::<Vec<Vec<f64>>>(&spec, "hessian")?))
            };
            let mut entry = json!({
                "name": spec["name"], "energy": gas.energy, "phi": resp.potential,
                "pol": mat_json(&resp.polarization),
                "lowest_orbital_hessian": resp.lowest_orbital_hessian_eigenvalue,
            });
            if geometric {
                if hessian.is_none() {
                    hessian = Some(numerical_hessian_with_guess(
                        &mol,
                        &self.basis,
                        &self.scf,
                        &[],
                        1e-3,
                        Some(&gas.density),
                    )?);
                }
                entry["hessian"] = mat_json(hessian.as_ref().unwrap());
                entry["dphi_dx"] = json!(self.potential_derivatives(&mol, &gas)?);
            }
            out.push(entry);
            self.states.push(State {
                name: spec["name"].as_str().unwrap_or("?").to_string(),
                is_ts: spec["kind"].as_str() == Some("ts"),
                mol,
                rhf,
                gas,
                x,
                unit,
                dp,
                hessian,
                mode: if spec["mode"].is_null() {
                    None
                } else {
                    Some(field(&spec, "mode")?)
                },
            });
        }
        Ok(json!({"ok": true, "states": out, "seconds": t0.elapsed().as_secs_f64()}))
    }

    /// ∂φ_k/∂x_c (3N rows × K points) by central differences of the gas-phase potential.
    fn potential_derivatives(&self, mol: &Molecule, gas: &RhfResult) -> Result<Vec<Vec<f64>>> {
        let h = 1e-3;
        let n = 3 * mol.atoms.len();
        let tight = ScfOptions {
            energy_tolerance: 1e-11,
            gradient_tolerance: 1e-9,
            guess: InitialGuess::Density(gas.density.clone()),
            ..self.scf.clone()
        };
        (0..n)
            .into_par_iter()
            .map(|c| {
                let mut phis = Vec::new();
                for sign in [1.0, -1.0] {
                    let mut m = mol.clone();
                    m.atoms[c / 3].position[c % 3] += sign * h;
                    let rhf = Rhf::new(&m, &self.basis.with_geometry(&m))?;
                    let res = rhf.run(&tight)?;
                    let unit = unit_charge_matrices(&rhf, &self.points);
                    phis.push(electrostatic_potential(
                        &rhf,
                        &res.density,
                        &self.points,
                        &unit,
                    ));
                }
                Ok((0..self.points.len())
                    .map(|k| (phis[0][k] - phis[1][k]) / (2.0 * h))
                    .collect())
            })
            .collect()
    }

    fn designs(&self, req: &Value) -> Result<Vec<Vec<(usize, f64)>>> {
        let raw: Vec<Vec<(f64, f64)>> = field(req, "designs")?;
        raw.into_iter()
            .map(|d| {
                d.into_iter()
                    .map(|(k, q)| {
                        let k = k as usize;
                        if k >= self.points.len() {
                            bail!("point index {k} out of range");
                        }
                        Ok((k, q))
                    })
                    .collect()
            })
            .collect()
    }

    /// Vertical energies (geometry fixed at the gas-phase state) of each design, with the
    /// ladder of cheaper approximations to the embedded SCF.
    fn eval(&self, req: &Value) -> Result<Value> {
        if self.states.is_empty() {
            bail!("send 'model' first");
        }
        let designs = self.designs(req)?;
        let ladder = req["ladder"].as_bool().unwrap_or(false);
        let cold = req["cold"].as_bool().unwrap_or(false);
        let t0 = Instant::now();
        let mut per_state = serde_json::Map::new();
        for st in &self.states {
            let n = st.rhf.basis.n_basis;
            let rows: Vec<Value> = designs
                .par_iter()
                .map_init(
                    || st.rhf.clone(),
                    |rhf, design| {
                        let charges: Charges =
                            design.iter().map(|&(k, q)| (q, self.points[k])).collect();
                        let mut v = Mat::<f64>::zeros(n, n);
                        let mut p_lr = st.gas.density.clone();
                        for &(k, q) in design {
                            v += q * &st.unit[k];
                            p_lr += q * &st.dp[k];
                        }
                        rhf.set_external_potential(&charges, v);
                        let warm = ScfOptions {
                            guess: InitialGuess::Density(st.gas.density.clone()),
                            ..self.scf.clone()
                        };
                        let t = Instant::now();
                        let res = rhf.run(&warm);
                        let scf_seconds = t.elapsed().as_secs_f64();
                        let mut row = match &res {
                            Ok(r) => json!({"energy": r.energy, "converged": r.converged,
                                            "iterations": r.iterations.len(),
                                            "seconds": scf_seconds}),
                            Err(e) => json!({"energy": f64::NAN, "converged": false,
                                             "error": e.to_string()}),
                        };
                        if ladder {
                            let t = Instant::now();
                            let (e_h0, p1) = rhf.harris_energy(&st.gas.density, &st.x);
                            row["harris_gas"] = json!(e_h0);
                            row["harris_seconds"] = json!(t.elapsed().as_secs_f64());
                            row["one_step_gas"] = json!(rhf.energy_of_density(&p1));
                            let (e_hl, _) = rhf.harris_energy(&p_lr, &st.x);
                            row["harris_lr"] = json!(e_hl);
                            let lr = ScfOptions {
                                guess: InitialGuess::Density(p_lr.clone()),
                                ..self.scf.clone()
                            };
                            if let Ok(r) = rhf.run(&lr) {
                                row["iterations_lr"] = json!(r.iterations.len());
                                row["energy_lr_start"] = json!(r.energy);
                            }
                        }
                        if cold {
                            let gwh = ScfOptions {
                                guess: InitialGuess::Gwh,
                                ..self.scf.clone()
                            };
                            if let Ok(r) = rhf.run(&gwh) {
                                row["iterations_cold"] = json!(r.iterations.len());
                                row["energy_cold"] = json!(r.energy);
                            }
                        }
                        row
                    },
                )
                .collect();
            per_state.insert(st.name.clone(), json!(rows));
        }
        Ok(json!({"ok": true, "results": per_state, "seconds": t0.elapsed().as_secs_f64()}))
    }

    /// Lowest singlet (RHF → RHF) and triplet (RHF → UHF) orbital-Hessian eigenvalues of
    /// each state in each design's field, at the gas-phase geometry. Negative means the
    /// embedded SCF solution is not the lowest-energy electronic state of its kind.
    fn stability(&self, req: &Value) -> Result<Value> {
        let designs = self.designs(req)?;
        let mut per_state = serde_json::Map::new();
        for st in &self.states {
            let rows: Vec<Value> = designs
                .par_iter()
                .map_init(
                    || st.rhf.clone(),
                    |rhf, design| {
                        let charges: Charges =
                            design.iter().map(|&(k, q)| (q, self.points[k])).collect();
                        rhf.set_external_charges(&charges);
                        let warm = ScfOptions {
                            guess: InitialGuess::Density(st.gas.density.clone()),
                            ..self.scf.clone()
                        };
                        match rhf.run(&warm).and_then(|r| {
                            let (s, t) = stability(rhf, &r)?;
                            let (homo, lumo) = r.homo_lumo();
                            Ok((s, t, homo, lumo))
                        }) {
                            Ok((s, t, homo, lumo)) => {
                                json!({"singlet": s, "triplet": t, "homo": homo, "lumo": lumo})
                            }
                            Err(e) => json!({"error": e.to_string()}),
                        }
                    },
                )
                .collect();
            per_state.insert(st.name.clone(), json!(rows));
        }
        Ok(json!({"ok": true, "results": per_state}))
    }

    /// Energies after relaxing each state inside each design's field, with rigid-body
    /// motion frozen. Minima use BFGS seeded with the gas-phase Hessian; transition states
    /// use P-RFO from the gas-phase saddle, following its reaction mode.
    fn relax(&self, req: &Value) -> Result<Value> {
        if self.states.is_empty() {
            bail!("send 'model' first");
        }
        let designs = self.designs(req)?;
        let verify = req["verify"].as_bool().unwrap_or(false);
        let kappa = req["restraint"].as_f64().unwrap_or(0.0);
        // 5e-5 Eh/bohr is ample here: with curvatures ≥ κ the energy left is < 1e-4 kcal/mol.
        let gtol = req["gtol"].as_f64().unwrap_or(5e-5);
        let t0 = Instant::now();
        // Tighter SCF than for single points: line searches compare energies ~1e-8 apart.
        let scf = ScfOptions {
            energy_tolerance: 1e-11,
            gradient_tolerance: 1e-9,
            ..self.scf.clone()
        };
        let mut per_state = serde_json::Map::new();
        for st in &self.states {
            let n3 = 3 * st.mol.atoms.len();
            // The restraint adds κ to every curvature.
            let shifted = st
                .hessian
                .as_ref()
                .map(|h| h + kappa * Mat::<f64>::identity(n3, n3));
            let hinv = shifted
                .as_ref()
                .map(|h| internal_pseudo_inverse(&st.mol, h));
            let rows: Vec<Value> = designs
                .par_iter()
                .map(|design| {
                    let charges: Charges =
                        design.iter().map(|&(k, q)| (q, self.points[k])).collect();
                    let r = if st.is_ts {
                        let opts = SaddleOptions {
                            external_charges: charges,
                            follow: st.mode.clone(),
                            final_hessian: verify,
                            max_steps: 100,
                            gradient_tolerance: gtol,
                            restraint: kappa,
                            ..Default::default()
                        };
                        optimize_saddle(&st.mol, &self.basis, &scf, &opts, shifted.clone()).map(
                            |r| {
                                let n_imag = r.frequencies.iter().filter(|f| **f < -50.0).count();
                                (
                                    r.converged,
                                    r.energy,
                                    positions(&r.molecule),
                                    r.evaluations,
                                    if verify { Some(n_imag) } else { None },
                                )
                            },
                        )
                    } else {
                        let opts = OptimizeOptions {
                            external_charges: charges,
                            freeze_rigid_body: true,
                            max_steps: 120,
                            gradient_tolerance: gtol,
                            initial_inverse_hessian: hinv.clone().filter(|m| m.len() == n3 * n3),
                            restraint: kappa,
                            ..Default::default()
                        };
                        optimize_geometry(&st.mol, &self.basis, &scf, &opts).map(|r| {
                            // Count a noise-limited stop with a small gradient as converged.
                            let conv = r.converged || max_component(&r.gradient) < 2.0 * gtol;
                            (conv, r.energy, positions(&r.molecule), r.evaluations, None)
                        })
                    };
                    match r {
                        Ok((conv, e, pos, evals, n_imag)) => {
                            let rmsd = rmsd(&pos, &positions(&st.mol));
                            json!({"converged": conv, "energy": e, "pos": pos, "evaluations": evals,
                                   "rmsd": rmsd, "n_imag": n_imag})
                        }
                        Err(e) => {
                            json!({"converged": false, "energy": f64::NAN, "error": e.to_string()})
                        }
                    }
                })
                .collect();
            per_state.insert(st.name.clone(), json!(rows));
        }
        Ok(json!({"ok": true, "results": per_state, "seconds": t0.elapsed().as_secs_f64()}))
    }
}

fn rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let s: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>())
        .sum();
    (s / a.len() as f64).sqrt()
}

/// Inverse of the Hessian restricted to internal motions (row-major), for seeding BFGS.
fn internal_pseudo_inverse(mol: &Molecule, h: &Mat<f64>) -> Vec<f64> {
    let p = internal_projector(mol);
    let hp: Mat<f64> = &p * h * &p;
    let (vals, vecs) = sym_eigen(&hp);
    let n = h.nrows();
    let mut m = vec![0.0; n * n];
    for (k, &l) in vals.iter().enumerate() {
        // Rigid-body modes have ~0 eigenvalues; soft or negative internal modes are
        // clamped so the seed stays positive definite.
        if l.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / l.max(0.05);
        for i in 0..n {
            for j in 0..n {
                m[i * n + j] += inv * vecs[(i, k)] * vecs[(j, k)];
            }
        }
    }
    m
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
        "energies" => s.energies(&req),
        "optimize" => s.optimize(&req),
        "saddle" => s.saddle(&req),
        "hessian" => s.hessian(&req),
        "model" => s.model(&req),
        "eval" => s.eval(&req),
        "relax" => s.relax(&req),
        "stability" => s.stability(&req),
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
