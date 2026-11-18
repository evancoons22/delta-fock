"""Oracles: things that turn a batch of geometries into energies and gradients.

The RL environment and every optimiser talk to an oracle and never care which one:

* `HFOracle`        real Hartree-Fock, via the Rust `oracle_server` binary. Expensive.
* `SurrogateOracle` a trained neural potential. ~free, but only trustworthy near
                    the geometries it was trained on.

Both count their evaluations, the currency every method is compared in.
"""

import json
import subprocess
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]


class HFOracle:
    def __init__(self, z, basis, charge=0, binary=None):
        binary = binary or REPO / "target" / "release" / "oracle_server"
        if not Path(binary).exists():
            raise FileNotFoundError(f"{binary} missing: run `cargo build --release` first")
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
        self.z = torch.as_tensor(z)
        self.evaluations = 0
        self._call(cmd="init", z=self.z.tolist(), charge=charge, basis=basis)

    def _call(self, **req):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        if not reply.get("ok"):
            raise RuntimeError(f"oracle_server: {reply.get('error')}")
        return reply

    def __call__(self, pos, slots=None):
        """pos (B,N,3) -> energy (B,), grad (B,N,3), ok (B,) bool. `ok` is False where
        the SCF failed. `slots` (B ints) warm-start each SCF from that slot's last density."""
        if len(pos) == 0:
            return pos.new_zeros(0), pos.new_zeros(pos.shape), torch.zeros(0, dtype=torch.bool)
        req = {"cmd": "eval", "pos": pos.tolist()}
        if slots is not None:
            req["slots"] = [int(s) for s in slots]
        r = self._call(**req)
        self.evaluations += len(pos)
        return (torch.tensor(r["energy"], dtype=torch.float64),
                torch.tensor(r["grad"], dtype=torch.float64),
                torch.tensor(r["converged"]))

    def optimize(self, pos, hinv=None, gtol=1e-5, max_step=0.3, max_steps=100):
        """Run the Rust BFGS optimiser from pos (N,3). `hinv` optionally seeds the
        inverse Hessian (3N,3N). Returns the server reply (evaluations, pos, ...)."""
        req = {"cmd": "optimize", "pos": pos.tolist(), "gtol": gtol,
               "max_step": max_step, "max_steps": max_steps}
        if hinv is not None:
            req["hinv"] = hinv.reshape(-1).tolist()
        r = self._call(**req)
        self.evaluations += r["evaluations"]
        return r

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class SurrogateOracle:
    def __init__(self, model, z):
        self.model = model
        self.z = torch.as_tensor(z)
        self.evaluations = 0

    def __call__(self, pos, slots=None):
        self.evaluations += len(pos)
        e, g = self.model.energy_and_grad(self.z, pos)
        return e, g, torch.ones(len(pos), dtype=torch.bool)
