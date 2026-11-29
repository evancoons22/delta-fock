"""Client for the Rust `theozyme` server (one JSON request per line)."""

import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


class Theozyme:
    def __init__(self, z, charge=0, basis="6-31g*", binary=None, threads=None):
        binary = binary or REPO / "target" / "release" / "theozyme"
        if not Path(binary).exists():
            raise FileNotFoundError(f"{binary} missing: run `cargo build --release` first")
        env = None
        if threads:
            import os

            env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, env=env)
        self.z = list(map(int, z))
        self.n_basis = self.call(cmd="init", z=self.z, charge=int(charge), basis=basis)["n_basis"]

    def call(self, **req):
        def conv(x):
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            raise TypeError(type(x))

        self.proc.stdin.write(json.dumps(req, default=conv) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("theozyme server exited")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f"theozyme: {reply.get('error')}")
        return reply

    @staticmethod
    def charges(design, points):
        """Sparse design [(k, q), ...] -> [[q, [x, y, z]], ...]."""
        return [[float(q), list(map(float, points[k]))] for k, q in design]

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
