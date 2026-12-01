"""Measure fresh-molecule energy response using three solver paths."""
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import df, dft, lib

from gen_fock_dataset import load_atom_coords, make_mol
from exp3_wallclock_large import KCAL, diag_fock, make_mf, sym_orth

MODEL = "ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet"
OUT = Path("ml/results/delta_fock/wallclock_motifs_b3lyp.json")


def build_driver(binary):
    artifacts = subprocess.check_output(
        ["cargo", "build", "--release", "--lib", "--message-format=json"], text=True
    )
    args = []
    for line in artifacts.splitlines():
        item = json.loads(line)
        name = item.get("target", {}).get("name")
        if name in {"delta_fock", "faer", "serde", "serde_json"}:
            for filename in item.get("filenames", []):
                if filename.endswith(".rlib"):
                    args.extend(["--extern", f"{name}={filename}"])
                    deps = Path(filename).parent
                    if name == "faer":
                        deps_dir = deps
    subprocess.run(["rustc", "--edition=2024", "-O", "-L", f"dependency={deps_dir}",
                    *args, Path(__file__).with_name("predict.rs"), "-o", binary], check=True)


def measure(binary, geometry, mode):
    start = perf_counter()
    mol = make_mol(*geometry, "def2-svp")
    mf = make_mf(mol, "b3lyp")
    row = {}
    if mode == "pyscf":
        energy = mf.kernel()
    else:
        s, h = mf.get_ovlp(), mf.get_hcore()
        dm = mf.init_guess_by_minao(mol)
        j, _ = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=False)).get_jk(dm, with_k=False)
        pbe = dft.RKS(mol)
        pbe.grids.level = 0
        vxc = pbe._numint.nr_rks(mol, pbe.grids, "PBE", dm)[2]
        base = h + j + vxc
        base = (base + base.T) * 0.5
        before_rust = perf_counter()
        payload = dict(z=mol.atom_charges().tolist(), pos=mol.atom_coords().tolist(),
                       f=base.tolist(), s=s.tolist())
        raw = subprocess.check_output([binary, MODEL], input=json.dumps(payload).encode())
        pred = base + np.frombuffer(raw, dtype="<f8").reshape(base.shape)
        row["rust_bridge_s"] = perf_counter() - before_rust
        x, occ = sym_orth(s), mol.nelectron // 2
        _, _, dm1 = diag_fock((pred + pred.T) * 0.5, x, occ)
        if mode == "warm_scf":
            energy = mf.kernel(dm0=dm1)
        else:
            vhf = mf.get_veff(mol, dm1)
            f1 = h + vhf
            var = mf.energy_elec(dm=dm1, h1e=h, vhf=vhf)[0] + mol.energy_nuc()
            _, _, dm2 = diag_fock(f1, x, occ)
            energy = var + 0.5 * np.einsum("ij,ji->", dm2 - dm1, f1)
    row.update(seconds=perf_counter() - start, energy_eh=float(energy), nao=mol.nao)
    if mode != "one_fock":
        if not mf.converged:
            raise RuntimeError("SCF failed to converge")
        row["cycles"] = mf.cycles
    return row


def main():
    lib.num_threads(4)
    cases = ["dimethyl_ether", "benzene", "paracetamol"]
    modes = ["pyscf", "warm_scf", "one_fock"]
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "predict"
        build_driver(binary)
        for repeat in range(3):
            for name in cases:
                geometry = load_atom_coords(name)
                for mode in modes[repeat:] + modes[:repeat]:
                    row = dict(name=name, trial=repeat, mode=mode, **measure(binary, geometry, mode))
                    rows.append(row)
                    print(row, flush=True)
                    OUT.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
