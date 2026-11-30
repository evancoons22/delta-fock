"""Generate seven real-input parity cases for the committed motif checkpoint.

Run from the repo root with ml/ and scripts/ on PYTHONPATH.
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from pyscf import df, dft

from delta_fock.export_rust import export_parity_fixture
from gen_fock_dataset import load_atom_coords, make_mol


def main(out):
    model = Path("ml/results/delta_fock/delta_fock_b3lyp_motifs_dfjxc0.dfnet")
    with model.open("rb") as f:
        assert f.read(8) == b"DFNET001"
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        weights = np.frombuffer(f.read(), dtype="<f4")
    state = {}
    for tensor in header["tensors"]:
        start = tensor["offset"]
        array = weights[start:start + tensor["len"]].reshape(tensor["shape"])
        state[tensor["name"]] = torch.from_numpy(array.copy())

    entries, inputs = [], {}
    for i, name in enumerate(("dimethyl_ether", "benzene", "uracil", "paracetamol",
                              "aspirin", "alanine_dipeptide", "caffeine")):
        mol = make_mol(*load_atom_coords(name), "def2-svp")
        mf = dft.RKS(mol)
        dm = mf.init_guess_by_minao(mol)
        coulomb, _ = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=False)).get_jk(dm, with_k=False)
        mf.grids.level = 0
        vxc = mf._numint.nr_rks(mol, mf.grids, "PBE", dm)[2]
        fock = mf.get_hcore() + coulomb + vxc
        inputs[f"f_dfjxc0_{i}"] = 0.5 * (fock + fock.T)
        inputs[f"s_{i}"] = mf.get_ovlp()
        inputs[f"pos_{i}"] = mol.atom_coords()
        inputs[f"z_{i}"] = mol.atom_charges()
        entries.append(dict(idx=i, name=name, split="test", geom_idx=0))

    with tempfile.TemporaryDirectory() as tmp:
        ckpt, dataset = Path(tmp) / "model.pt", Path(tmp) / "inputs.npz"
        torch.save(dict(config=header["config"], state=state), ckpt)
        np.savez(dataset, meta_json=json.dumps(dict(entries=entries)), **inputs)
        export_parity_fixture(ckpt, dataset, [e["name"] for e in entries], out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
