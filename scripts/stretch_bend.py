"""Compute RHF minus xTB energies and projected gradients for planar H displacements."""
import csv
from pathlib import Path
import numpy as np
from pyscf import scf, gto
from tblite.interface import Calculator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml/results/stretch_bend.csv"
# atom indices: central atom, angular reference, moving hydrogen
ATOMS = {"h2o": (0,1,2), "ch4": (0,1,2), "nh3": (0,1,2),
         "formaldehyde": (0,1,2), "ch3oh": (1,0,5)}

def main():
    rows = []
    for name, (center, ref, moving) in ATOMS.items():
        atoms = [a.split() for a in (ROOT/f"data/molecules/{name}.xyz").read_text().splitlines()[2:]]
        z = np.array([{"H":1,"C":6,"N":7,"O":8}[a[0]] for a in atoms])
        start = np.array([a[1:] for a in atoms], dtype=float)
        bond = start[moving] - start[center]
        length = np.linalg.norm(bond)
        axis = bond/length
        tangent = start[ref]-start[center]
        tangent -= tangent.dot(axis)*axis
        tangent /= np.linalg.norm(tangent)
        for u in np.linspace(-1,1,7):
            for v in np.linspace(-1,1,7):
                angle = np.deg2rad(15)*v
                radial = np.cos(angle)*axis + np.sin(angle)*tangent
                angular = -np.sin(angle)*axis + np.cos(angle)*tangent
                distance = length*(1+.15*u)
                pos = start.copy()
                pos[moving] = start[center]+distance*radial
                pos /= .529177210903
                calc = Calculator("GFN2-xTB",z,pos)
                calc.set("verbosity",0)
                low = calc.singlepoint()
                mol = gto.M(atom=list(zip(z.tolist(),pos)),basis="cc-pvdz",unit="Bohr",verbose=0)
                mf = scf.RHF(mol).run(conv_tol=1e-10)
                if not mf.converged:
                    raise ValueError((name,u,v))
                grad = (mf.nuc_grad_method().kernel()-low.get("gradient"))[moving]*627.509/.529177210903
                rows.append([name,u,v,.15*length,distance*np.deg2rad(15),
                             (mf.e_tot-low.get("energy"))*627.509,grad@radial,grad@angular])
    with DATA.open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow("mol,u,v,du,dv,delta,radial,tangent".split(","))
        writer.writerows(rows)

if __name__ == "__main__":
    main()
