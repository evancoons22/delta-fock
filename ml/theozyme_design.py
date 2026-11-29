"""Experiment B: designing active sites, with and without a learned (meta-RL) designer.

Objective: lower the barrier ΔE‡ = E(TS) − E(R) of a reaction with at most 4 residues
(see theozyme/sites.py), scored by the second-order response model at the gas-phase
geometries. (The harmonic relaxation term is unreliable for floppy substrates; see
docs/research/2026-11-27-electronic-response-and-rl-theozyme-design.md.) Experiment C (theozyme_verify.py) checks the winners with exact embedded
SCF and full relaxation. `--epsilon` screens the residue charges (4: protein-like,
1: bare charges).

Stage 1, per reaction, no learning: greedy, beam search (width 128), simulated
annealing (3 seeds × 20k moves), best of 1000 random designs.

Stage 2, the meta-layer: four leave-two-out folds over the eight reactions. A PPO
policy trains on six and designs for the two it has never seen, from one greedy
rollout and from the best of 32 sampled rollouts. Two feature sets:
physics (response-model features) and geometry only (the ablation). A per-reaction
policy (trained on the test reaction itself) gives the ceiling for RL.

    uv run theozyme_design.py --stage baselines
    uv run theozyme_design.py --stage meta --fold 0 --features physics   # one fold
"""

import argparse
import json
import time

import numpy as np
import torch

from theozyme.pipeline import Reaction
from theozyme.reactions import REPO
from theozyme.rl import Task, evaluate, train
from theozyme.search import anneal, beam, greedy, random_search

OUT = REPO / "ml" / "results" / "theozyme"
ALL = ["hcn", "h2co", "nh3", "formamide", "sn2", "ch2nh", "vinyl", "h2co3"]
FOLDS = [["hcn", "formamide"], ["h2co", "sn2"], ["nh3", "vinyl"], ["ch2nh", "h2co3"]]


def load_tasks(names, relax=False, epsilon=4.0):
    tasks = {}
    for n in names:
        rx = Reaction(n, server=False, epsilon=epsilon)
        tasks[n] = (Task(n, rx.sites, rx.model, relax=relax, prep=rx.prep), rx)
    return tasks


def tag(relax, epsilon):
    return f"eps{epsilon:g}{'_relax' if relax else ''}"


def baselines(relax, epsilon, names=None):
    tasks = load_tasks(names or ALL, relax, epsilon)
    path = OUT / f"design_baselines_{tag(relax, epsilon)}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for n, (t, rx) in tasks.items():
        res = {"gas_barrier": rx.model.gas, "scale": t.scale}
        t0 = time.time()
        res["greedy"] = greedy(t.acts)
        res["greedy_s"] = time.time() - t0
        t0 = time.time()
        res["beam"] = beam(t.acts, 128)
        res["beam_s"] = time.time() - t0
        t0 = time.time()
        runs = [anneal(t.acts, 20000, seed=s) for s in range(3)]
        res["anneal"] = min(runs, key=lambda r: r[1])
        res["anneal_runs"] = [r[1] for r in runs]
        res["anneal_s"] = (time.time() - t0) / 3
        d, v, vals = random_search(t.acts, 1000, seed=0)
        res["random"] = (d, v)
        res["random_mean"] = float(np.mean(vals))
        res["random_quantiles"] = np.quantile(vals, [0.01, 0.1, 0.5, 0.9]).tolist()
        out[n] = res
        print(f"{n:10} gas {rx.model.gas:6.1f}  greedy {res['greedy'][1]:7.2f}  beam {res['beam'][1]:7.2f}  "
              f"anneal {res['anneal'][1]:7.2f}  random-best {v:7.2f}  random-mean {res['random_mean']:6.2f}",
              flush=True)
    path.write_text(json.dumps(out))


def meta(fold, features, iters, seed, relax, epsilon):
    torch.set_num_threads(1)
    test = FOLDS[fold]
    train_names = [n for n in ALL if n not in test]
    physics = features == "physics"
    tasks = load_tasks(ALL, relax, epsilon)
    t0 = time.time()
    policy, hist = train([tasks[n][0] for n in train_names], iters=iters, batch=48, physics=physics,
                         seed=seed, log=lambda s: print(s, flush=True))
    out = {"fold": fold, "features": features, "train": train_names, "test": test,
           "seconds": time.time() - t0, "history": hist, "results": {}}
    for n in ALL:
        out["results"][n] = evaluate(tasks[n][0], policy, physics, samples=32, seed=seed)
        split = "TEST " if n in test else "train"
        r = out["results"][n]
        print(f"  {split} {n:10} greedy {r['greedy'][1]:7.2f}  best-of-32 {r['best_of'][1]:7.2f}", flush=True)
    t = tag(relax, epsilon)
    (OUT / f"meta_fold{fold}_{features}_{t}_s{seed}.json").write_text(json.dumps(out))
    torch.save(policy.state_dict(), OUT / f"policy_fold{fold}_{features}_{t}_s{seed}.pt")


def single(name, iters, seed, relax, epsilon):
    torch.set_num_threads(1)
    tasks = load_tasks([name], relax, epsilon)
    policy, hist = train([tasks[name][0]], iters=iters, batch=48, seed=seed)
    r = evaluate(tasks[name][0], policy, True, samples=32, seed=seed)
    r["history"] = hist
    print(f"single {name:10} greedy {r['greedy'][1]:7.2f}  best-of-32 {r['best_of'][1]:7.2f}", flush=True)
    (OUT / f"single_{name}_{tag(relax, epsilon)}_s{seed}.json").write_text(json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["baselines", "meta", "single"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--features", choices=["physics", "geometry"], default="physics")
    ap.add_argument("--reaction", default="hcn")
    ap.add_argument("--reactions", nargs="+", default=None)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relax", action="store_true", help="add the harmonic relaxation term")
    ap.add_argument("--epsilon", type=float, default=4.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "baselines":
        baselines(args.relax, args.epsilon, args.reactions)
    elif args.stage == "meta":
        meta(args.fold, args.features, args.iters, args.seed, args.relax, args.epsilon)
    else:
        single(args.reaction, args.iters, args.seed, args.relax, args.epsilon)


if __name__ == "__main__":
    main()
