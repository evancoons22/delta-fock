"""Experiment 2 (RL): train the learned-optimiser policy with PPO.

Hybrid (default, recommended): the environment is the neural surrogate, so millions
of steps are ~free, and every `--hf-every` iterations the current policy is run
deterministically on *real Hartree-Fock* from held-out start geometries:

    uv run train_policy.py --surrogate runs/h2o_6-31g/surrogate.pt --out runs/h2o_6-31g/policy.pt

Pure RL on Hartree-Fock (each step is a real SCF + gradient; slow, for comparison
or fine-tuning with --init):

    uv run train_policy.py --oracle hf --envs 32 --iters 40 --out runs/h2o_6-31g/policy_hf.pt
"""

import argparse
import json
import time
from pathlib import Path

import torch

from chemrl import data, schnet
from chemrl.env import GeomOptEnv
from chemrl.oracle import HFOracle, SurrogateOracle
from chemrl.policy import Policy, collect, evals_to_reach, ppo_update, rollout


def mean(xs):
    return sum(xs) / max(len(xs), 1)


def hf_check(policy, hf, starts, ref_pos, args, n):
    """Deterministic policy on real Hartree-Fock from the first n test geometries."""
    env = GeomOptEnv(hf, starts[:n], ref_pos, gtol=args.gtol, max_steps=args.max_steps)
    before = hf.evaluations
    trace, _, invalid = rollout(env, policy, torch.arange(n))
    evals = [evals_to_reach(t, args.gtol) for t in trace]
    ok = [e for e in evals if e is not None]
    return {"converged": len(ok) / n, "invalid": invalid.double().mean().item(),
            "mean_evals": mean(ok), "hf_evaluations": hf.evaluations - before}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/ml/h2o_6-31g")
    p.add_argument("--oracle", choices=["surrogate", "hf"], default="surrogate")
    p.add_argument("--surrogate", default="runs/h2o_6-31g/surrogate.pt")
    p.add_argument("--init", help="policy checkpoint to continue from")
    p.add_argument("--out", default="runs/h2o_6-31g/policy.pt")
    p.add_argument("--reward", choices=["log_grad", "energy"], default="log_grad")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=32, help="environment steps per env per iteration")
    p.add_argument("--max-steps", type=int, default=15, help="episode length limit")
    p.add_argument("--gtol", type=float, default=1e-5)
    p.add_argument("--step-cost", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--hf-every", type=int, default=25, help="0 disables the HF check")
    p.add_argument("--hf-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    splits, meta = data.load(args.data)
    z = splits["train"]["z"]
    ref_pos = torch.tensor(meta["reference_pos"], dtype=torch.float64)
    hf = HFOracle(z, meta["basis"], meta["charge"]) if (args.oracle == "hf" or args.hf_every) else None
    if args.oracle == "surrogate":
        model, _ = schnet.load(args.surrogate)
        oracle = SurrogateOracle(model, z)
    else:
        oracle = hf
    env = GeomOptEnv(oracle, splits["train"]["pos"], ref_pos, n_envs=args.envs, gtol=args.gtol,
                     max_steps=args.max_steps, reward=args.reward, step_cost=args.step_cost,
                     min_ratio=meta["min_ratio"], max_ratio=meta["max_ratio"], seed=args.seed)

    policy = Policy(hidden=args.hidden)
    if args.init:
        policy.load_state_dict(torch.load(args.init, weights_only=False)["state"])
    optimiser = torch.optim.Adam(policy.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda i: 1.0 - 0.9 * i / args.iters)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out.with_suffix(".log.jsonl"), "w")
    env.reset()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        batch, stats = collect(env, policy, args.steps, args.gamma, args.lam)
        ppo_update(policy, optimiser, batch, z)
        sched.step()
        row = {"iter": it, "env_steps": it * args.envs * args.steps, "seconds": time.time() - t0,
               "return": mean(stats["return"]), "length": mean(stats["length"]),
               "converged": mean(stats["converged"]), "invalid": mean(stats["invalid"]),
               "std": policy.log_std.exp().item(), "train_oracle_evaluations": oracle.evaluations}
        line = (f"iter {it:4d}  {row['seconds']:6.0f} s  return {row['return']:6.2f}  "
                f"len {row['length']:5.2f}  converged {row['converged']:.2f}  "
                f"invalid {row['invalid']:.3f}  std {row['std']:.3f}")
        if args.hf_every and (it % args.hf_every == 0 or it == args.iters):
            row["hf"] = hf_check(policy, hf, splits["test"]["pos"], ref_pos, args, args.hf_n)
            line += (f"  | HF: converged {row['hf']['converged']:.2f}, "
                     f"{row['hf']['mean_evals']:.2f} evals")
        print(line, flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 25 == 0 or it == args.iters:
            torch.save({"state": policy.state_dict(), "hidden": args.hidden, "args": vars(args)}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
