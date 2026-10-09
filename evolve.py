"""Basic (mu + lambda) evolutionary loop over SAC architectures with Lamarckian inheritance.

Each generation:
  1. every individual trains for --steps-per-gen environment steps (continuing its lineage),
  2. every individual is evaluated over --eval-episodes deterministic episodes. All individuals
     in a generation get the same episode seeds, so they face the same start states,
  3. the top --survivors are kept, and children are made from them round-robin until the
     population is full again.

A child copies its parent's weights, entropy coefficient, replay buffer and step counters,
then gets one random function-preserving mutation that keeps it within the size cap
(--max-arch). Adam state is copied, except that a mutation resets it (as in morph.sb3_sac).

Parallelism: individuals are trained and evaluated in --workers separate processes (default:
one per available core, at most --pop). Individuals move between processes as checkpoint files
in results/<run>_ckpt/, written as <uid>_g<generation>.pt. Training environments are reset at
the start of each generation.

Results go to results/evo_<env>_<timestamp>.json/.txt/.png and are rewritten after every
generation. The plot is shown when the run ends. Checkpoints of the final population are kept.

Run from the repo root:
  python evolve.py                         # Hopper-v5 (needs gymnasium[mujoco])
  python evolve.py --env Pendulum-v1 --pop 4 --survivors 2 --generations 3 --steps-per-gen 2000
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from morph import ops
from morph.sb3_sac import ACTOR, Mutation, apply_mutation, arch_summary, replay_history, valid_mutations


@dataclass
class Individual:
    uid: int
    parent: int | None
    src: str | None = None      # checkpoint to start this generation from (None = fresh model)
    mutate: bool = False        # apply one mutation after loading src (new children only)
    ckpt: str | None = None     # checkpoint written at the end of the latest generation
    fitness: float = float("nan")
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- setup

def _default_workers() -> int:
    try:
        return len(os.sched_getaffinity(0))  # respects cluster CPU allocations on Linux
    except AttributeError:
        return os.cpu_count() or 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--pop", type=int, default=8)
    p.add_argument("--survivors", type=int, default=4)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--steps-per-gen", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--start-arch", type=int, nargs="+", default=[64, 64])
    p.add_argument("--max-arch", type=int, nargs="+", default=[256, 256],
                   help="size cap: parameter count of this fixed architecture")
    p.add_argument("--widen", type=int, default=32, help="units added per widen mutation")
    p.add_argument("--mode", choices=ops.MODES, default="zero", help="init of new units")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="default: generations * steps-per-gen (i.e. never overwrites)")
    p.add_argument("--learning-starts", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel processes (default: available cores, at most --pop)")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per worker")
    args = p.parse_args()
    if not 1 <= args.survivors < args.pop:
        p.error("need 1 <= survivors < pop")
    if args.buffer_size is None:
        args.buffer_size = args.generations * args.steps_per_gen
    if args.workers is None:
        args.workers = min(args.pop, _default_workers())
    return args


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def make_model(args, seed: int, net_arch=None, buffer_size=None) -> SAC:
    return SAC("MlpPolicy", args.env, seed=seed,
               buffer_size=buffer_size or args.buffer_size,
               learning_starts=args.learning_starts, device=args.device,
               policy_kwargs=dict(net_arch=list(net_arch or args.start_arch)), verbose=0)


# ----------------------------------------------------------------------------- size cap

def _actor_params(seq, heads) -> int:
    return ops.n_params(seq) + sum(ops.n_params(h) for h in heads)


def _critic_params(qnet, n_critics: int) -> int:
    return ops.n_params(qnet) * n_critics


def model_params(model: SAC) -> dict:
    a = model.actor
    return {"actor": _actor_params(a.latent_pi, (a.mu, a.log_std)),
            "critic": _critic_params(model.critic.q_networks[0], len(model.critic.q_networks))}


def size_caps(args) -> dict:
    ref = make_model(args, seed=0, net_arch=args.max_arch, buffer_size=1)
    caps = model_params(ref)
    ref.env.close()
    return caps


def params_after(model: SAC, m: Mutation, mode: str) -> int:
    """Parameter count of m.net if m were applied (computed on throwaway copies)."""
    g = torch.Generator().manual_seed(0)
    if m.net == ACTOR:
        seq = copy.deepcopy(model.actor.latent_pi)
        heads = (copy.deepcopy(model.actor.mu), copy.deepcopy(model.actor.log_std))
        ops.apply(seq, m.op, m.pos, m.amount, heads=heads, mode=mode, generator=g)
        return _actor_params(seq, heads)
    seq = copy.deepcopy(model.critic.q_networks[0])
    ops.apply(seq, m.op, m.pos, m.amount, mode=mode, generator=g)
    return _critic_params(seq, len(model.critic.q_networks))


def pick_mutation(model: SAC, caps: dict, args, rng: random.Random) -> Mutation | None:
    """Uniform over (network, op type), then over positions; first one under the cap wins."""
    groups = defaultdict(list)
    for m in valid_mutations(model, widen_amount=args.widen, mode=args.mode):
        groups[(m.net, m.op)].append(m)
    keys = list(groups)
    rng.shuffle(keys)
    for k in keys:
        cands = groups[k]
        rng.shuffle(cands)
        for m in cands:
            if params_after(model, m, args.mode) <= caps[m.net]:
                return m
    return None


# ----------------------------------------------------------------------------- checkpoints

def snapshot(model: SAC) -> dict:
    has_ent = getattr(model, "log_ent_coef", None) is not None
    return {
        "history": list(getattr(model, "morph_history", [])),
        "policy": model.policy.state_dict(),
        "actor_opt": model.actor.optimizer.state_dict(),
        "critic_opt": model.critic.optimizer.state_dict(),
        "log_ent_coef": model.log_ent_coef.detach().clone() if has_ent else None,
        "ent_opt": model.ent_coef_optimizer.state_dict() if has_ent else None,
        "replay_buffer": model.replay_buffer,
        "num_timesteps": model.num_timesteps,
        "n_updates": model._n_updates,
    }


def restore(model: SAC, s: dict) -> None:
    replay_history(model, s["history"])            # same architecture (rebuilds optimizers)
    model.policy.load_state_dict(s["policy"])      # actor, critic, critic_target
    model.actor.optimizer.load_state_dict(s["actor_opt"])
    model.critic.optimizer.load_state_dict(s["critic_opt"])
    if s["log_ent_coef"] is not None:
        with torch.no_grad():
            model.log_ent_coef.copy_(s["log_ent_coef"])
        model.ent_coef_optimizer.load_state_dict(s["ent_opt"])
    model.replay_buffer = s["replay_buffer"]
    model.num_timesteps = s["num_timesteps"]
    model._n_updates = s["n_updates"]


# ----------------------------------------------------------------------------- worker

def _init_worker(threads: int) -> None:
    torch.set_num_threads(threads)


def evaluate(model: SAC, eval_env, seed: int, n_episodes: int) -> tuple[float, float]:
    eval_env.seed(seed)  # applied at the first reset; later resets follow deterministically
    rewards, _ = evaluate_policy(model, eval_env, n_eval_episodes=n_episodes,
                                 deterministic=True, return_episode_rewards=True)
    return float(np.mean(rewards)), float(np.std(rewards))


def run_job(job: dict, cfg: dict) -> dict:
    """Build/restore one individual, optionally mutate it, train, evaluate, checkpoint."""
    args = argparse.Namespace(**cfg)
    t0 = time.time()
    model = make_model(args, seed=args.seed * 1_000_000 + job["gen"] * 10_000 + job["uid"])
    mutation = None
    if job["src"] is not None:
        restore(model, torch.load(job["src"], map_location=args.device, weights_only=False))
        if job["mutate"]:
            rng = random.Random(args.seed * 1_000_003 + job["uid"])
            m = pick_mutation(model, job["caps"], args, rng)
            if m is not None:
                apply_mutation(model, m, seed=rng.randrange(2**31), mode=args.mode)
                mutation = asdict(m)

    model.learn(args.steps_per_gen, reset_num_timesteps=False)

    eval_env = DummyVecEnv([lambda: Monitor(gym.make(args.env))])
    fitness, fitness_std = evaluate(model, eval_env, seed=args.seed * 1000 + job["gen"],
                                    n_episodes=args.eval_episodes)
    eval_env.close()

    torch.save(snapshot(model), job["dst"])
    info = {"fitness": fitness, "fitness_std": fitness_std, "num_timesteps": model.num_timesteps,
            "mutation": mutation, "seconds": time.time() - t0,
            **model_params(model), **arch_summary(model)}
    model.env.close()
    return info


# ----------------------------------------------------------------------------- output

def _fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def save(record: dict, base: Path) -> None:
    Path(f"{base}.json").write_text(json.dumps(record, indent=2))
    lines = [f"git commit: {record['git_commit']}",
             f"started:    {record['started']}",
             f"config:     {json.dumps(record['config'])}",
             f"size caps:  {record['size_caps']}", ""]
    for g in record["generations"]:
        b = g["individuals"][0]
        lines.append(f"gen {g['generation']:3d}  steps {g['lineage_steps']:>8d}  "
                     f"mean {g['mean']:9.1f} ± {g['std']:7.1f}  best {g['best']:9.1f}  "
                     f"({g['seconds']:.0f}s)  best arch: actor [{b['actor']}] critic [{b['critic']}]")
    Path(f"{base}.txt").write_text("\n".join(lines) + "\n")


def plot(record: dict, base: Path) -> None:
    gens = [g["generation"] for g in record["generations"]]
    mean = np.array([g["mean"] for g in record["generations"]])
    std = np.array([g["std"] for g in record["generations"]])
    best = np.array([g["best"] for g in record["generations"]])
    n = record["config"]["eval_episodes"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, mean, marker="o", label="population mean")
    ax.fill_between(gens, mean - std, mean + std, alpha=0.25, label="±1 std across individuals")
    # Upward-biased: the best of a noisy evaluation is selected
    ax.plot(gens, best, marker="s", linestyle="--", label="best individual")
    ax.set_xlabel("generation")
    ax.set_ylabel(f"return (mean of {n} eval episodes)")
    ax.set_title(f"{record['config']['env']}: SAC + morphism evolution")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{base}.png", dpi=150)
    plt.show()


# ----------------------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    cfg = vars(args)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("results")
    out.mkdir(exist_ok=True)
    base = out / f"evo_{args.env}_{stamp}"
    ckpt_dir = Path(f"{base}_ckpt")
    ckpt_dir.mkdir()

    caps = size_caps(args)
    record = {"config": cfg, "git_commit": git_commit(), "started": stamp,
              "size_caps": caps, "checkpoints": str(ckpt_dir), "generations": []}
    print(f"{args.env}: pop {args.pop}, {args.generations} generations x {args.steps_per_gen} steps, "
          f"{args.workers} worker processes", flush=True)

    pop = [Individual(uid, None) for uid in range(args.pop)]
    next_uid = args.pop
    t_start = time.time()
    total_jobs = args.generations * args.pop

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(args.threads,)) as pool:
        for gen in range(args.generations):
            t0 = time.time()
            futures = {}
            for ind in pop:
                job = {"uid": ind.uid, "gen": gen, "src": ind.src, "mutate": ind.mutate, "caps": caps,
                       "dst": str(ckpt_dir / f"{ind.uid}_g{gen}.pt")}
                futures[pool.submit(run_job, job, cfg)] = ind

            for k, fut in enumerate(as_completed(futures), 1):
                ind = futures[fut]
                ind.info = fut.result()
                ind.fitness = ind.info["fitness"]
                ind.ckpt = str(ckpt_dir / f"{ind.uid}_g{gen}.pt")
                done = gen * args.pop + k
                elapsed = time.time() - t_start
                eta = elapsed / done * (total_jobs - done)
                print(f"  gen {gen + 1}/{args.generations}  individual {k}/{args.pop} done "
                      f"(uid {ind.uid})  return {ind.fitness:8.1f}  "
                      f"elapsed {_fmt(elapsed)}  ETA {_fmt(eta)}", flush=True)

            for f in ckpt_dir.glob(f"*_g{gen - 1}.pt"):  # no longer needed by anyone
                f.unlink()

            pop.sort(key=lambda i: i.fitness, reverse=True)
            fits = np.array([i.fitness for i in pop])
            record["generations"].append({
                "generation": gen + 1,
                "lineage_steps": (gen + 1) * args.steps_per_gen,
                "mean": float(fits.mean()), "std": float(fits.std()),
                "median": float(np.median(fits)), "best": float(fits.max()),
                "seconds": time.time() - t0,
                "individuals": [{"uid": i.uid, "parent": i.parent, **i.info} for i in pop],
            })
            save(record, base)
            g = record["generations"][-1]
            print(f"gen {gen + 1:3d}/{args.generations}  mean {g['mean']:9.1f} ± {g['std']:7.1f}  "
                  f"best {g['best']:9.1f}  ({_fmt(g['seconds'])})  "
                  f"best arch: actor [{g['individuals'][0]['actor']}]", flush=True)

            if gen == args.generations - 1:
                break
            survivors = pop[:args.survivors]
            for dead in pop[args.survivors:]:
                Path(dead.ckpt).unlink()
            for s in survivors:
                s.src, s.mutate = s.ckpt, False
            children = []
            for k in range(args.pop - args.survivors):
                parent = survivors[k % len(survivors)]
                children.append(Individual(next_uid, parent.uid, src=parent.ckpt, mutate=True))
                next_uid += 1
            pop = survivors + children

    print(f"Results: {base}.json / .txt / .png  (final checkpoints in {ckpt_dir})")
    plot(record, base)


if __name__ == "__main__":
    main()
