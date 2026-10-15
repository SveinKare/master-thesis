"""Basic (mu + lambda) evolutionary loop over SAC or PPO architectures with Lamarckian inheritance.

Each generation:
  1. every individual trains for --steps-per-gen environment steps (continuing its lineage),
  2. every individual is evaluated over --eval-episodes deterministic episodes. All individuals
     in a generation get the same episode seeds, so they face the same start states,
  3. the top --survivors are kept, and children are made from them round-robin until the
     population is full again.

A child copies its parent's trained state (weights, optimizer state, step counters, and for SAC
the entropy coefficient and replay buffer), then gets one random function-preserving mutation
that keeps it within the size cap (--max-arch). --adam keep (default) carries optimizer state
over the mutation for all existing weights; --adam reset restarts it.

--algo picks the algorithm; everything algorithm-specific lives in morph/sb3_sac.py and
morph/sb3_ppo.py. PPO notes: --steps-per-gen must be a multiple of --n-steps (default 24576 =
12 rollouts of 2048); PPO's default Tanh activation does not allow `deepen` (use --activation relu).

Seeds: a random master seed is drawn from OS entropy unless --seed is given (use --seed only to
reproduce a stored run). Every training, evaluation and mutation seed is derived from the master
seed and the job's (generation, uid), and fixed before the job is sent to a worker, so results do
not depend on worker scheduling. All seeds, plus library versions, are stored in the results.
Reproducing a run exactly also needs the same --threads (1 recommended), hardware and libraries.

Parallelism: individuals are trained and evaluated in --workers separate processes (default:
one per available core, at most --pop). Individuals move between processes as checkpoint files
in results/<run>_ckpt/, written as <uid>_g<generation>.pt. Training environments are reset at
the start of each generation. Every job runs in a fresh process. SAC checkpoints hold only the
filled part of the replay buffer, and float64 observations are stored as float32.

Results go to results/evo_<algo>_<env>_<timestamp>.json/.txt/.png and are rewritten after every
generation. The plot is shown when the run ends. Checkpoints of the final population are kept.

Run from the repo root:
  python evolve.py                                    # SAC on Hopper-v5 (needs gymnasium[mujoco])
  python evolve.py --algo ppo
  python evolve.py --env Pendulum-v1 --pop 4 --survivors 2 --generations 3 --steps-per-gen 2000
  python evolve.py --algo ppo --env Pendulum-v1 --pop 4 --survivors 2 --generations 3 --steps-per-gen 4096
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import platform
import random
import secrets
import subprocess
import sys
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
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from morph import ops
from morph.sb3_sac import ADAM_MODES

ADAPTERS = {"sac": "morph.sb3_sac", "ppo": "morph.sb3_ppo"}
ACTIVATIONS = {"default": None, "relu": nn.ReLU, "tanh": nn.Tanh}

# Purposes for derive_seed; never reuse a number for a different purpose
SEED_TRAIN, SEED_EVAL, SEED_MUTATE, SEED_RUN = 1, 2, 3, 4


def adapter_for(algo: str):
    return importlib.import_module(ADAPTERS[algo])


def random_seed() -> int:
    """Fresh master seed from OS entropy."""
    return secrets.randbits(32)


def derive_seed(master: int, *keys: int) -> int:
    """Deterministic, well-separated 31-bit seed for (master, keys)."""
    ss = np.random.SeedSequence([master, *keys])
    return int(ss.generate_state(1, dtype=np.uint32)[0] >> 1)


def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("torch", "stable-baselines3", "gymnasium", "numpy", "mujoco"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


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
    p.add_argument("--algo", choices=sorted(ADAPTERS), default="sac")
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--pop", type=int, default=8)
    p.add_argument("--survivors", type=int, default=4)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--steps-per-gen", type=int, default=None,
                   help="default: 25000 (SAC), 12 * --n-steps (PPO)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--start-arch", type=int, nargs="+", default=[64, 64])
    p.add_argument("--max-arch", type=int, nargs="+", default=[256, 256],
                   help="size cap: parameter count of this fixed architecture")
    p.add_argument("--activation", choices=sorted(ACTIVATIONS), default="default",
                   help="hidden activation (default: the algorithm's SB3 default; ReLU for SAC, Tanh for PPO)")
    p.add_argument("--widen", type=int, default=32, help="units added per widen mutation")
    p.add_argument("--mode", choices=ops.MODES, default="zero", help="init of new units")
    p.add_argument("--adam", choices=ADAM_MODES, default="keep",
                   help="optimizer state across a mutation (keep: carry over for existing weights)")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="SAC only. Default: generations * steps-per-gen (i.e. never overwrites)")
    p.add_argument("--learning-starts", type=int, default=100, help="SAC only")
    p.add_argument("--n-steps", type=int, default=2048, help="PPO only: rollout length")
    p.add_argument("--seed", type=int, default=None,
                   help="master seed; only for reproducing a stored run (default: random)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel processes (default: available cores, at most --pop)")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per worker")
    args = p.parse_args()
    if not 1 <= args.survivors < args.pop:
        p.error("need 1 <= survivors < pop")
    if args.steps_per_gen is None:
        args.steps_per_gen = 25_000 if args.algo == "sac" else 12 * args.n_steps
    multiple = adapter_for(args.algo).step_multiple(args)
    if args.steps_per_gen % multiple:
        p.error(f"--steps-per-gen must be a multiple of {multiple} for {args.algo} "
                f"(e.g. {max(1, round(args.steps_per_gen / multiple)) * multiple})")
    if args.algo == "sac" and args.buffer_size is None:
        args.buffer_size = args.generations * args.steps_per_gen
    if args.workers is None:
        args.workers = min(args.pop, _default_workers())
    args.seed_was_given = args.seed is not None
    if args.seed is None:
        args.seed = random_seed()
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


class Float32Obs(gym.ObservationWrapper):
    """Cast float64 Box observations (MuJoCo) to float32. Halves replay-buffer memory; the
    networks receive float32 either way."""

    def __init__(self, env):
        super().__init__(env)
        s = env.observation_space
        self.observation_space = gym.spaces.Box(s.low.astype(np.float32), s.high.astype(np.float32),
                                                s.shape, np.float32)

    def observation(self, obs):
        return obs.astype(np.float32)


def make_env(env_id: str) -> gym.Env:
    env = gym.make(env_id)
    s = env.observation_space
    if isinstance(s, gym.spaces.Box) and s.dtype == np.float64:
        env = Float32Obs(env)
    return Monitor(env)


def make_model(args, seed: int, net_arch=None, buffer_size=None):
    """Fresh SB3 model for args.algo (older configs without "algo" are SAC)."""
    algo = getattr(args, "algo", "sac")
    adapter = adapter_for(algo)
    kwargs = adapter.model_kwargs(args)
    if buffer_size is not None and "buffer_size" in kwargs:
        kwargs["buffer_size"] = buffer_size
    policy_kwargs = {"net_arch": list(net_arch or args.start_arch)}
    act = ACTIVATIONS[getattr(args, "activation", "default")]
    if act is not None:
        policy_kwargs["activation_fn"] = act
    env = DummyVecEnv([lambda: make_env(args.env)])
    return adapter.ALGO("MlpPolicy", env, seed=seed, device=args.device,
                        policy_kwargs=policy_kwargs, verbose=0, **kwargs)


# ----------------------------------------------------------------------------- mutations

def size_caps(args) -> dict:
    ref = make_model(args, seed=args.seed, net_arch=args.max_arch, buffer_size=1)  # counts only
    caps = adapter_for(args.algo).net_params(ref)
    ref.env.close()
    return caps


def pick_mutation(adapter, model, caps: dict, args, rng: random.Random):
    """Uniform over (network, op type), then over positions; first one under the cap wins."""
    groups = defaultdict(list)
    for m in adapter.valid_mutations(model, widen_amount=args.widen, mode=args.mode):
        groups[(m.net, m.op)].append(m)
    keys = list(groups)
    rng.shuffle(keys)
    for k in keys:
        cands = groups[k]
        rng.shuffle(cands)
        for m in cands:
            if adapter.params_after(model, m, args.mode) <= caps[m.net]:
                return m
    return None


# ----------------------------------------------------------------------------- worker

def _init_worker(threads: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (GPU only)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def evaluate(model, eval_env, seed: int, n_episodes: int) -> tuple[float, float]:
    eval_env.seed(seed)  # applied at the first reset; later resets follow deterministically
    rewards, _ = evaluate_policy(model, eval_env, n_eval_episodes=n_episodes,
                                 deterministic=True, return_episode_rewards=True)
    return float(np.mean(rewards)), float(np.std(rewards))


def run_job(job: dict, cfg: dict) -> dict:
    """Build/restore one individual, optionally mutate it, train, evaluate, checkpoint."""
    args = argparse.Namespace(**cfg)
    adapter = adapter_for(args.algo)
    t0 = time.time()
    seeds = {"train_seed": derive_seed(args.seed, SEED_TRAIN, job["gen"], job["uid"]),
             "eval_seed": derive_seed(args.seed, SEED_EVAL, job["gen"]),  # shared within a generation
             "mutation_seed": None}
    model = make_model(args, seed=seeds["train_seed"])
    mutation = None
    if job["src"] is not None:
        state = torch.load(job["src"], map_location=args.device, weights_only=False)
        adapter.restore(model, state)
        del state  # free the loaded copy before training
        if job["mutate"]:
            seeds["mutation_seed"] = derive_seed(args.seed, SEED_MUTATE, job["uid"])
            rng = random.Random(seeds["mutation_seed"])
            m = pick_mutation(adapter, model, job["caps"], args, rng)
            if m is not None:
                adapter.apply_mutation(model, m, seed=rng.randrange(2**31), mode=args.mode, adam=args.adam)
                mutation = asdict(m)

    model.learn(args.steps_per_gen, reset_num_timesteps=False)

    eval_env = DummyVecEnv([lambda: make_env(args.env)])
    fitness, fitness_std = evaluate(model, eval_env, seed=seeds["eval_seed"],
                                    n_episodes=args.eval_episodes)
    eval_env.close()

    torch.save(adapter.snapshot(model), job["dst"])
    info = {"fitness": fitness, "fitness_std": fitness_std, "num_timesteps": model.num_timesteps,
            "mutation": mutation, **seeds, "seconds": time.time() - t0, **adapter.arch_summary(model)}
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
             f"seed:       {record['config']['seed']} (master; all other seeds derive from it)",
             f"versions:   {json.dumps(record['versions'])}",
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
    ax.set_title(f"{record['config']['env']}: {record['config']['algo'].upper()} + morphism evolution")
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
    base = out / f"evo_{args.algo}_{args.env}_{stamp}"
    ckpt_dir = Path(f"{base}_ckpt")
    ckpt_dir.mkdir()

    caps = size_caps(args)
    record = {"config": cfg, "git_commit": git_commit(), "started": stamp, "versions": library_versions(),
              "size_caps": caps, "checkpoints": str(ckpt_dir), "generations": []}
    print(f"{args.algo.upper()} on {args.env}: pop {args.pop}, {args.generations} generations x "
          f"{args.steps_per_gen} steps, {args.workers} worker processes, adam={args.adam}, "
          f"master seed {args.seed}{' (given)' if args.seed_was_given else ' (random)'}", flush=True)
    if args.threads != 1:
        print("WARNING: --threads > 1 can make CPU results non-reproducible", flush=True)

    pop = [Individual(uid, None) for uid in range(args.pop)]
    next_uid = args.pop
    t_start = time.time()
    total_jobs = args.generations * args.pop

    # max_tasks_per_child=1: a fresh process per job, so no memory carries over between jobs
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(args.threads,),
                             max_tasks_per_child=1) as pool:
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
            b = g["individuals"][0]
            print(f"gen {gen + 1:3d}/{args.generations}  mean {g['mean']:9.1f} ± {g['std']:7.1f}  "
                  f"best {g['best']:9.1f}  ({_fmt(g['seconds'])})  "
                  f"best arch: actor [{b['actor']}] critic [{b['critic']}]", flush=True)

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
