"""(mu + lambda) evolutionary loop over SAC or PPO architectures with Lamarckian inheritance.

Each individual is a group of --replicas fully separate agents ("replicas") that share one
architecture and mutation sequence but train with their own seeds and keep their own weights.
Each generation:
  1. every replica trains for --steps-per-gen environment steps (continuing its own lineage),
  2. every replica is evaluated over --eval-episodes deterministic episodes. All replicas of all
     individuals in a generation get the same episode seeds, so they face the same start states,
  3. fitness of an individual = --fitness-agg (IQM or mean) over its replicas of each replica's
     mean of its last --fitness-window evaluations,
  4. selection (--selection, see selection.py): the top --survivors are kept, and pop - survivors
     children are made from parents chosen by the selection method (default: fitness-proportional,
     drawn from the whole population with replacement). Each generation's survivors, parents and
     selection probabilities are stored in the results; the selection RNG is seeded from the
     master seed and the generation.

A child's replica r copies the trained state of its parent's replica r (weights, optimizer state,
step counters, evaluation history, and for SAC the entropy coefficient and replay buffer). The
child then gets one random function-preserving mutation within the size cap (--max-arch). The
mutation choice is identical for all replicas (it depends only on the shared architecture and a
seed per individual); the random weights of new units differ per replica. --adam keep (default)
carries optimizer state over the mutation for all existing weights; --adam reset restarts it.
Inherited evaluation history means a child's first fitness still averages in its parent's last
evaluation(s) when --fitness-window > 1.

IQM drops floor(k/4) replicas at each end, so with fewer than 4 replicas it equals the mean.

--algo picks the algorithm; everything algorithm-specific lives in morph/sb3_sac.py and
morph/sb3_ppo.py. All other hyperparameters are SB3's defaults.

Normalisation: observations and rewards are normalised separately, both on by default
(--no-norm-obs / --no-norm-reward turn them off). Either uses SB3's VecNormalize at its defaults
(running statistics computed online from the agent's own experience; clip 10; reward scaling by
the running std of the discounted return with gamma 0.99, the default gamma of both algorithms).
The statistics in use are part of each replica's state (saved, restored and inherited). Evaluation
uses frozen observation statistics (if observations are normalised) and reports raw returns.
Configs from before this split have a single "normalize" flag; it is read as both settings.

PPO notes: --steps-per-gen must be a multiple of --n-steps (default 24576 = 12 rollouts of 2048);
PPO's default Tanh activation does not allow `deepen` (use --activation relu).

Seeds: a random master seed is drawn from OS entropy unless --seed is given (use --seed only to
reproduce a stored run). Every training, evaluation and mutation seed is derived from the master
seed and the job's (generation, uid, replica), and fixed before the job is sent to a worker, so
results do not depend on worker scheduling. All seeds, plus library versions, are stored in the
results. Reproducing a run exactly also needs the same --threads (1 recommended), hardware and
libraries.

Parallelism: replicas are trained and evaluated in --workers separate processes (default: one per
available core, at most pop * replicas). Replicas move between processes as checkpoint files in
<out-dir>/<run>_ckpt/, written as <uid>_r<replica>_g<generation>.pt. Training environments are
reset at the start of each generation. Every job runs in a fresh process. SAC checkpoints hold
only the filled part of the replay buffer, and float64 observations are stored as float32.

Results go to <out-dir>/evo_<algo>_<env>_<timestamp>.json/.txt/.png and are rewritten after every
generation. The plot is saved at the end and only shown with --show. Checkpoints of the final
population are kept.

Run from the repo root:
  python evolve.py                                    # SAC on Hopper-v5 (needs gymnasium[mujoco])
  python evolve.py --algo ppo --env Ant-v5 --replicas 3
  python evolve.py --env Pendulum-v1 --pop 4 --survivors 2 --generations 3 --steps-per-gen 2000 --replicas 2
"""
from __future__ import annotations

import argparse
import copy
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
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

import selection
from morph import ops
from morph.sb3_sac import ADAM_MODES

ADAPTERS = {"sac": "morph.sb3_sac", "ppo": "morph.sb3_ppo"}
ACTIVATIONS = {"default": None, "relu": nn.ReLU, "tanh": nn.Tanh}
FITNESS_AGGS = ("iqm", "mean")

# Purposes for derive_seed; never reuse a number for a different purpose
# (replay_schedule.py uses 5 for bootstrap seeds)
SEED_TRAIN, SEED_EVAL, SEED_MUTATE, SEED_RUN, SEED_MUTATE_INIT, SEED_SELECT = 1, 2, 3, 4, 6, 7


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


def aggregate(values, how: str) -> float:
    """Mean, or IQM (drops floor(n/4) values at each end, as rliable does)."""
    x = np.sort(np.asarray(values, dtype=float))
    if how == "mean":
        return float(x.mean())
    k = int(0.25 * len(x))
    return float(x[k:len(x) - k].mean())


@dataclass
class Individual:
    uid: int
    parent: int | None
    k: int                                    # number of replicas
    mutate: bool = False                      # apply one mutation after loading src (new children only)
    src: list = field(default_factory=list)   # per replica: checkpoint to start from (None = fresh)
    ckpt: list = field(default_factory=list)  # per replica: checkpoint written this generation
    hist: list = field(default_factory=list)  # per replica: evaluation returns of its lineage
    fitness: float = float("nan")
    rinfo: list = field(default_factory=list)  # per replica: info returned by the worker

    def __post_init__(self):
        self.src = self.src or [None] * self.k
        self.ckpt = self.ckpt or [None] * self.k
        self.hist = self.hist or [[] for _ in range(self.k)]
        self.rinfo = self.rinfo or [None] * self.k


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
    p.add_argument("--survivors", type=int, default=4,
                   help="individuals kept each generation (the best ones; all methods are elitist)")
    p.add_argument("--selection", choices=sorted(selection.METHODS), default="proportional",
                   help="how parents of the new children are chosen (see selection.py)")
    p.add_argument("--tournament-size", type=int, default=3, help="for --selection tournament")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--steps-per-gen", type=int, default=None,
                   help="default: 25000 (SAC), 12 * --n-steps (PPO)")
    p.add_argument("--replicas", type=int, default=3,
                   help="separate agents per individual (same architecture, own seeds and weights)")
    p.add_argument("--fitness-window", type=int, default=2,
                   help="per replica: mean of its lineage's last W evaluations")
    p.add_argument("--fitness-agg", choices=FITNESS_AGGS, default="iqm",
                   help="aggregation over replicas (IQM equals mean for fewer than 4 replicas)")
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
    p.add_argument("--norm-obs", action=argparse.BooleanOptionalAction, default=True,
                   help="normalise observations with running statistics (VecNormalize)")
    p.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=True,
                   help="scale rewards by the running std of the discounted return (VecNormalize)")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="SAC only. Default: generations * steps-per-gen (i.e. never overwrites)")
    p.add_argument("--learning-starts", type=int, default=100, help="SAC only")
    p.add_argument("--n-steps", type=int, default=2048, help="PPO only: rollout length")
    p.add_argument("--seed", type=int, default=None,
                   help="master seed; only for reproducing a stored run (default: random)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="results",
                   help="directory for results and checkpoints (created if missing)")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel processes (default: available cores, at most pop * replicas)")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per worker")
    p.add_argument("--show", action="store_true", help="show the plot at the end (it is always saved)")
    args = p.parse_args()
    if not 1 <= args.survivors < args.pop:
        p.error("need 1 <= survivors < pop")
    if args.replicas < 1 or args.fitness_window < 1 or args.tournament_size < 1:
        p.error("--replicas, --fitness-window and --tournament-size must be >= 1")
    if args.steps_per_gen is None:
        args.steps_per_gen = 25_000 if args.algo == "sac" else 12 * args.n_steps
    multiple = adapter_for(args.algo).step_multiple(args)
    if args.steps_per_gen % multiple:
        p.error(f"--steps-per-gen must be a multiple of {multiple} for {args.algo} "
                f"(e.g. {max(1, round(args.steps_per_gen / multiple)) * multiple})")
    if args.algo == "sac" and args.buffer_size is None:
        args.buffer_size = args.generations * args.steps_per_gen
    if args.workers is None:
        args.workers = min(args.pop * args.replicas, _default_workers())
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


def make_model(args, seed: int, net_arch=None, buffer_size=None, baseline_arch: bool = False):
    """Fresh SB3 model for args.algo with SB3's default hyperparameters (older configs without
    "algo"/normalisation settings are SAC without normalisation).

    net_arch: hidden layers (default args.start_arch). baseline_arch=True instead uses SB3's own
    default network for the algorithm."""
    algo = getattr(args, "algo", "sac")
    adapter = adapter_for(algo)
    kwargs = adapter.model_kwargs(args)
    if buffer_size is not None and "buffer_size" in kwargs:
        kwargs["buffer_size"] = buffer_size
    policy_kwargs = {} if baseline_arch else {"net_arch": list(net_arch or args.start_arch)}
    act = ACTIVATIONS[getattr(args, "activation", "default")]
    if act is not None:
        policy_kwargs["activation_fn"] = act
    env = DummyVecEnv([lambda: make_env(args.env)])
    norm_obs, norm_reward = norm_flags(args)
    if norm_obs or norm_reward:  # SB3 defaults otherwise (gamma 0.99 = both algorithms' default gamma)
        env = VecNormalize(env, norm_obs=norm_obs, norm_reward=norm_reward)
    return adapter.ALGO("MlpPolicy", env, seed=seed, device=args.device,
                        policy_kwargs=policy_kwargs, verbose=0, **kwargs)


# ----------------------------------------------------------------------------- normalisation

def norm_flags(cfg) -> tuple[bool, bool]:
    """(normalise observations, normalise rewards) from a config dict or Namespace. Configs from
    before the split have one "normalize" flag for both; configs without either: no normalisation."""
    get = cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    both = bool(get("normalize", False))
    return bool(get("norm_obs", both)), bool(get("norm_reward", both))


def _rms_state(rms) -> dict:
    return {"mean": np.array(rms.mean, copy=True), "var": np.array(rms.var, copy=True), "count": float(rms.count)}


def _load_rms(rms, s: dict) -> None:
    rms.mean, rms.var, rms.count = np.array(s["mean"], copy=True), np.array(s["var"], copy=True), s["count"]


def norm_state(model) -> dict | None:
    """VecNormalize running statistics (part of an individual's state), or None if not normalised."""
    vn = model.get_vec_normalize_env()
    if vn is None:
        return None
    return {"obs_rms": _rms_state(vn.obs_rms) if vn.norm_obs else None,
            "ret_rms": _rms_state(vn.ret_rms) if vn.norm_reward else None}


def load_norm_state(model, s: dict | None) -> None:
    vn = model.get_vec_normalize_env()
    if (vn is None) != (s is None):
        raise RuntimeError("checkpoint and model disagree on observation/reward normalisation")
    if vn is None:
        return
    for key, on in (("obs_rms", vn.norm_obs), ("ret_rms", vn.norm_reward)):
        if (s.get(key) is not None) != on:
            raise RuntimeError(f"checkpoint and model disagree on normalisation ({key})")
        if on:
            _load_rms(getattr(vn, key), s[key])


def make_eval_env(args, model):
    """Evaluation env. With observation normalisation: frozen statistics. Rewards are never
    normalised here (Monitor inside reports raw returns either way). Call sync_eval_env before each use."""
    env = DummyVecEnv([lambda: make_env(args.env)])
    vn = model.get_vec_normalize_env()
    if vn is not None and vn.norm_obs:
        env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False)
        sync_eval_env(env, model)
    return env


def sync_eval_env(eval_env, model) -> None:
    vn = model.get_vec_normalize_env()
    if vn is not None and vn.norm_obs and isinstance(eval_env, VecNormalize):
        eval_env.obs_rms = copy.deepcopy(vn.obs_rms)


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
    """Build/restore one replica, optionally mutate it, train, evaluate, checkpoint."""
    args = argparse.Namespace(**cfg)
    adapter = adapter_for(args.algo)
    t0 = time.time()
    uid, r, gen = job["uid"], job["replica"], job["gen"]
    seeds = {"train_seed": derive_seed(args.seed, SEED_TRAIN, gen, uid, r),
             "eval_seed": derive_seed(args.seed, SEED_EVAL, gen),  # shared within a generation
             "mutation_seed": None, "init_seed": None}
    model = make_model(args, seed=seeds["train_seed"])
    mutation = None
    if job["src"] is not None:
        state = torch.load(job["src"], map_location=args.device, weights_only=False)
        adapter.restore(model, state)
        load_norm_state(model, state.get("vecnorm"))
        del state  # free the loaded copy before training
        if job["mutate"]:
            # the choice depends only on the shared architecture and a per-individual seed, so all
            # replicas get the same mutation; new units' random weights differ per replica
            seeds["mutation_seed"] = derive_seed(args.seed, SEED_MUTATE, uid)
            seeds["init_seed"] = derive_seed(args.seed, SEED_MUTATE_INIT, uid, r)
            m = pick_mutation(adapter, model, job["caps"], args, random.Random(seeds["mutation_seed"]))
            if m is not None:
                adapter.apply_mutation(model, m, seed=seeds["init_seed"], mode=args.mode, adam=args.adam)
                mutation = asdict(m)

    model.learn(args.steps_per_gen, reset_num_timesteps=False)

    eval_env = make_eval_env(args, model)
    ret, ret_std = evaluate(model, eval_env, seed=seeds["eval_seed"], n_episodes=args.eval_episodes)
    eval_env.close()

    torch.save({**adapter.snapshot(model), "vecnorm": norm_state(model)}, job["dst"])
    info = {"replica": r, "return": ret, "return_std": ret_std, "num_timesteps": model.num_timesteps,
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


def plot(record: dict, base: Path, show: bool = False) -> None:
    gens = [g["generation"] for g in record["generations"]]
    mean = np.array([g["mean"] for g in record["generations"]])
    std = np.array([g["std"] for g in record["generations"]])
    best = np.array([g["best"] for g in record["generations"]])
    cfg = record["config"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, mean, marker="o", label="population mean")
    ax.fill_between(gens, mean - std, mean + std, alpha=0.25, label="±1 std across individuals")
    # Upward-biased: the best of a noisy evaluation is selected
    ax.plot(gens, best, marker="s", linestyle="--", label="best individual")
    ax.set_xlabel("generation")
    ax.set_ylabel(f"fitness ({cfg['fitness_agg']} over {cfg['replicas']} replicas)")
    ax.set_title(f"{cfg['env']}: {cfg['algo'].upper()} + morphism evolution")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{base}.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def _check_replicas_agree(ind: Individual) -> None:
    """All replicas of an individual must share architecture and mutation."""
    archs = {(ri["actor"], ri["critic"]) for ri in ind.rinfo}
    muts = {json.dumps(ri["mutation"], sort_keys=True) for ri in ind.rinfo}
    if len(archs) != 1 or len(muts) != 1:
        raise RuntimeError(f"replicas of individual {ind.uid} diverged: {archs} {muts}")


def _individual_record(ind: Individual, args) -> dict:
    r0 = ind.rinfo[0]
    windows = [float(np.mean(h[-args.fitness_window:])) for h in ind.hist]
    replicas = [{"replica": ri["replica"], "return": ri["return"], "return_std": ri["return_std"],
                 "window_fitness": w, "eval_history": list(h), "num_timesteps": ri["num_timesteps"],
                 "train_seed": ri["train_seed"], "eval_seed": ri["eval_seed"],
                 "mutation_seed": ri["mutation_seed"], "init_seed": ri["init_seed"],
                 "seconds": ri["seconds"]}
                for ri, w, h in zip(ind.rinfo, windows, ind.hist)]
    # top-level architecture/history fields as before (replica 0), so replay_schedule.py works
    return {"uid": ind.uid, "parent": ind.parent, "fitness": ind.fitness, "mutation": r0["mutation"],
            "actor": r0["actor"], "critic": r0["critic"], "n_params_actor": r0["n_params_actor"],
            "n_params_critic": r0["n_params_critic"], "history": r0["history"], "replicas": replicas}


def main() -> None:
    args = parse_args()
    cfg = vars(args)
    k = args.replicas

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"evo_{args.algo}_{args.env}_{stamp}"
    ckpt_dir = Path(f"{base}_ckpt")
    ckpt_dir.mkdir()

    caps = size_caps(args)
    record = {"config": cfg, "git_commit": git_commit(), "started": stamp, "versions": library_versions(),
              "size_caps": caps, "checkpoints": str(ckpt_dir), "generations": []}
    print(f"{args.algo.upper()} on {args.env}: pop {args.pop} x {k} replicas, {args.generations} generations x "
          f"{args.steps_per_gen} steps, fitness = {args.fitness_agg} over replicas of mean of last "
          f"{args.fitness_window} evals, {args.workers} worker processes, adam={args.adam}, "
          f"master seed {args.seed}{' (given)' if args.seed_was_given else ' (random)'}", flush=True)
    print(f"SB3 default hyperparameters; norm_obs={args.norm_obs}, norm_reward={args.norm_reward}, activation={args.activation}"
          + (f", n_steps={args.n_steps}" if args.algo == "ppo" else
             f", learning_starts={args.learning_starts}, buffer_size={args.buffer_size}"), flush=True)
    if args.threads != 1:
        print("WARNING: --threads > 1 can make CPU results non-reproducible", flush=True)

    pop = [Individual(uid, None, k) for uid in range(args.pop)]
    next_uid = args.pop
    t_start = time.time()
    total_jobs = args.generations * args.pop * k

    # max_tasks_per_child=1: a fresh process per job, so no memory carries over between jobs
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(args.threads,),
                             max_tasks_per_child=1) as pool:
        for gen in range(args.generations):
            t0 = time.time()
            futures = {}
            for ind in pop:
                for r in range(k):
                    dst = str(ckpt_dir / f"{ind.uid}_r{r}_g{gen}.pt")
                    job = {"uid": ind.uid, "replica": r, "gen": gen, "src": ind.src[r],
                           "mutate": ind.mutate, "caps": caps, "dst": dst}
                    futures[pool.submit(run_job, job, cfg)] = (ind, r, dst)

            for n_done, fut in enumerate(as_completed(futures), 1):
                ind, r, dst = futures[fut]
                ind.rinfo[r] = fut.result()
                ind.ckpt[r] = dst
                done = gen * args.pop * k + n_done
                elapsed = time.time() - t_start
                print(f"  gen {gen + 1}/{args.generations}  job {n_done}/{args.pop * k} done "
                      f"(uid {ind.uid} replica {r})  return {ind.rinfo[r]['return']:8.1f}  "
                      f"elapsed {_fmt(elapsed)}  ETA {_fmt(elapsed / done * (total_jobs - done))}", flush=True)

            for f in ckpt_dir.glob(f"*_g{gen - 1}.pt"):  # no longer needed by anyone
                f.unlink()

            for ind in pop:
                _check_replicas_agree(ind)
                for r in range(k):
                    ind.hist[r].append(ind.rinfo[r]["return"])
                windows = [np.mean(h[-args.fitness_window:]) for h in ind.hist]
                ind.fitness = aggregate(windows, args.fitness_agg)

            pop.sort(key=lambda i: i.fitness, reverse=True)
            fits = np.array([i.fitness for i in pop])
            record["generations"].append({
                "generation": gen + 1,
                "lineage_steps": (gen + 1) * args.steps_per_gen,
                "mean": float(fits.mean()), "std": float(fits.std()),
                "median": float(np.median(fits)), "best": float(fits.max()),
                "seconds": time.time() - t0,
                "individuals": [_individual_record(i, args) for i in pop],
            })
            save(record, base)
            g = record["generations"][-1]
            b = g["individuals"][0]
            print(f"gen {gen + 1:3d}/{args.generations}  fitness mean {g['mean']:9.1f} ± {g['std']:7.1f}  "
                  f"best {g['best']:9.1f} (replicas {[round(x['window_fitness']) for x in b['replicas']]})  "
                  f"({_fmt(g['seconds'])})  best arch: actor [{b['actor']}] critic [{b['critic']}]", flush=True)

            if gen == args.generations - 1:
                break
            sel_seed = derive_seed(args.seed, SEED_SELECT, gen)
            sel = selection.select(args.selection, [i.fitness for i in pop], args.survivors,
                                   args.pop - args.survivors, np.random.default_rng(sel_seed),
                                   tournament_size=args.tournament_size)
            survivors = [pop[i] for i in sel.survivors]
            parents = [pop[i] for i in sel.parents]
            g["selection"] = {
                "method": args.selection, "seed": sel_seed,
                "survivors": [s.uid for s in survivors], "parents": [q.uid for q in parents],
                "probabilities": None if sel.probabilities is None else
                [[ind.uid, prob] for ind, prob in zip(pop, sel.probabilities)]}
            save(record, base)
            print(f"  selection ({args.selection}): survivors {g['selection']['survivors']}, "
                  f"parents {g['selection']['parents']}", flush=True)

            keep = {id(x) for x in survivors + parents}  # a parent's checkpoint is needed by its child
            for ind in pop:
                if id(ind) not in keep:
                    for c in ind.ckpt:
                        Path(c).unlink()
            for s in survivors:
                s.src, s.mutate = list(s.ckpt), False
            children = []
            for parent in parents:
                children.append(Individual(next_uid, parent.uid, k, mutate=True, src=list(parent.ckpt),
                                           hist=[list(h) for h in parent.hist]))
                next_uid += 1
            pop = survivors + children

    print(f"Results: {base}.json / .txt / .png  (final checkpoints in {ckpt_dir})")
    plot(record, base, show=args.show)


if __name__ == "__main__":
    main()
