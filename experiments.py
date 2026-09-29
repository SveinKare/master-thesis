"""
Short experiments with the spatial net (custom PPO only)
========================================================
Current experiment: conduction delays on vs. off, default single-region genome.

A config overrides the network settings it wants to vary; anything left out
keeps the default from spatial_net_cartpole.py / spatial_net_cartpole_ppo.py:

    {"name": "delay", "delays": True, "n_steps": 8}

Keys: dims, std, genome, n_hidden, n_steps, topo_sigma, min_degree,
length_scale, divisive_norm, pool_sigma, norm_sigma, delays,
conduction_speed, max_delay, critic ("mlp" or "shared"), policy ("spatial" or
"mlp"), obs_norm. A config with a "genome" key uses that genome as-is;
otherwise a one-region genome is built from dims and std.

Every run uses the full step budget and records its learning curve. Results are
mean return over the first N steps for each window in WINDOWS, with 95%
bootstrap confidence intervals, and contrasts of every config against the first.

This file also provides small helpers used by the other experiment scripts
(available_cores, git_commit, init_worker, to_jsonable, bootstrap_ci,
bootstrap_diff_ci, window_means).

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py in the same folder.

Dependencies:
    pip install gymnasium torch numpy
"""

import os

# CPU-only runs: hide the GPU before torch is imported (see compare_ppo.py)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import io
import json
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch

import spatial_net_cartpole as base          # SpatialNet + network settings
import spatial_net_cartpole_ppo as custom

EXPERIMENT_NAME = "delays_cartpole"
RESULTS_DIR     = "results"

ENV_ID      = "CartPole-v1"
TOTAL_STEPS = 50_000
WINDOWS     = [10_000, 25_000, 50_000]   # mean return over the first N steps
N_SEEDS     = 10
SEED_OFFSET = 0      # bump this to run a fresh, non-overlapping set of seeds
SEEDS       = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS   = None   # None = one per available core (capped at number of runs)
N_BOOTSTRAP = 10_000

# Both arms use 8 recurrent iterations: delayed signals need time to arrive, and
# giving only the delay arm more iterations would confound the comparison.
CONFIGS = [
    {"name": "no-delay", "dims": 2, "n_steps": 8, "delays": False},
    {"name": "delay",    "dims": 2, "n_steps": 8, "delays": True},
]


# ──────────────────────────────────────────────
# Config handling
# ──────────────────────────────────────────────
def make_genome(dims, std=0.35):
    """One region centred at the origin, same std on every axis."""
    return {"means": [[0.0] * dims], "stds": [[std] * dims], "weights": [1.0]}


def config_genome(cfg):
    """The genome this config uses: an explicit one if given, else one region."""
    if "genome" in cfg:
        return cfg["genome"]
    return make_genome(cfg.get("dims", 2), cfg.get("std", 0.35))


# (config key, module, attribute) for every simple override
_OVERRIDES = [
    ("topo_sigma", base, "TOPO_SIGMA"), ("min_degree", base, "MIN_DEGREE"),
    ("length_scale", base, "LENGTH_SCALE"), ("divisive_norm", base, "DIVISIVE_NORM"),
    ("pool_sigma", base, "POOL_SIGMA"), ("norm_sigma", base, "NORM_SIGMA"),
    ("delays", base, "DELAYS"), ("conduction_speed", base, "CONDUCTION_SPEED"),
    ("max_delay", base, "MAX_DELAY"),
    ("n_hidden", custom, "N_HIDDEN"), ("n_steps", custom, "N_STEPS"),
    ("critic", custom, "CRITIC_MODE"), ("policy", custom, "POLICY_MODE"),
    ("obs_norm", custom, "OBS_NORM"),
]
_DEFAULTS = {key: getattr(mod, attr) for key, mod, attr in _OVERRIDES}


def apply_config(cfg):
    """Sets every setting this config varies, and resets the rest to their
    defaults, so configs never leak into each other within a worker process."""
    for key, mod, attr in _OVERRIDES:
        setattr(mod, attr, cfg.get(key, _DEFAULTS[key]))
    custom.GENOME = config_genome(cfg)


def effective_settings(cfg):
    """What every setting actually is once cfg is applied (for the record)."""
    genome = config_genome(cfg)
    out = {key: cfg.get(key, _DEFAULTS[key]) for key, _, _ in _OVERRIDES}
    out.update(dims=len(genome["means"][0]), n_regions=len(genome["means"]))
    return out


def net_stats(cfg, seed, n_in, n_actions):
    """Builds the exact network a run with this config/seed trains, and measures it."""
    apply_config(cfg)
    if custom.POLICY_MODE == "mlp":
        mlp = custom.make_mlp(n_in, n_actions, custom.POLICY_WIDTH, out_gain=0.01)
        return {"effective_params": sum(p.numel() for p in mlp.parameters())}
    n_out = n_actions + (1 if custom.CRITIC_MODE == "shared" else 0)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    net = base.build_network(custom.GENOME, custom.N_HIDDEN, n_in, n_out, rng, custom.N_STEPS)[0]
    return base.net_summary(net)


# ──────────────────────────────────────────────
# Shared helpers (also imported by other experiment scripts)
# ──────────────────────────────────────────────
def init_worker():
    torch.set_num_threads(1)


def available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def git_commit():
    """Current commit hash (with '-dirty' if there are uncommitted changes), or None."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def to_jsonable(obj):
    """json.dump fallback: NumPy scalars/arrays and anything else unusual."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def window_means(curve, windows):
    """Mean episode return over episodes finished within the first N steps, per window."""
    steps = np.array([s for s, _ in curve], dtype=float)
    rets = np.array([r for _, r in curve], dtype=float)
    return {w: float(rets[steps <= w].mean()) if (steps <= w).any() else 0.0 for w in windows}


def bootstrap_ci(values, rng, n=N_BOOTSTRAP):
    values = np.asarray(values, float)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_diff_ci(a, b, rng, n=N_BOOTSTRAP):
    """95% CI for mean(a) - mean(b), resampling each group independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), size=(n, len(a)))
    ib = rng.integers(0, len(b), size=(n, len(b)))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def run_config(cfg, seed):
    apply_config(cfg)
    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.STOP_ON_SOLVE = False
    custom.plot_network = lambda *args, **kwargs: None

    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0

    if result.get("env") != ENV_ID:
        raise RuntimeError(f"Trained on {result.get('env')!r}, expected {ENV_ID!r}")
    rets = [r for _, r in result["curve"]]
    return {"seed": seed, "window_means": window_means(result["curve"], WINDOWS),
            "final_mean100": float(np.mean(rets[-100:])) if rets else 0.0,
            "episodes": len(rets), "time": elapsed}


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    env = gym.make(ENV_ID)
    n_in, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()

    tasks = [(i, s) for i in range(len(CONFIGS)) for s in SEEDS]
    n_workers = N_WORKERS or min(len(tasks), available_cores())
    print(f"{len(CONFIGS)} configs x {N_SEEDS} seeds = {len(tasks)} runs of "
          f"{TOTAL_STEPS:,} steps on {ENV_ID}, {n_workers} workers\n", flush=True)

    runs = {i: {} for i in range(len(CONFIGS))}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_config, CONFIGS[i], s): (i, s) for i, s in tasks}
        for k, future in enumerate(as_completed(futures), 1):
            i, s = futures[future]
            r = future.result()
            runs[i][s] = r
            print(f"[{k:3d}/{len(tasks)}] {CONFIGS[i]['name']:12s} seed {s}: "
                  + ", ".join(f"{w // 1000}k {r['window_means'][w]:6.1f}" for w in WINDOWS)
                  + f" | {r['time']:.0f} s", flush=True)
    wall = time.perf_counter() - t_start

    # ── Analysis ──────────────────────────────
    boot_rng = np.random.default_rng(0)
    names = [c["name"] for c in CONFIGS]
    stats = {c["name"]: [net_stats(c, s, n_in, n_actions) for s in SEEDS] for c in CONFIGS}
    perf = lambda i, w: [runs[i][s]["window_means"][w] for s in SEEDS]

    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({datetime.now().isoformat(timespec='seconds')})",
        f"Git commit: {git_commit()}",
        f"{ENV_ID}, {TOTAL_STEPS:,} steps per run, seeds {SEEDS}, wall time {wall/60:.1f} min",
        "",
        "=" * 78,
        "CONFIGS",
        "",
    ]
    summary = []
    for i, cfg in enumerate(CONFIGS):
        st = stats[cfg["name"]]
        settings = effective_settings(cfg)
        diff = {k: v for k, v in settings.items() if cfg.get(k) is not None}
        lines.append(f"  {cfg['name']}: {diff}")
        if "mean_input_fanout" in st[0]:
            n_out = st[0]["n_outputs"]
            in_time = sum(x["outputs_reachable_in_time"] == n_out for x in st)
            lat = [x["min_output_latency"] for x in st if x["min_output_latency"] is not None]
            lines.append(
                f"    params {np.mean([x['effective_params'] for x in st]):.0f}, "
                f"input fan-out {np.mean([x['mean_input_fanout'] for x in st]):.1f}, "
                f"mean hidden delay {np.mean([x['mean_hidden_delay'] for x in st]):.2f}, "
                f"output latency {np.mean(lat):.1f} iterations, "
                f"all outputs reachable in time: {in_time}/{len(st)} seeds")
        else:
            lines.append(f"    params {st[0]['effective_params']}")
        summary.append({"config": cfg["name"], "settings": settings, "net_stats": st,
                        "runs": [runs[i][s] for s in SEEDS]})

    for w in WINDOWS:
        lines += ["", "=" * 78, f"MEAN RETURN OVER THE FIRST {w:,} STEPS (95% bootstrap CI)", ""]
        for i, name in enumerate(names):
            m, ci = float(np.mean(perf(i, w))), bootstrap_ci(perf(i, w), boot_rng)
            summary[i].setdefault("windows", {})[w] = {"mean": m, "ci": ci}
            lines.append(f"  {name:14s} {m:6.1f}  [{ci[0]:6.1f}, {ci[1]:6.1f}]")
        if len(CONFIGS) > 1:
            lines.append(f"  Contrasts against {names[0]!r}:")
            for i in range(1, len(CONFIGS)):
                d = float(np.mean(perf(i, w)) - np.mean(perf(0, w)))
                ci = bootstrap_diff_ci(perf(i, w), perf(0, w), boot_rng)
                verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
                summary[i].setdefault("contrast_vs_first", {})[w] = {"diff": d, "ci": ci,
                                                                     "verdict": verdict}
                lines.append(f"    {names[i]:12s} {d:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")

    lines += ["", "  median wall time per run: " + ", ".join(
        f"{n} {np.median([runs[i][s]['time'] for s in SEEDS]):.0f} s" for i, n in enumerate(names))]

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "setup": {
                "experiment": EXPERIMENT_NAME, "env_id": ENV_ID, "total_steps": TOTAL_STEPS,
                "windows": WINDOWS, "seeds": SEEDS, "git_commit": git_commit(),
                "configs": [dict(c, settings=effective_settings(c), genome=config_genome(c))
                            for c in CONFIGS],
                "ppo": {"rollout": custom.ROLLOUT, "epochs": custom.EPOCHS,
                        "minibatch": custom.MINIBATCH, "lr": custom.LR, "gamma": custom.GAMMA,
                        "gae_lambda": custom.GAE_LAMBDA, "clip": custom.CLIP,
                        "vf_coef": custom.VF_COEF, "ent_coef": custom.ENT_COEF},
                "system": {"python": platform.python_version(), "platform": platform.platform(),
                           "torch": torch.__version__, "gymnasium": gym.__version__,
                           "numpy": np.__version__, "n_workers": n_workers},
            },
            "results": summary,
        }, f, indent=2, default=to_jsonable)
    print(f"\nSaved {out_base}.txt and {out_base}.json")
