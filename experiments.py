"""
Short experiments with the spatial net (custom PPO only)
========================================================
Current experiment: memory. Velocities are hidden from the policy, so it must
infer them from earlier observations. Compared:
  mlp (no memory)    feedforward control, cannot remember
  spatial stateless  spatial net restarting from zero every step (as before)
  spatial recurrent  spatial net keeping its hidden state across steps
  gru                standard recurrent control, same training code
  spatial, full obs  reference: velocities visible, no memory needed
The critic sees the full observation in every config (privileged critic).

Usage:
    python experiments.py cartpole
    python experiments.py lunarlander
    python experiments.py lunarlander --seeds 3 --steps 150000 --workers 6

Options:
    --steps N         step budget per run (default: the environment preset's)
    --seeds N         number of seeds (default 10)
    --seed-offset N   first seed, for a fresh non-overlapping set (default 0)
    --workers N       parallel worker processes (default: one per core)

A config overrides the network settings it wants to vary; anything left out
keeps the default from spatial_net_cartpole.py / spatial_net_cartpole_ppo.py:

    {"name": "delay", "delays": True, "n_steps": 8}

Keys: dims, std, genome, n_hidden, n_steps, topo_sigma, min_degree,
length_scale, divisive_norm, pool_sigma, norm_sigma, delays,
conduction_speed, max_delay, critic ("mlp" or "shared"), policy ("spatial",
"mlp" or "gru"), recurrent, gru_width, seq_len, mask_velocities,
privileged_critic, obs_norm. A config with a "genome" key uses that genome as-is;
otherwise a one-region genome is built from dims and std.

Every run uses the full step budget and records its learning curve. Results are
mean return over the first 20%, 50% and 100% of the budget, with 95% bootstrap
confidence intervals, contrasts of every config against the first, and any
extra pairs listed in EXTRA_CONTRASTS.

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

import argparse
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

EXPERIMENT_NAME = "memory"
RESULTS_DIR     = "results"
N_BOOTSTRAP     = 10_000

# Per-environment defaults, chosen with the command-line argument.
# n_hidden applies to every config that doesn't set its own.
PRESETS = {
    "cartpole": dict(env_id="CartPole-v1", total_steps=50_000, n_hidden=48),
    "lunarlander": dict(
        env_id="LunarLander-v3",           # "LunarLander-v2" on gymnasium < 1.0
        total_steps=300_000,
        # Set to the N_HIDDEN compare_ppo.py printed for LunarLander, so these
        # networks match the size validated against the baseline.
        n_hidden=96,
    ),
}
# Mean return is reported over the first 20%, 50% and 100% of the budget, so the
# windows scale with --steps.
WINDOW_FRACTIONS = (0.2, 0.5, 1.0)

CONFIGS = [
    {"name": "mlp (no memory)",   "policy": "mlp",     "mask_velocities": True},
    {"name": "spatial stateless", "policy": "spatial", "mask_velocities": True, "recurrent": False},
    {"name": "spatial recurrent", "policy": "spatial", "mask_velocities": True, "recurrent": True},
    {"name": "gru",               "policy": "gru",     "mask_velocities": True},
    {"name": "spatial, full obs", "policy": "spatial", "mask_velocities": False},
]

# Pairs compared in addition to "every config vs the first": (A, B) -> A minus B
EXTRA_CONTRASTS = [
    ("spatial recurrent", "spatial stateless"),   # does memory help the spatial net?
    ("spatial recurrent", "gru"),                 # does it match the standard memory model?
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
    ("recurrent", custom, "RECURRENT"), ("gru_width", custom, "GRU_WIDTH"),
    ("seq_len", custom, "SEQ_LEN"), ("mask_velocities", custom, "MASK_VELOCITIES"),
    ("privileged_critic", custom, "PRIVILEGED_CRITIC"), ("obs_norm", custom, "OBS_NORM"),
]
_DEFAULTS = {key: getattr(mod, attr) for key, mod, attr in _OVERRIDES}


def config_value(cfg, key, run):
    """A setting's value for this config: the config's own, else the environment
    preset's (n_hidden only), else the module default."""
    if key in cfg:
        return cfg[key]
    if key == "n_hidden":
        return run["n_hidden"]
    return _DEFAULTS[key]


def apply_config(cfg, run):
    """Sets every setting this config varies, and resets the rest to their
    defaults, so configs never leak into each other within a worker process."""
    for key, mod, attr in _OVERRIDES:
        setattr(mod, attr, config_value(cfg, key, run))
    custom.GENOME = config_genome(cfg)


def effective_settings(cfg, run):
    """What every setting actually is once cfg is applied (for the record)."""
    genome = config_genome(cfg)
    out = {key: config_value(cfg, key, run) for key, _, _ in _OVERRIDES}
    out.update(dims=len(genome["means"][0]), n_regions=len(genome["means"]))
    return out


def net_stats(cfg, run, seed, n_in, n_actions):
    """Builds the exact policy a run with this config/seed trains, and measures it.
    n_in is the full observation size; the policy may see fewer (masking)."""
    apply_config(cfg, run)
    n_pol = len(custom.policy_obs_indices(run["env_id"], n_in))
    if custom.POLICY_MODE in ("mlp", "gru"):
        return {"effective_params": custom.policy_param_count(n_pol, n_actions)}
    n_out = n_actions + (1 if custom.CRITIC_MODE == "shared" else 0)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    net = base.build_network(custom.GENOME, custom.N_HIDDEN, n_pol, n_out, rng, custom.N_STEPS)[0]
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
def run_config(cfg, run, seed):
    """One (config, seed) run in a worker process. `run` carries the environment
    and budget explicitly: worker processes don't see the parsed command line."""
    apply_config(cfg, run)
    custom.SEED = seed
    custom.ENV_ID = run["env_id"]
    custom.TOTAL_STEPS = run["total_steps"]
    custom.STOP_ON_SOLVE = False
    custom.plot_network = lambda *args, **kwargs: None

    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0

    if result.get("env") != run["env_id"]:
        raise RuntimeError(f"Trained on {result.get('env')!r}, expected {run['env_id']!r}")
    if result.get("policy") != custom.POLICY_MODE or result.get("masked") != custom.MASK_VELOCITIES:
        raise RuntimeError("Run did not use the configured policy/masking")
    rets = [r for _, r in result["curve"]]
    return {"seed": seed, "window_means": window_means(result["curve"], run["windows"]),
            "final_mean100": float(np.mean(rets[-100:])) if rets else 0.0,
            "episodes": len(rets), "time": elapsed}


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(description="Run the CONFIGS in this file on one environment.")
    ap.add_argument("env", choices=sorted(PRESETS), help="environment preset")
    ap.add_argument("--steps", type=int, help="step budget per run (default: preset)")
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds (default 10)")
    ap.add_argument("--seed-offset", type=int, default=0, help="first seed (default 0)")
    ap.add_argument("--workers", type=int, help="worker processes (default: one per core)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _names = [c["name"] for c in CONFIGS]
    for a, b_ in EXTRA_CONTRASTS:
        if a not in _names or b_ not in _names:
            raise SystemExit(f"EXTRA_CONTRASTS names an unknown config: {(a, b_)}")
    preset = PRESETS[args.env]
    total_steps = args.steps or preset["total_steps"]
    run = {
        "env_id": preset["env_id"],
        "total_steps": total_steps,
        "windows": sorted({round(total_steps * f) for f in WINDOW_FRACTIONS}),
        "n_hidden": preset["n_hidden"],
    }
    WINDOWS = run["windows"]
    ENV_ID, TOTAL_STEPS = run["env_id"], run["total_steps"]
    SEEDS = list(range(args.seed_offset, args.seed_offset + args.seeds))
    run_name = f"{EXPERIMENT_NAME}_{args.env}"

    env = gym.make(ENV_ID)
    n_in, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()

    tasks = [(i, s) for i in range(len(CONFIGS)) for s in SEEDS]
    n_workers = args.workers or min(len(tasks), available_cores())
    print(f"{len(CONFIGS)} configs x {len(SEEDS)} seeds = {len(tasks)} runs of "
          f"{TOTAL_STEPS:,} steps on {ENV_ID}, {n_workers} workers\n", flush=True)

    runs = {i: {} for i in range(len(CONFIGS))}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_config, CONFIGS[i], run, s): (i, s) for i, s in tasks}
        for k, future in enumerate(as_completed(futures), 1):
            i, s = futures[future]
            r = future.result()
            runs[i][s] = r
            print(f"[{k:3d}/{len(tasks)}] {CONFIGS[i]['name']:18s} seed {s}: "
                  + ", ".join(f"{w / 1000:g}k {r['window_means'][w]:6.1f}" for w in WINDOWS)
                  + f" | {r['time']:.0f} s", flush=True)
    wall = time.perf_counter() - t_start

    # ── Analysis ──────────────────────────────
    boot_rng = np.random.default_rng(0)
    names = [c["name"] for c in CONFIGS]
    stats = {c["name"]: [net_stats(c, run, s, n_in, n_actions) for s in SEEDS] for c in CONFIGS}
    perf = lambda i, w: [runs[i][s]["window_means"][w] for s in SEEDS]

    lines = [
        f"Experiment: {run_name}   ({datetime.now().isoformat(timespec='seconds')})",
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
        settings = effective_settings(cfg, run)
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
            lines.append(f"  {name:18s} {m:6.1f}  [{ci[0]:6.1f}, {ci[1]:6.1f}]")
        if len(CONFIGS) > 1:
            lines.append(f"  Contrasts against {names[0]!r}:")
            for i in range(1, len(CONFIGS)):
                d = float(np.mean(perf(i, w)) - np.mean(perf(0, w)))
                ci = bootstrap_diff_ci(perf(i, w), perf(0, w), boot_rng)
                verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
                summary[i].setdefault("contrast_vs_first", {})[w] = {"diff": d, "ci": ci,
                                                                     "verdict": verdict}
                lines.append(f"    {names[i]:18s} {d:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")
            for a, b_ in EXTRA_CONTRASTS:
                ia, ib = names.index(a), names.index(b_)
                d = float(np.mean(perf(ia, w)) - np.mean(perf(ib, w)))
                ci = bootstrap_diff_ci(perf(ia, w), perf(ib, w), boot_rng)
                verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
                summary[ia].setdefault("extra_contrasts", {}).setdefault(w, {})[b_] = {
                    "diff": d, "ci": ci, "verdict": verdict}
                lines.append(f"    {a} vs {b_}: {d:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")

    lines += ["", "  median wall time per run: " + ", ".join(
        f"{n} {np.median([runs[i][s]['time'] for s in SEEDS]):.0f} s" for i, n in enumerate(names))]

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"{run_name}_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "setup": {
                "experiment": run_name, "env_preset": args.env, "env_id": ENV_ID,
                "total_steps": TOTAL_STEPS, "windows": WINDOWS, "seeds": SEEDS,
                "git_commit": git_commit(),
                "configs": [dict(c, settings=effective_settings(c, run), genome=config_genome(c))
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
