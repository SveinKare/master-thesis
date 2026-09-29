"""
Short experiments with the spatial net (custom PPO only)
========================================================
Projection-zone interfaces are now built into spatial_net_cartpole.py, so a
config here just overrides the settings it wants to vary:

    {"name": "r0.5", "dims": 2, "n_hidden": 48, "radius": 0.5, "min_degree": 4}

Keys: dims, n_hidden, radius, min_degree, length_scale, n_steps, std,
divisive_norm, pool_sigma, norm_sigma, critic ("mlp" or "shared"), obs_norm,
genome, policy ("spatial" or "mlp").
A config with a "genome" key uses that genome as-is (any number of
components); otherwise a one-component genome is built from dims and std.
Anything left out keeps the default from spatial_net_cartpole.py.
Every config runs for every seed, in parallel worker processes.

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py (latest
versions) in the same folder.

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

EXPERIMENT_NAME = "critic_mode_cartpole"
RESULTS_DIR     = "results"

ENV_ID      = "CartPole-v1"
SOLVE_SCORE = 475
TOTAL_STEPS = 200_000
N_SEEDS     = 5
SEED_OFFSET = 0      # bump this to run a fresh, non-overlapping set of seeds
SEEDS       = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS   = None   # None = one per available core (capped at number of runs)

CONFIGS = [
    {"name": "mlp-critic",    "dims": 2, "critic": "mlp"},
    {"name": "shared-critic", "dims": 2, "critic": "shared"},
]


def make_genome(dims, std=0.35):
    """One Gaussian component centred at the origin, same std on every axis."""
    return {"means": [[0.0] * dims], "stds": [[std] * dims], "weights": [1.0]}


def config_genome(cfg):
    """The genome this config uses: an explicit one if given, else one component."""
    if "genome" in cfg:
        return cfg["genome"]
    return make_genome(cfg["dims"], cfg.get("std", 0.35))


def apply_config(cfg):
    """Overrides the network settings this config varies. Call before building a net."""
    base.RADIUS = cfg.get("radius", base.RADIUS)
    base.MIN_DEGREE = cfg.get("min_degree", base.MIN_DEGREE)
    base.LENGTH_SCALE = cfg.get("length_scale", base.LENGTH_SCALE)
    base.DIVISIVE_NORM = cfg.get("divisive_norm", base.DIVISIVE_NORM)
    base.POOL_SIGMA = cfg.get("pool_sigma", base.POOL_SIGMA)
    base.NORM_SIGMA = cfg.get("norm_sigma", base.NORM_SIGMA)
    custom.CRITIC_MODE = cfg.get("critic", "mlp")
    custom.POLICY_MODE = cfg.get("policy", "spatial")
    custom.OBS_NORM = cfg.get("obs_norm", custom.OBS_NORM)
    custom.GENOME = config_genome(cfg)
    custom.N_HIDDEN = cfg.get("n_hidden", base.N_HIDDEN)
    custom.N_STEPS = cfg.get("n_steps", base.N_STEPS)


def effective_settings(cfg):
    """What the network settings actually are once cfg is applied (for the record)."""
    genome = config_genome(cfg)
    return {
        "dims": len(genome["means"][0]),
        "n_components": len(genome["means"]),
        "n_hidden": cfg.get("n_hidden", base.N_HIDDEN),
        "n_steps": cfg.get("n_steps", base.N_STEPS),
        "radius": cfg.get("radius", base.RADIUS),
        "min_degree": cfg.get("min_degree", base.MIN_DEGREE),
        "length_scale": cfg.get("length_scale", base.LENGTH_SCALE),
        "p_max": base.P_MAX,
        "std": cfg.get("std", 0.35),
        "divisive_norm": cfg.get("divisive_norm", base.DIVISIVE_NORM),
        "pool_sigma": cfg.get("pool_sigma", base.POOL_SIGMA),
        "norm_sigma": cfg.get("norm_sigma", base.NORM_SIGMA),
        "critic": cfg.get("critic", "mlp"),
        "policy": cfg.get("policy", "spatial"),
        "obs_norm": cfg.get("obs_norm", custom.OBS_NORM),
    }


def net_stats(cfg, seed, n_in, n_actions):
    """Effective parameters and interface degrees for this config/seed."""
    apply_config(cfg)
    if cfg.get("policy", "spatial") == "mlp":
        mlp = custom.make_mlp(n_in, n_actions, custom.POLICY_WIDTH, out_gain=0.01)
        return {"effective_params": sum(p.numel() for p in mlp.parameters()),
                "input_degrees": [], "output_degrees": []}
    n_out = n_actions + (1 if cfg.get("critic", "mlp") == "shared" else 0)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, comp = base.make_positions(
        custom.GENOME, custom.N_HIDDEN, n_in, n_out, rng)
    net = base.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS, comp=comp)

    n_conn = sum(int(getattr(net, "M_" + k).sum().item()) for k in ("ih", "hh", "ho", "io"))
    return {
        "effective_params": n_conn + net.b_h.numel() + net.b_o.numel(),
        "input_degrees": net.M_ih.numpy().sum(axis=0).astype(int).tolist(),
        "output_degrees": net.M_ho.numpy().sum(axis=1).astype(int).tolist(),
    }


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def init_worker():
    torch.set_num_threads(1)


def run_spatial(cfg, seed):
    if not hasattr(custom, "ENV_ID"):
        raise RuntimeError("spatial_net_cartpole_ppo.py is outdated (no ENV_ID).")

    apply_config(cfg)
    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.SOLVE_SCORE = SOLVE_SCORE
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.plot_network = lambda *args, **kwargs: None   # plot is 2D-only

    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0

    if result.get("env") != ENV_ID:
        raise RuntimeError(f"Trained on {result.get('env')!r}, expected {ENV_ID!r}")
    result["time"] = elapsed
    return result


def available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# ──────────────────────────────────────────────
# Recording the setup
# ──────────────────────────────────────────────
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


def setup_info(n_in, n_actions, n_workers):
    return {
        "experiment": EXPERIMENT_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "environment": {
            "env_id": ENV_ID, "solve_score": SOLVE_SCORE,
            "solve_criterion": "mean return over last 100 episodes >= solve_score",
            "total_steps_budget": TOTAL_STEPS,
            "n_inputs": n_in, "n_actions": n_actions,
            "outputs": "action logits (+ 1 value neuron when critic is shared)",
        },
        "seeds": SEEDS,
        "configs": [dict(cfg, settings=effective_settings(cfg), genome=config_genome(cfg))
                    for cfg in CONFIGS],
        "network": {
            "hidden_connection_rule": "P(src->dst) = p_max * exp(-distance / length_scale)",
            "interface_rule": "input/output connects to all hidden neurons within radius "
                              "of its target point (x = cloud centre, own y), plus its "
                              "min_degree nearest",
            "input_placement": "x=-1, y in linspace(-0.6, 0.6), other coords 0",
            "output_placement": "x=+1, y in linspace(-0.3, 0.3), other coords 0",
            "init_gains": {"ih": 1.0, "hh": 0.9, "ho": 0.1, "io": 0.1},
        },
        "ppo": {
            "rollout": custom.ROLLOUT, "epochs": custom.EPOCHS, "minibatch": custom.MINIBATCH,
            "lr": custom.LR, "gamma": custom.GAMMA, "gae_lambda": custom.GAE_LAMBDA,
            "clip": custom.CLIP, "vf_coef": custom.VF_COEF, "ent_coef": custom.ENT_COEF,
            "critic_note": f"mlp = separate {custom.CRITIC_WIDTH}x{custom.CRITIC_WIDTH} "
                           f"tanh MLP; shared = extra value neuron on the spatial net",
        },
        "system": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "gymnasium": gym.__version__, "numpy": np.__version__,
            "n_workers": n_workers, "device": "cpu", "torch_threads_per_worker": 1,
        },
    }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    env = gym.make(ENV_ID)
    n_in, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()

    tasks = [(i, seed) for i in range(len(CONFIGS)) for seed in SEEDS]
    n_workers = N_WORKERS or min(len(tasks), available_cores())
    print(f"Environment: {ENV_ID} (solve at mean-100 >= {SOLVE_SCORE}), "
          f"budget {TOTAL_STEPS:,} steps")
    print(f"Running {len(tasks)} runs on {n_workers} worker processes\n", flush=True)

    results = {i: {} for i in range(len(CONFIGS))}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_spatial, CONFIGS[i], seed): (i, seed) for i, seed in tasks}
        for future in as_completed(futures):
            i, seed = futures[future]
            r = future.result()
            status = "solved" if r["solved"] else "NOT solved"
            print(f"[done] {CONFIGS[i]['name']} | seed {seed}: {status}, {r['steps']:,} steps, "
                  f"{r['episodes']} episodes, {r['time']:.1f} s", flush=True)
            results[i][seed] = r

    setup = setup_info(n_in, n_actions, n_workers)
    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({setup['timestamp']})",
        f"Git commit: {setup['git_commit']}",
        f"Environment: {ENV_ID} (solve at mean-100 >= {SOLVE_SCORE}), "
        f"budget {TOTAL_STEPS:,} steps, seeds {SEEDS}",
        "PPO: " + ", ".join(f"{k}={v}" for k, v in setup["ppo"].items()),
        "",
        "=" * 60,
        "SUMMARY",
        "",
    ]
    summary = []
    for i, cfg in enumerate(CONFIGS):
        runs = [results[i][s] for s in SEEDS]
        stats = [net_stats(cfg, s, n_in, n_actions) for s in SEEDS]
        steps = [r["steps"] if r["solved"] else TOTAL_STEPS for r in runs]
        params = [st["effective_params"] for st in stats]
        in_deg = [d for st in stats for d in st["input_degrees"]] or [0]    # MLP: n/a
        out_deg = [d for st in stats for d in st["output_degrees"]] or [0]
        per_seed = ", ".join(
            f"{r['steps']:>7,d}" if r["solved"] else f">{TOTAL_STEPS:,}" for r in runs)
        n_solved = sum(r["solved"] for r in runs)
        median_time = float(np.median([r["time"] for r in runs]))

        lines += [
            f"{cfg['name']}: " + ", ".join(f"{k}={v}" for k, v in effective_settings(cfg).items()),
            f"  effective params: mean {np.mean(params):,.0f} "
            f"(min {min(params):,}, max {max(params):,})",
            f"  input fan-out:  mean {np.mean(in_deg):.1f}, min {min(in_deg)} "
            f"(over all seeds and inputs)",
            f"  output fan-in:  mean {np.mean(out_deg):.1f}, min {min(out_deg)}",
            f"  solved {n_solved}/{len(runs)} | median steps {np.median(steps):,.0f} "
            f"(unsolved counted as {TOTAL_STEPS:,})",
            f"  per seed steps: {per_seed}",
            f"  median time {median_time:.1f} s",
            "",
        ]
        summary.append({
            "config": cfg["name"],
            "settings": effective_settings(cfg),
            "n_solved": n_solved,
            "median_steps_unsolved_as_budget": float(np.median(steps)),
            "median_time_s": median_time,
            "runs": [dict(r, seed=s, **st) for s, r, st in zip(SEEDS, runs, stats)],
        })

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({"setup": setup, "results": summary}, f, indent=2, default=to_jsonable)
    print(f"Saved {out_base}.txt and {out_base}.json")
