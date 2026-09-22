"""
Short experiments with the spatial net (custom PPO only)
========================================================
Current experiment: projection-zone interface vs. the current random interface,
CartPole-v1, 5 seeds each.

Interface options (cfg["interface"]):
  "random"     - the original rule: every input/output connection drawn with
                 P = p_max * exp(-distance / length_scale)
  "projection" - each input projects to ALL hidden neurons within cfg["radius"]
                 of a target point inside the hidden cloud, at the input's own
                 y coordinate (topographic). Each output collects from the
                 hidden neurons within cfg["radius"] of its own target point.
                 cfg["min_degree"] nearest neurons are always included, so no
                 input can end up disconnected.

Hidden-to-hidden wiring, weight initialisation and PPO are unchanged.

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py (latest
versions, with ENV_ID) in the same folder.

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
import torch.nn as nn

import spatial_net_cartpole as base          # SpatialNet, sample_mask, P_MAX, LENGTH_SCALE
import spatial_net_cartpole_ppo as custom

EXPERIMENT_NAME = "projection_interface_cartpole"
RESULTS_DIR     = "results"

ENV_ID      = "CartPole-v1"
SOLVE_SCORE = 475
TOTAL_STEPS = 200_000
N_SEEDS     = 5
SEED_OFFSET = 0      # bump this to run a fresh, non-overlapping set of seeds
SEEDS       = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS   = None   # None = one per available core (capped at number of runs)

CONFIGS = [
    {"name": "random-interface", "dims": 2, "n_hidden": 48, "interface": "random"},
    {"name": "projection-zone",  "dims": 2, "n_hidden": 48, "interface": "projection",
     "radius": 0.35, "min_degree": 4},
]


# ──────────────────────────────────────────────
# N-dimensional genome and neuron placement
# ──────────────────────────────────────────────
def make_genome(dims, std=0.35):
    """One Gaussian component centred at the origin, same std on every axis."""
    return {"means": [[0.0] * dims], "stds": [[std] * dims], "weights": [1.0]}


def make_positions_nd(dims):
    """make_positions for `dims` dimensions. Inputs at x = -1, outputs at x = +1,
    spread along y, other coordinates 0. For dims = 2 this matches the original
    code exactly, including the order of random draws."""
    def make_positions(genome, n_hidden, n_in, n_out, rng):
        in_pos = np.zeros((n_in, dims))
        in_pos[:, 0] = -1.0
        in_pos[:, 1] = np.linspace(-0.6, 0.6, n_in)

        out_pos = np.zeros((n_out, dims))
        out_pos[:, 0] = 1.0
        out_pos[:, 1] = np.linspace(-0.3, 0.3, n_out)

        means = np.array(genome["means"], dtype=float)
        stds = np.array(genome["stds"], dtype=float)
        w = np.array(genome["weights"], dtype=float)
        w /= w.sum()

        comp = rng.choice(len(w), size=n_hidden, p=w)
        hid_pos = rng.normal(means[comp], stds[comp])
        return in_pos, hid_pos, out_pos, comp
    return make_positions


# ──────────────────────────────────────────────
# Projection-zone interface
# ──────────────────────────────────────────────
def zone_mask(iface_pos, hid_pos, radius, min_degree):
    """Mask of shape (n_iface, n_hidden).
    Each interface neuron gets a target point inside the hidden cloud: its own
    coordinates, but with x moved to the cloud's centre (so the mapping along y
    is topographic). It connects to every hidden neuron within `radius` of that
    point, plus its `min_degree` nearest ones regardless of distance."""
    targets = iface_pos.copy()
    targets[:, 0] = hid_pos[:, 0].mean()
    d = np.linalg.norm(hid_pos[None, :, :] - targets[:, None, :], axis=-1)
    m = d <= radius
    if min_degree:
        k = min(min_degree, hid_pos.shape[0])
        nearest = np.argsort(d, axis=1)[:, :k]
        for i in range(len(iface_pos)):
            m[i, nearest[i]] = True
    return m.astype(np.float32)


class ProjectionNet(base.SpatialNet):
    """Same as SpatialNet, but input/output connections use projection zones
    instead of the distance kernel. forward() is inherited unchanged."""

    def __init__(self, in_pos, hid_pos, out_pos, rng, n_steps, radius, min_degree):
        nn.Module.__init__(self)                 # deliberately skips SpatialNet.__init__
        self.n_steps = n_steps
        I, H, O = len(in_pos), len(hid_pos), len(out_pos)

        masks = {
            "ih": zone_mask(in_pos, hid_pos, radius, min_degree).T,   # (H, I)
            "hh": base.sample_mask(hid_pos, hid_pos, rng, exclude_self=True),
            "ho": zone_mask(out_pos, hid_pos, radius, min_degree),    # (O, H)
            "io": base.sample_mask(in_pos, out_pos, rng),
        }
        for k, m in masks.items():
            self.register_buffer("M_" + k, torch.tensor(np.ascontiguousarray(m)))

        fan_h = np.clip(masks["ih"].sum(1) + masks["hh"].sum(1), 1, None)
        fan_o = np.clip(masks["ho"].sum(1) + masks["io"].sum(1), 1, None)

        def init(shape, fan, gain=1.0):
            scale = torch.tensor(gain / np.sqrt(fan), dtype=torch.float32).unsqueeze(1)
            return nn.Parameter(torch.randn(shape) * scale)

        self.W_ih = init((H, I), fan_h)
        self.W_hh = init((H, H), fan_h, gain=0.9)
        self.W_ho = init((O, H), fan_o, gain=0.1)
        self.W_io = init((O, I), fan_o, gain=0.1)
        self.b_h = nn.Parameter(torch.zeros(H))
        self.b_o = nn.Parameter(torch.zeros(O))


def net_factory(cfg):
    """Returns a constructor with SpatialNet's signature."""
    if cfg.get("interface", "random") == "random":
        return base.SpatialNet
    radius, min_degree = cfg["radius"], cfg.get("min_degree", 0)

    def factory(in_pos, hid_pos, out_pos, rng, n_steps):
        return ProjectionNet(in_pos, hid_pos, out_pos, rng, n_steps, radius, min_degree)
    return factory


def net_stats(cfg, seed, n_in, n_out):
    """Effective parameters and interface degrees for this config/seed."""
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, _ = make_positions_nd(cfg["dims"])(
        make_genome(cfg["dims"]), cfg["n_hidden"], n_in, n_out, rng)
    net = net_factory(cfg)(in_pos, hid_pos, out_pos, rng, custom.N_STEPS)

    ih = net.M_ih.numpy()      # (H, I)
    ho = net.M_ho.numpy()      # (O, H)
    n_conn = sum(int(getattr(net, "M_" + k).sum().item()) for k in ("ih", "hh", "ho", "io"))
    return {
        "effective_params": n_conn + net.b_h.numel() + net.b_o.numel(),
        "input_degrees": ih.sum(axis=0).astype(int).tolist(),    # per input neuron
        "output_degrees": ho.sum(axis=1).astype(int).tolist(),   # per output neuron
    }


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def init_worker():
    torch.set_num_threads(1)


def run_spatial(cfg, seed):
    if not hasattr(custom, "ENV_ID"):
        raise RuntimeError("spatial_net_cartpole_ppo.py is outdated (no ENV_ID).")

    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.SOLVE_SCORE = SOLVE_SCORE
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.N_HIDDEN = cfg["n_hidden"]
    custom.GENOME = make_genome(cfg["dims"])
    custom.make_positions = make_positions_nd(cfg["dims"])
    custom.SpatialNet = net_factory(cfg)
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


def setup_info(n_in, n_out, n_workers):
    return {
        "experiment": EXPERIMENT_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "environment": {
            "env_id": ENV_ID, "solve_score": SOLVE_SCORE,
            "solve_criterion": "mean return over last 100 episodes >= solve_score",
            "total_steps_budget": TOTAL_STEPS,
            "n_inputs": n_in, "n_outputs": n_out, "outputs": "action logits + 1 value neuron",
        },
        "seeds": SEEDS,
        "configs": [dict(cfg, genome=make_genome(cfg["dims"])) for cfg in CONFIGS],
        "network": {
            "n_recurrent_steps": custom.N_STEPS,
            "p_max": base.P_MAX,
            "length_scale": base.LENGTH_SCALE,
            "hidden_connection_rule": "P(src->dst) = p_max * exp(-distance / length_scale)",
            "projection_rule": "input/output connects to all hidden neurons within "
                               "radius of its target point (x = cloud centre, own y), "
                               "plus its min_degree nearest",
            "input_placement": "x=-1, y in linspace(-0.6, 0.6), other coords 0",
            "output_placement": "x=+1, y in linspace(-0.3, 0.3), other coords 0",
            "init_gains": {"ih": 1.0, "hh": 0.9, "ho": 0.1, "io": 0.1},
        },
        "ppo": {
            "rollout": custom.ROLLOUT, "epochs": custom.EPOCHS, "minibatch": custom.MINIBATCH,
            "lr": custom.LR, "gamma": custom.GAMMA, "gae_lambda": custom.GAE_LAMBDA,
            "clip": custom.CLIP, "vf_coef": custom.VF_COEF, "ent_coef": custom.ENT_COEF,
            "actor_critic": "shared spatial body",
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
    n_in, n_out = env.observation_space.shape[0], env.action_space.n + 1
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

    setup = setup_info(n_in, n_out, n_workers)
    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({setup['timestamp']})",
        f"Git commit: {setup['git_commit']}",
        f"Environment: {ENV_ID} (solve at mean-100 >= {SOLVE_SCORE}), "
        f"budget {TOTAL_STEPS:,} steps, seeds {SEEDS}",
        f"Network: {custom.N_STEPS} recurrent steps, p_max {base.P_MAX}, "
        f"length scale {base.LENGTH_SCALE}",
        "PPO: " + ", ".join(f"{k}={v}" for k, v in setup["ppo"].items()),
        "",
        "=" * 60,
        "SUMMARY",
        "",
    ]
    summary = []
    for i, cfg in enumerate(CONFIGS):
        runs = [results[i][s] for s in SEEDS]
        stats = [net_stats(cfg, s, n_in, n_out) for s in SEEDS]
        steps = [r["steps"] if r["solved"] else TOTAL_STEPS for r in runs]
        params = [st["effective_params"] for st in stats]
        in_deg = [d for st in stats for d in st["input_degrees"]]
        out_deg = [d for st in stats for d in st["output_degrees"]]
        per_seed = ", ".join(
            f"{r['steps']:>7,d}" if r["solved"] else f">{TOTAL_STEPS:,}" for r in runs)
        n_solved = sum(r["solved"] for r in runs)
        median_time = float(np.median([r["time"] for r in runs]))

        lines += [
            f"{cfg['name']} (dims={cfg['dims']}, n_hidden={cfg['n_hidden']}, "
            f"interface={cfg.get('interface', 'random')}"
            + (f", radius={cfg['radius']}, min_degree={cfg.get('min_degree', 0)}"
               if cfg.get("interface") == "projection" else "") + ")",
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
