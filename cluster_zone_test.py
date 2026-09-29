"""
Cluster / projection-zone test
==============================
Follows up on the genome sweep, where more clusters and more widely separated
clusters correlated with worse performance, and larger zones with better.
Hypothesis: zones target the centre of ALL hidden neurons, which for separated
clusters lies in the empty gap between them, so inputs reach fewer neurons.

Conditions (CartPole, same seeds for every condition):
  1 cluster, centroid targeting            x  radius small / large
  2 separated clusters, centroid targeting x  radius small / large
  2 separated clusters, nearest-cluster    x  radius small / large
(With one cluster the two targeting modes coincide, so it runs once.)

If the hypothesis holds:
  - 2 clusters + centroid < 1 cluster, most clearly at the small radius
  - 2 clusters + nearest-cluster closes that gap
  - input fan-out tracks performance

Requires spatial_net_cartpole.py, spatial_net_cartpole_ppo.py and
experiments.py (for shared helpers) in the same folder.

Dependencies:
    pip install gymnasium torch numpy matplotlib
"""

import os

# CPU-only runs: hide the GPU before torch is imported (see compare_ppo.py)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import gymnasium as gym
import numpy as np

import spatial_net_cartpole as base
import spatial_net_cartpole_ppo as custom
from experiments import available_cores, git_commit, init_worker, to_jsonable

EXPERIMENT_NAME = "cluster_zone_test_cartpole"
RESULTS_DIR     = "results"

ENV_ID      = "CartPole-v1"
TOTAL_STEPS = 50_000
N_SEEDS     = 10
SEED_OFFSET = 0
SEEDS       = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS   = None
N_HIDDEN    = 48
N_BOOTSTRAP = 10_000   # resamples for confidence intervals

RADIUS_SMALL, RADIUS_LARGE = 0.25, 0.50

# Every cluster has the same shape, so "one vs two" changes the layout and not
# the cluster shape. The two clusters sit left/right along x (the input -> output
# axis), separated by a clear gap.
CLUSTER_STD = [0.20, 0.30]
ONE_CLUSTER = {"means": [[0.0, 0.0]], "stds": [CLUSTER_STD], "weights": [1.0]}
TWO_CLUSTERS = {
    "means":   [[-0.35, 0.0], [0.35, 0.0]],
    "stds":    [CLUSTER_STD, CLUSTER_STD],
    "weights": [0.5, 0.5],
}

CONDITIONS = [
    {"name": "1c-r_small",         "genome": ONE_CLUSTER,  "radius": RADIUS_SMALL, "target": "centroid"},
    {"name": "1c-r_large",         "genome": ONE_CLUSTER,  "radius": RADIUS_LARGE, "target": "centroid"},
    {"name": "2c-centroid-r_small", "genome": TWO_CLUSTERS, "radius": RADIUS_SMALL, "target": "centroid"},
    {"name": "2c-centroid-r_large", "genome": TWO_CLUSTERS, "radius": RADIUS_LARGE, "target": "centroid"},
    {"name": "2c-nearest-r_small",  "genome": TWO_CLUSTERS, "radius": RADIUS_SMALL, "target": "nearest_cluster"},
    {"name": "2c-nearest-r_large",  "genome": TWO_CLUSTERS, "radius": RADIUS_LARGE, "target": "nearest_cluster"},
]

# Differences to estimate: (label, condition A, condition B) -> A minus B
CONTRASTS = [
    ("2 clusters vs 1 (centroid), small radius", "2c-centroid-r_small", "1c-r_small"),
    ("2 clusters vs 1 (centroid), large radius", "2c-centroid-r_large", "1c-r_large"),
    ("nearest vs centroid (2 clusters), small radius", "2c-nearest-r_small", "2c-centroid-r_small"),
    ("nearest vs centroid (2 clusters), large radius", "2c-nearest-r_large", "2c-centroid-r_large"),
    ("2 clusters nearest vs 1 cluster, small radius", "2c-nearest-r_small", "1c-r_small"),
    ("large vs small radius (1 cluster)", "1c-r_large", "1c-r_small"),
]


def apply_condition(cond):
    base.RADIUS = cond["radius"]
    base.ZONE_TARGET = cond["target"]
    custom.GENOME = cond["genome"]
    custom.N_HIDDEN = N_HIDDEN
    custom.POLICY_MODE = "spatial"


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def run_condition(cond, seed):
    apply_condition(cond)
    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.STOP_ON_SOLVE = False
    custom.plot_network = lambda *args, **kwargs: None

    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0

    if result.get("env") != ENV_ID or result.get("policy") != "spatial":
        raise RuntimeError("Run did not use the expected environment/policy.")

    rets = np.array([r for _, r in result["curve"]], dtype=float)
    return {
        "seed": seed,
        "mean_return_over_training": float(rets.mean()) if len(rets) else 0.0,
        "final_mean100": float(rets[-100:].mean()) if len(rets) else 0.0,
        "episodes": len(rets),
        "time": elapsed,
    }


def net_stats(cond, seed, n_in, n_actions):
    """Builds the exact network a run with this condition/seed trains, and measures it."""
    apply_condition(cond)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, comp = base.make_positions(cond["genome"], N_HIDDEN, n_in, n_actions, rng)
    net = base.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS, comp=comp)
    in_deg = net.M_ih.numpy().sum(axis=0)
    out_deg = net.M_ho.numpy().sum(axis=1)
    n_conn = sum(int(getattr(net, "M_" + k).sum().item()) for k in ("ih", "hh", "ho", "io"))
    return {
        "effective_params": n_conn + net.b_h.numel() + net.b_o.numel(),
        "mean_input_fanout": float(in_deg.mean()),
        "min_input_fanout": int(in_deg.min()),
        "mean_output_fanin": float(out_deg.mean()),
    }


# ──────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────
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


def plot_conditions(names, means, cis, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(names))
    lo = [m - c[0] for m, c in zip(means, cis)]
    hi = [c[1] - m for m, c in zip(means, cis)]
    ax.errorbar(means, y, xerr=[lo, hi], fmt="o", capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("mean return over training (95% bootstrap CI)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    env = gym.make(ENV_ID)
    n_in, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()

    tasks = [(c, s) for c in range(len(CONDITIONS)) for s in SEEDS]
    n_workers = N_WORKERS or min(len(tasks), available_cores())
    print(f"{len(CONDITIONS)} conditions x {N_SEEDS} seeds = {len(tasks)} runs of "
          f"{TOTAL_STEPS:,} steps on {ENV_ID}, {n_workers} workers\n", flush=True)

    runs = {c: {} for c in range(len(CONDITIONS))}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_condition, CONDITIONS[c], s): (c, s) for c, s in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            c, s = futures[future]
            r = future.result()
            runs[c][s] = r
            print(f"[{i:3d}/{len(tasks)}] {CONDITIONS[c]['name']:22s} seed {s}: "
                  f"mean return {r['mean_return_over_training']:6.1f}", flush=True)
    wall = time.perf_counter() - t_start

    # ── Analysis ──────────────────────────────
    boot_rng = np.random.default_rng(0)
    names = [c["name"] for c in CONDITIONS]
    perf = {c["name"]: [runs[i][s]["mean_return_over_training"] for s in SEEDS]
            for i, c in enumerate(CONDITIONS)}
    finals = {c["name"]: [runs[i][s]["final_mean100"] for s in SEEDS]
              for i, c in enumerate(CONDITIONS)}
    stats = {c["name"]: [net_stats(c, s, n_in, n_actions) for s in SEEDS] for c in CONDITIONS}

    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({datetime.now().isoformat(timespec='seconds')})",
        f"Git commit: {git_commit()}",
        f"{ENV_ID}, {TOTAL_STEPS:,} steps per run, seeds {SEEDS}, wall time {wall/60:.1f} min",
        f"n_hidden={N_HIDDEN}, cluster std={CLUSTER_STD}, two-cluster centres at x = +/-0.35, "
        f"radii {RADIUS_SMALL}/{RADIUS_LARGE}, min_degree={base.MIN_DEGREE}",
        "",
        "=" * 78,
        "CONDITIONS (mean return over training, mean over seeds, 95% bootstrap CI)",
        "",
    ]
    cond_summary = {}
    for name in names:
        m = float(np.mean(perf[name]))
        ci = bootstrap_ci(perf[name], boot_rng)
        st = stats[name]
        fan = float(np.mean([x["mean_input_fanout"] for x in st]))
        fan_min = min(x["min_input_fanout"] for x in st)
        params = float(np.mean([x["effective_params"] for x in st]))
        cond_summary[name] = {"mean": m, "ci": ci, "final_mean100": float(np.mean(finals[name])),
                              "mean_input_fanout": fan, "min_input_fanout": fan_min,
                              "effective_params": params}
        lines.append(f"  {name:22s} {m:6.1f}  [{ci[0]:6.1f}, {ci[1]:6.1f}]   "
                     f"input fan-out {fan:5.1f} (min {fan_min:2d})   params {params:6.0f}")

    lines += ["", "CONTRASTS (difference in mean return, 95% bootstrap CI)",
              "  A CI that excludes 0 is a difference this experiment can detect.", ""]
    contrast_summary = []
    for label, a, b in CONTRASTS:
        diff = float(np.mean(perf[a]) - np.mean(perf[b]))
        ci = bootstrap_diff_ci(perf[a], perf[b], boot_rng)
        verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
        contrast_summary.append({"label": label, "a": a, "b": b, "diff": diff, "ci": ci,
                                 "verdict": verdict})
        lines.append(f"  {label:48s} {diff:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")

    fan_all = [cond_summary[n]["mean_input_fanout"] for n in names]
    perf_all = [cond_summary[n]["mean"] for n in names]
    if np.ptp(fan_all) > 0:
        r = float(np.corrcoef(fan_all, perf_all)[0, 1])
        lines += ["", f"Correlation of input fan-out with performance across conditions: {r:+.2f}",
                  "  (only 6 points, so indicative at most)"]

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "setup": {"env_id": ENV_ID, "total_steps": TOTAL_STEPS, "seeds": SEEDS,
                      "n_hidden": N_HIDDEN, "conditions": CONDITIONS,
                      "min_degree": base.MIN_DEGREE, "length_scale": base.LENGTH_SCALE,
                      "n_steps": custom.N_STEPS, "divisive_norm": base.DIVISIVE_NORM,
                      "critic": custom.CRITIC_MODE, "obs_norm": custom.OBS_NORM,
                      "git_commit": git_commit()},
            "conditions": cond_summary,
            "contrasts": contrast_summary,
            "runs": {n: [runs[i][s] for s in SEEDS] for i, n in enumerate(names)},
            "net_stats": stats,
        }, f, indent=2, default=to_jsonable)

    try:
        plot_conditions(names, [cond_summary[n]["mean"] for n in names],
                        [cond_summary[n]["ci"] for n in names], out_base + ".png")
        print(f"\nSaved {out_base}.txt, .json and .png")
    except ImportError:
        print(f"\nSaved {out_base}.txt and .json (matplotlib not installed; no plot)")
