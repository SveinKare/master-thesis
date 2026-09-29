"""
Cluster layout test
===================
Two clusters placed along the input -> output axis, with different spreads:

  single-centre       one cluster at the origin (current default), reference
  tight-in/broad-out  tight cluster at x = -1 (inputs), broad cluster at x = +1 (outputs)
  broad-in/tight-out  mirrored: tests whether WHICH end is tight matters
  equal-medium        two medium clusters: tests whether the asymmetry matters at all,
                      as opposed to simply having two separated regions

Inputs sit at x = -1 and outputs at x = +1, so the clusters coincide with the
interfaces. Zones use nearest-cluster targeting, so inputs project into the left
cluster and outputs read from the right one. The two cluster centres are 2 apart,
where the hidden-hidden connection probability is ~0.3%, so any input -> output
path must bridge the gap through the clusters' tails. The network statistics
measure that bridge (inter-cluster connections, reachable outputs).

Learning speed: each run records its learning curve, and mean return is reported
over the first EARLY_WINDOWS steps as well as the full budget, from the SAME runs.
That shows directly whether shorter budgets separate conditions better.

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

EXPERIMENT_NAME = "cluster_layout_test_cartpole"
RESULTS_DIR     = "results"

ENV_ID        = "CartPole-v1"
TOTAL_STEPS   = 50_000
EARLY_WINDOWS = [10_000, 25_000, 50_000]   # mean return over the first N steps
N_SEEDS       = 10
SEED_OFFSET   = 0
SEEDS         = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS     = None
N_HIDDEN      = 48
ZONE_TARGET   = "nearest_cluster"
N_BOOTSTRAP   = 10_000

TIGHT, BROAD, MEDIUM = 0.10, 0.50, 0.30

CONDITIONS = [
    {"name": "single-centre",
     "genome": {"means": [[0.0, 0.0]], "stds": [[0.35, 0.35]], "weights": [1.0]}},
    {"name": "tight-in/broad-out",
     "genome": {"means": [[-1.0, 0.0], [1.0, 0.0]],
                "stds": [[TIGHT, TIGHT], [BROAD, BROAD]], "weights": [0.5, 0.5]}},
    {"name": "broad-in/tight-out",
     "genome": {"means": [[-1.0, 0.0], [1.0, 0.0]],
                "stds": [[BROAD, BROAD], [TIGHT, TIGHT]], "weights": [0.5, 0.5]}},
    {"name": "equal-medium",
     "genome": {"means": [[-1.0, 0.0], [1.0, 0.0]],
                "stds": [[MEDIUM, MEDIUM], [MEDIUM, MEDIUM]], "weights": [0.5, 0.5]}},
]

# (label, A, B) -> mean(A) - mean(B)
CONTRASTS = [
    ("tight-in/broad-out vs single-centre", "tight-in/broad-out", "single-centre"),
    ("broad-in/tight-out vs single-centre", "broad-in/tight-out", "single-centre"),
    ("equal-medium vs single-centre",       "equal-medium",       "single-centre"),
    ("tight-in/broad-out vs mirrored",      "tight-in/broad-out", "broad-in/tight-out"),
    ("tight-in/broad-out vs equal-medium",  "tight-in/broad-out", "equal-medium"),
]


def apply_condition(cond):
    base.ZONE_TARGET = ZONE_TARGET
    custom.GENOME = cond["genome"]
    custom.N_HIDDEN = N_HIDDEN
    custom.POLICY_MODE = "spatial"


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def window_means(curve):
    """Mean episode return over episodes finished within the first N steps, per window."""
    steps = np.array([s for s, _ in curve], dtype=float)
    rets = np.array([r for _, r in curve], dtype=float)
    out = {}
    for w in EARLY_WINDOWS:
        mask = steps <= w
        out[w] = float(rets[mask].mean()) if mask.any() else 0.0
    return out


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

    rets = [r for _, r in result["curve"]]
    return {
        "seed": seed,
        "window_means": window_means(result["curve"]),
        "final_mean100": float(np.mean(rets[-100:])) if rets else 0.0,
        "episodes": len(rets),
        "time": elapsed,
    }


# ──────────────────────────────────────────────
# Network statistics
# ──────────────────────────────────────────────
def net_stats(cond, seed, n_in, n_actions):
    """Builds the exact network a run with this condition/seed trains, and measures it,
    including how well the two clusters are bridged."""
    apply_condition(cond)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, comp = base.make_positions(cond["genome"], N_HIDDEN, n_in, n_actions, rng)
    net = base.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS, comp=comp)

    ih = net.M_ih.numpy().astype(bool)   # (H, I)
    hh = net.M_hh.numpy().astype(bool)   # (H_dst, H_src)
    ho = net.M_ho.numpy().astype(bool)   # (O, H)
    io = net.M_io.numpy().astype(bool)

    # Hidden neurons reachable from the inputs, and outputs reachable through them
    reach = ih.any(axis=1)
    while True:
        new = hh[:, reach].any(axis=1) & ~reach
        if not new.any():
            break
        reach |= new
    outputs_reached = ho[:, reach].any(axis=1) | io.any(axis=1)

    # Connections running between different clusters (both directions)
    between = comp[:, None] != comp[None, :]
    inter = int((hh & between).sum())

    n_conn = int(ih.sum() + hh.sum() + ho.sum() + io.sum())
    in_deg = ih.sum(axis=0)
    return {
        "effective_params": n_conn + net.b_h.numel() + net.b_o.numel(),
        "hidden_connections": int(hh.sum()),
        "inter_cluster_connections": inter,
        "mean_input_fanout": float(in_deg.mean()),
        "min_input_fanout": int(in_deg.min()),
        "mean_output_fanin": float(ho.sum(axis=1).mean()),
        "hidden_reachable": int(reach.sum()),
        "outputs_reachable": int(outputs_reached.sum()),
        "n_outputs": int(len(outputs_reached)),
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


def plot_layouts(cond_summary, path):
    import matplotlib.pyplot as plt

    names = list(cond_summary)
    fig, axes = plt.subplots(1, len(EARLY_WINDOWS), figsize=(4.5 * len(EARLY_WINDOWS), 3.6),
                             sharey=True)
    for ax, w in zip(np.atleast_1d(axes), EARLY_WINDOWS):
        means = [cond_summary[n]["windows"][w]["mean"] for n in names]
        cis = [cond_summary[n]["windows"][w]["ci"] for n in names]
        y = np.arange(len(names))
        ax.errorbar(means, y, xerr=[[m - c[0] for m, c in zip(means, cis)],
                                    [c[1] - m for m, c in zip(means, cis)]],
                    fmt="o", capsize=4)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_title(f"first {w // 1000}k steps")
        ax.set_xlabel("mean return (95% CI)")
        ax.grid(axis="x", alpha=0.3)
    np.atleast_1d(axes)[0].invert_yaxis()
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
            print(f"[{i:3d}/{len(tasks)}] {CONDITIONS[c]['name']:20s} seed {s}: "
                  + ", ".join(f"{w // 1000}k {r['window_means'][w]:6.1f}" for w in EARLY_WINDOWS),
                  flush=True)
    wall = time.perf_counter() - t_start

    # ── Analysis ──────────────────────────────
    boot_rng = np.random.default_rng(0)
    names = [c["name"] for c in CONDITIONS]
    by_name = {c["name"]: i for i, c in enumerate(CONDITIONS)}
    stats = {c["name"]: [net_stats(c, s, n_in, n_actions) for s in SEEDS] for c in CONDITIONS}

    def perf(name, w):
        return [runs[by_name[name]][s]["window_means"][w] for s in SEEDS]

    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({datetime.now().isoformat(timespec='seconds')})",
        f"Git commit: {git_commit()}",
        f"{ENV_ID}, {TOTAL_STEPS:,} steps per run, seeds {SEEDS}, wall time {wall/60:.1f} min",
        f"n_hidden={N_HIDDEN}, zone_target={ZONE_TARGET}, radius={base.RADIUS}, "
        f"length_scale={base.LENGTH_SCALE}, min_degree={base.MIN_DEGREE}, "
        f"stds: tight {TIGHT}, medium {MEDIUM}, broad {BROAD}",
        "",
        "=" * 78,
        "NETWORK STRUCTURE (mean over seeds)",
        "",
        f"  {'condition':20s} {'params':>7s} {'inter-cl':>9s} {'in fan-out':>11s} "
        f"{'(min)':>6s} {'hidden reach':>13s} {'outputs reach':>14s}",
    ]
    cond_summary = {}
    for name in names:
        st = stats[name]
        avg = lambda k: float(np.mean([x[k] for x in st]))
        n_out = st[0]["n_outputs"]
        full_reach = sum(x["outputs_reachable"] == n_out for x in st)
        lines.append(
            f"  {name:20s} {avg('effective_params'):7.0f} {avg('inter_cluster_connections'):9.1f} "
            f"{avg('mean_input_fanout'):11.1f} {min(x['min_input_fanout'] for x in st):6d} "
            f"{avg('hidden_reachable'):8.1f}/{N_HIDDEN:<4d} "
            f"{full_reach:>6d}/{len(st)} seeds")
        cond_summary[name] = {
            "structure": {k: avg(k) for k in ("effective_params", "hidden_connections",
                                              "inter_cluster_connections", "mean_input_fanout",
                                              "mean_output_fanin", "hidden_reachable")},
            "seeds_with_all_outputs_reachable": full_reach,
            "windows": {},
        }
    lines += ["  inter-cl = hidden connections between different clusters; "
              "outputs reach = seeds where every output is reachable from the inputs", ""]

    for w in EARLY_WINDOWS:
        lines += ["=" * 78, f"MEAN RETURN OVER THE FIRST {w:,} STEPS (95% bootstrap CI)", ""]
        for name in names:
            vals = perf(name, w)
            m, ci = float(np.mean(vals)), bootstrap_ci(vals, boot_rng)
            cond_summary[name]["windows"][w] = {"mean": m, "ci": ci}
            lines.append(f"  {name:20s} {m:6.1f}  [{ci[0]:6.1f}, {ci[1]:6.1f}]  "
                         f"(CI width {ci[1] - ci[0]:5.1f})")
        lines += ["", "  Contrasts (difference in mean return, 95% CI):"]
        for label, a, b in CONTRASTS:
            diff = float(np.mean(perf(a, w)) - np.mean(perf(b, w)))
            ci = bootstrap_diff_ci(perf(a, w), perf(b, w), boot_rng)
            verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
            cond_summary.setdefault("_contrasts", {}).setdefault(w, []).append(
                {"label": label, "diff": diff, "ci": ci, "verdict": verdict})
            lines.append(f"    {label:38s} {diff:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")
        lines.append("")

    lines += [
        "READING THE WINDOWS: if the shorter windows show narrower CIs relative to the",
        "gaps between conditions, short budgets separate conditions better. If the CIs",
        "widen as the window shrinks, early learning is noisier and short runs don't help.",
    ]

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    contrasts = cond_summary.pop("_contrasts", {})
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "setup": {"env_id": ENV_ID, "total_steps": TOTAL_STEPS, "windows": EARLY_WINDOWS,
                      "seeds": SEEDS, "n_hidden": N_HIDDEN, "zone_target": ZONE_TARGET,
                      "radius": base.RADIUS, "length_scale": base.LENGTH_SCALE,
                      "min_degree": base.MIN_DEGREE, "n_steps": custom.N_STEPS,
                      "divisive_norm": base.DIVISIVE_NORM, "critic": custom.CRITIC_MODE,
                      "obs_norm": custom.OBS_NORM, "conditions": CONDITIONS,
                      "git_commit": git_commit()},
            "conditions": cond_summary,
            "contrasts": contrasts,
            "runs": {n: [runs[by_name[n]][s] for s in SEEDS] for n in names},
            "net_stats": stats,
        }, f, indent=2, default=to_jsonable)

    try:
        plot_layouts(cond_summary, out_base + ".png")
        print(f"\nSaved {out_base}.txt, .json and .png")
    except ImportError:
        print(f"\nSaved {out_base}.txt and .json (matplotlib not installed; no plot)")
