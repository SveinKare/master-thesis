"""
Cluster layout test
===================
Two clusters placed along the input -> output axis, with different spreads:

  single-centre       one cluster at the origin (current default), reference
  tight-in/broad-out  tight cluster at x = -1 (inputs), broad cluster at x = +1 (outputs)
  broad-in/tight-out  mirrored: tests whether WHICH end is tight matters
  equal-medium        two medium clusters: tests whether the asymmetry matters at all,
                      as opposed to simply having two separated regions

Under region-based wiring, each cluster is a region. In every two-region
condition the left region is sensory (in_aff 1, out_aff 0) and the right region
is motor (in_aff 0, out_aff 1). Regions connect through explicit topographic
projections: a strong feedforward pathway left -> right (1.0) and a weaker
feedback pathway right -> left (0.3). Distance between the regions no longer
matters for their wiring; what differs between conditions is each region's
spread, which sets how densely it is wired internally.

Conduction delays: every layout runs twice, with delays off and on. With delays,
the regions' physical separation matters again: at CONDUCTION_SPEED 0.5, the
2-unit gap between the sensory and motor regions costs about 4 iterations. Both
arms use N_STEPS = 8 recurrent iterations so delayed signals can arrive, and so
the comparison isn't confounded by different iteration counts.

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
N_STEPS       = 8          # both delay arms (delays need time to arrive)
N_BOOTSTRAP   = 10_000

TIGHT, BROAD, MEDIUM = 0.10, 0.50, 0.30

# Shared by every two-region condition: left = sensory, right = motor,
# strong feedforward projection, weak feedback, full local wiring in each region.
TWO_REGION_WIRING = {
    "proj":    [[1.0, 1.0],     # left -> left, left -> right
                [0.3, 1.0]],    # right -> left, right -> right
    "in_aff":  [1.0, 0.0],
    "out_aff": [0.0, 1.0],
}


def two_regions(left_std, right_std):
    return {"means": [[-1.0, 0.0], [1.0, 0.0]],
            "stds": [[left_std, left_std], [right_std, right_std]],
            "weights": [0.5, 0.5], **TWO_REGION_WIRING}


LAYOUTS = [
    ("single-centre", {"means": [[0.0, 0.0]], "stds": [[0.35, 0.35]], "weights": [1.0],
                       "proj": [[1.0]], "in_aff": [1.0], "out_aff": [1.0]}),
    ("tight-in/broad-out", two_regions(TIGHT, BROAD)),
    ("broad-in/tight-out", two_regions(BROAD, TIGHT)),
    ("equal-medium",       two_regions(MEDIUM, MEDIUM)),
]

# Every layout with delays off and on
CONDITIONS = [{"name": f"{layout}{'+delay' if delays else ''}", "layout": layout,
               "genome": genome, "delays": delays}
              for layout, genome in LAYOUTS for delays in (False, True)]

# (label, A, B) -> mean(A) - mean(B)
CONTRASTS = (
    # Does adding delays change each layout?
    [(f"delay effect: {layout}", f"{layout}+delay", layout) for layout, _ in LAYOUTS]
    # Do layouts differ from each other once distance costs time?
    + [("tight-in/broad-out vs mirrored (+delay)", "tight-in/broad-out+delay",
        "broad-in/tight-out+delay"),
       ("equal-medium vs single-centre (+delay)", "equal-medium+delay", "single-centre+delay"),
       ("tight-in/broad-out vs mirrored (no delay)", "tight-in/broad-out",
        "broad-in/tight-out")]
)


def apply_condition(cond):
    base.DELAYS = cond["delays"]
    custom.N_STEPS = N_STEPS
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
    """Builds the exact network a run with this condition/seed trains, and measures
    it, including how many connections run between the regions."""
    apply_condition(cond)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    net = base.build_network(cond["genome"], N_HIDDEN, n_in, n_actions, rng, custom.N_STEPS)[0]
    s = base.net_summary(net)
    s["inter_cluster_connections"] = s["between_region_connections"]
    return s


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
            print(f"[{i:3d}/{len(tasks)}] {CONDITIONS[c]['name']:26s} seed {s}: "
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
        f"n_hidden={N_HIDDEN}, region wiring: topo_sigma={base.TOPO_SIGMA}, "
        f"length_scale={base.LENGTH_SCALE}, min_degree={base.MIN_DEGREE}, "
        f"stds: tight {TIGHT}, medium {MEDIUM}, broad {BROAD}",
        f"two-region wiring: {TWO_REGION_WIRING}",
        f"n_steps={N_STEPS} (both arms), conduction_speed={base.CONDUCTION_SPEED}, "
        f"max_delay={base.MAX_DELAY}",
        "",
        "=" * 78,
        "NETWORK STRUCTURE (mean over seeds)",
        "",
        f"  {'condition':26s} {'params':>7s} {'inter-cl':>9s} {'in fan-out':>11s} "
        f"{'(min)':>6s} {'hidden reach':>13s} {'latency':>8s} {'outputs in time':>16s}",
    ]
    cond_summary = {}
    for name in names:
        st = stats[name]
        avg = lambda k: float(np.mean([x[k] for x in st]))
        n_out = st[0]["n_outputs"]
        full_reach = sum(x["outputs_reachable_in_time"] == n_out for x in st)
        lat = [x["min_output_latency"] for x in st if x["min_output_latency"] is not None]
        lines.append(
            f"  {name:26s} {avg('effective_params'):7.0f} {avg('inter_cluster_connections'):9.1f} "
            f"{avg('mean_input_fanout'):11.1f} {min(x['min_input_fanout'] for x in st):6d} "
            f"{avg('hidden_reachable'):8.1f}/{N_HIDDEN:<4d} {np.mean(lat):8.1f} "
            f"{full_reach:>8d}/{len(st)} seeds")
        cond_summary[name] = {
            "structure": {k: avg(k) for k in ("effective_params", "hidden_connections",
                                              "inter_cluster_connections", "mean_input_fanout",
                                              "mean_output_fanin", "hidden_reachable")},
            "seeds_with_all_outputs_reachable": full_reach,
            "windows": {},
        }
    lines += ["  inter-cl = hidden connections between regions; latency = earliest iteration",
              f"  input information can reach an output (read at iteration {N_STEPS + 1});",
              "  outputs in time = seeds where every output can receive input information", ""]

    for w in EARLY_WINDOWS:
        lines += ["=" * 78, f"MEAN RETURN OVER THE FIRST {w:,} STEPS (95% bootstrap CI)", ""]
        for name in names:
            vals = perf(name, w)
            m, ci = float(np.mean(vals)), bootstrap_ci(vals, boot_rng)
            cond_summary[name]["windows"][w] = {"mean": m, "ci": ci}
            lines.append(f"  {name:26s} {m:6.1f}  [{ci[0]:6.1f}, {ci[1]:6.1f}]  "
                         f"(CI width {ci[1] - ci[0]:5.1f})")
        lines += ["", "  Contrasts (difference in mean return, 95% CI):"]
        for label, a, b in CONTRASTS:
            diff = float(np.mean(perf(a, w)) - np.mean(perf(b, w)))
            ci = bootstrap_diff_ci(perf(a, w), perf(b, w), boot_rng)
            verdict = "detected" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable from 0"
            cond_summary.setdefault("_contrasts", {}).setdefault(w, []).append(
                {"label": label, "diff": diff, "ci": ci, "verdict": verdict})
            lines.append(f"    {label:42s} {diff:+6.1f}  [{ci[0]:+6.1f}, {ci[1]:+6.1f}]  {verdict}")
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
                      "seeds": SEEDS, "n_hidden": N_HIDDEN,
                      "topo_sigma": base.TOPO_SIGMA, "length_scale": base.LENGTH_SCALE,
                      "n_steps": N_STEPS, "conduction_speed": base.CONDUCTION_SPEED,
                      "max_delay": base.MAX_DELAY,
                      "min_degree": base.MIN_DEGREE,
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
