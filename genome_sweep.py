"""
Random genome sweep
===================
Choose the environment with PRESET below ("cartpole" or "lunarlander").

Question: does the genome space have structure that evolution could use?

Samples N_GENOMES random genomes, trains each with the custom PPO (spatial
policy, MLP critic) on SEEDS_PER_GENOME seeds, and reports:

  - how much of the variation in performance is due to the GENOME rather than
    to seed noise (intraclass correlation). If this is near zero, fitness is
    mostly noise and evolution has nothing to select on.
  - rank correlations between genome features and performance, i.e. which
    genome properties matter and in which direction.
  - the best and worst genomes, and scatter plots of performance vs. features.

What is varied (per genome):
  number of regions, each region's mean and per-axis std, mixture weights,
  the projection matrix between regions, input/output affinities per region,
  topographic precision, within-region length scale.
What is held fixed:
  N_HIDDEN (so size doesn't confound the result), dimensionality, recurrent
  steps, divisive normalisation, PPO settings, critic.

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

RESULTS_DIR = "results"

# Pick a preset. CartPole reproduces the first sweep (ICC 0.00: too easy for the
# genome to matter); LunarLander is the harder test of whether it does.
PRESET = "lunarlander"
PRESETS = {
    "cartpole": dict(
        env_id="CartPole-v1", total_steps=50_000, n_genomes=30, seeds_per_genome=3,
        n_hidden=48,
    ),
    "lunarlander": dict(
        env_id="LunarLander-v3",          # "LunarLander-v2" on gymnasium < 1.0
        total_steps=150_000, n_genomes=15, seeds_per_genome=3,
        # Set this to the N_HIDDEN compare_ppo.py printed for LunarLander, so the
        # sweep uses the network size that was validated against the baseline.
        n_hidden=96,
    ),
}
_P = PRESETS[PRESET]

EXPERIMENT_NAME  = f"genome_sweep_{PRESET}"
ENV_ID           = _P["env_id"]
TOTAL_STEPS      = _P["total_steps"]    # short runs: we compare genomes, not solve the task
N_GENOMES        = _P["n_genomes"]
SEEDS_PER_GENOME = _P["seeds_per_genome"]   # needed to separate genome effects from seed noise
GENOME_SEED      = 12345     # seeds the genome sampler (reproducible sweep)
N_WORKERS        = None      # None = one per available core (capped at number of runs)

# ──────────────────────────────────────────────
# Genome prior: the ranges genomes are sampled from
# ──────────────────────────────────────────────
DIMS           = 2
N_HIDDEN       = _P["n_hidden"]
MAX_COMPONENTS = 3
MEAN_RANGE     = 0.5            # region means ~ Uniform(-0.5, 0.5) per axis
STD_RANGE      = (0.1, 0.6)     # per-axis stds, log-uniform
PROJ_RANGE     = (0.0, 1.0)     # projection strengths proj[k][l], uniform
AFF_RANGE      = (0.0, 1.0)     # input/output affinities per region, uniform
TOPO_RANGE     = (0.3, 1.5)     # topographic precision, log-uniform
LENGTH_RANGE   = (0.15, 0.7)    # within-region length scale, log-uniform


def log_uniform(rng, low, high, size=None):
    return np.exp(rng.uniform(np.log(low), np.log(high), size=size))


def sample_genome(rng):
    """One random genome: region placement, projections and affinities, plus the
    two wiring settings (topographic precision, within-region length scale)."""
    k = int(rng.integers(1, MAX_COMPONENTS + 1))
    return {
        "genome": {
            "means":   rng.uniform(-MEAN_RANGE, MEAN_RANGE, size=(k, DIMS)).tolist(),
            "stds":    log_uniform(rng, *STD_RANGE, size=(k, DIMS)).tolist(),
            "weights": rng.dirichlet(np.ones(k)).tolist(),
            "proj":    rng.uniform(*PROJ_RANGE, size=(k, k)).tolist(),
            "in_aff":  rng.uniform(*AFF_RANGE, size=k).tolist(),
            "out_aff": rng.uniform(*AFF_RANGE, size=k).tolist(),
        },
        "topo_sigma": float(log_uniform(rng, *TOPO_RANGE)),
        "length_scale": float(log_uniform(rng, *LENGTH_RANGE)),
    }


def apply_spec(spec):
    """Sets module-level network settings for this genome. Call before building a net."""
    base.TOPO_SIGMA = spec["topo_sigma"]
    base.LENGTH_SCALE = spec["length_scale"]
    custom.GENOME = spec["genome"]
    custom.N_HIDDEN = N_HIDDEN
    custom.POLICY_MODE = "spatial"


# ──────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────
def run_genome(spec, seed):
    apply_spec(spec)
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


# ──────────────────────────────────────────────
# Network statistics and genome features
# ──────────────────────────────────────────────
def net_stats(spec, seed, n_in, n_actions):
    """Builds the exact network a run with this genome/seed trains, and measures it."""
    apply_spec(spec)
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    net = base.build_network(spec["genome"], N_HIDDEN, n_in, n_actions, rng, custom.N_STEPS)[0]
    s = base.net_summary(net)
    return {k: s[k] for k in ("effective_params", "hidden_connections",
                              "between_region_connections", "mean_input_fanout",
                              "min_input_fanout", "outputs_reachable", "n_outputs")}


def genome_features(spec, stats):
    """Scalar summaries of a genome (and the networks it produced) for correlation."""
    means = np.array(spec["genome"]["means"])
    stds = np.array(spec["genome"]["stds"])
    w = np.array(spec["genome"]["weights"])
    proj = np.array(spec["genome"]["proj"])
    k = len(w)
    spread = max((np.linalg.norm(means[i] - means[j]) for i in range(k) for j in range(i + 1, k)),
                 default=0.0)
    off_diag = proj[~np.eye(k, dtype=bool)]
    return {
        "n_components": k,
        "weighted_std": float((w[:, None] * stds).sum() / (w.sum() * DIMS)),
        # Between-region wiring no longer depends on distance, so this should now
        # show little relation to performance: a useful sanity check.
        "means_spread": float(spread),
        "mean_within_proj": float(np.diag(proj).mean()),
        # Undefined for single-region genomes (NaN; excluded from its correlation)
        "mean_between_proj": float(off_diag.mean()) if k > 1 else float("nan"),
        "topo_sigma": spec["topo_sigma"],
        "length_scale": spec["length_scale"],
        "between_region_connections": float(np.mean([s["between_region_connections"] for s in stats])),
        "effective_params": float(np.mean([s["effective_params"] for s in stats])),
        "hidden_connections": float(np.mean([s["hidden_connections"] for s in stats])),
        "mean_input_fanout": float(np.mean([s["mean_input_fanout"] for s in stats])),
        "min_input_fanout": float(min(s["min_input_fanout"] for s in stats)),
    }


# ──────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────
def spearman(x, y):
    """Rank correlation over pairs where x is defined; None if too few pairs
    or either variable is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~np.isnan(x)
    x, y = x[keep], y[keep]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def icc(scores):
    """One-way random-effects intraclass correlation, ICC(1).
    scores: array (n_genomes, n_seeds). Fraction of total variance explained by
    which genome was used, as opposed to seed noise. Clamped to [0, 1]."""
    scores = np.asarray(scores, float)
    k = scores.shape[1]
    within = scores.var(axis=1, ddof=1).mean()
    between = scores.mean(axis=1).var(ddof=1) - within / k
    total = between + within
    if total <= 0:
        return 0.0, float(between), float(within)
    return float(np.clip(between / total, 0.0, 1.0)), float(between), float(within)


def plot_sweep(features, perf, perf_std, path):
    import matplotlib.pyplot as plt

    names = list(features[0].keys())
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows))
    for ax, name in zip(axes.flat, names):
        x = [f[name] for f in features]
        ax.errorbar(x, perf, yerr=perf_std, fmt="o", ms=4, alpha=0.7, capsize=2)
        rho = spearman(x, perf)
        ax.set_title(f"{name}  (Spearman {rho:+.2f})" if rho is not None else name, fontsize=9)
        ax.set_xlabel(name, fontsize=8)
        ax.set_ylabel("mean return over training", fontsize=8)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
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

    genome_rng = np.random.default_rng(GENOME_SEED)
    specs = [sample_genome(genome_rng) for _ in range(N_GENOMES)]
    seeds = list(range(SEEDS_PER_GENOME))

    tasks = [(g, s) for g in range(N_GENOMES) for s in seeds]
    n_workers = N_WORKERS or min(len(tasks), available_cores())
    print(f"{N_GENOMES} genomes x {SEEDS_PER_GENOME} seeds = {len(tasks)} runs of "
          f"{TOTAL_STEPS:,} steps on {ENV_ID}, {n_workers} workers\n", flush=True)

    runs = {g: {} for g in range(N_GENOMES)}
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_genome, specs[g], s): (g, s) for g, s in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            g, s = futures[future]
            r = future.result()
            runs[g][s] = r
            print(f"[{i:3d}/{len(tasks)}] genome {g:2d} seed {s}: "
                  f"mean return {r['mean_return_over_training']:6.1f}, "
                  f"final mean-100 {r['final_mean100']:6.1f}", flush=True)
    wall = time.perf_counter() - t_start

    # ── Analysis ──────────────────────────────
    stats = [[net_stats(specs[g], s, n_in, n_actions) for s in seeds] for g in range(N_GENOMES)]
    features = [genome_features(specs[g], stats[g]) for g in range(N_GENOMES)]
    scores = np.array([[runs[g][s]["mean_return_over_training"] for s in seeds]
                       for g in range(N_GENOMES)])
    finals = np.array([[runs[g][s]["final_mean100"] for s in seeds] for g in range(N_GENOMES)])
    perf, perf_std = scores.mean(axis=1), scores.std(axis=1, ddof=1)

    icc_val, var_between, var_within = icc(scores)
    icc_final, _, _ = icc(finals)
    correlations = {name: spearman([f[name] for f in features], perf) for name in features[0]}
    order = np.argsort(-perf)

    lines = [
        f"Experiment: {EXPERIMENT_NAME}   ({datetime.now().isoformat(timespec='seconds')})",
        f"Git commit: {git_commit()}",
        f"{ENV_ID}, {TOTAL_STEPS:,} steps per run, {N_GENOMES} genomes x {SEEDS_PER_GENOME} seeds, "
        f"wall time {wall/60:.1f} min",
        f"Fixed: n_hidden={N_HIDDEN}, dims={DIMS}, n_steps={custom.N_STEPS}, "
        f"divisive_norm={base.DIVISIVE_NORM}, min_degree={base.MIN_DEGREE}, "
        f"critic={custom.CRITIC_MODE}, obs_norm={custom.OBS_NORM}",
        "",
        "=" * 70,
        "DOES THE GENOME MATTER?",
        "",
        f"  ICC (mean return over training): {icc_val:.2f}",
        f"  ICC (final mean-100):            {icc_final:.2f}",
        f"  variance between genomes {var_between:,.1f} vs within genomes {var_within:,.1f}",
        "  ICC = share of performance variance explained by the genome rather than",
        "  seed noise. Near 0: fitness is mostly noise. Near 1: genome determines it.",
        "  (Seed noise here includes BOTH developmental noise and training noise.)",
        "",
        "PERFORMANCE RANGE (mean return over training, per-genome mean over seeds)",
        f"  best {perf.max():.1f} | median {np.median(perf):.1f} | worst {perf.min():.1f}",
        "",
        "RANK CORRELATION WITH PERFORMANCE (Spearman, over genomes)",
    ]
    for name, rho in sorted(correlations.items(), key=lambda kv: -abs(kv[1] or 0)):
        lines.append(f"  {name:20s} {rho:+.2f}" if rho is not None else f"  {name:20s}   n/a")
    lines += ["", "BEST 5 GENOMES"]
    for g in order[:5]:
        f = features[g]
        lines.append(f"  #{g:2d}: {perf[g]:6.1f} +/- {perf_std[g]:5.1f} | k={f['n_components']}, "
                     f"std={f['weighted_std']:.2f}, topo={f['topo_sigma']:.2f}, "
                     f"length={f['length_scale']:.2f}, params={f['effective_params']:.0f}")
    lines += ["", "WORST 5 GENOMES"]
    for g in order[-5:]:
        f = features[g]
        lines.append(f"  #{g:2d}: {perf[g]:6.1f} +/- {perf_std[g]:5.1f} | k={f['n_components']}, "
                     f"std={f['weighted_std']:.2f}, topo={f['topo_sigma']:.2f}, "
                     f"length={f['length_scale']:.2f}, params={f['effective_params']:.0f}")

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
                "env_id": ENV_ID, "total_steps": TOTAL_STEPS, "n_genomes": N_GENOMES,
                "seeds_per_genome": SEEDS_PER_GENOME, "genome_seed": GENOME_SEED,
                "prior": {"dims": DIMS, "n_hidden": N_HIDDEN, "max_components": MAX_COMPONENTS,
                          "mean_range": MEAN_RANGE, "std_range": STD_RANGE,
                          "proj_range": PROJ_RANGE, "aff_range": AFF_RANGE,
                          "topo_range": TOPO_RANGE, "length_range": LENGTH_RANGE},
                "preset": PRESET,
                "fixed": {"n_steps": custom.N_STEPS, "divisive_norm": base.DIVISIVE_NORM,
                          "n_hidden": N_HIDDEN, "min_degree": base.MIN_DEGREE,
                          "critic": custom.CRITIC_MODE, "obs_norm": custom.OBS_NORM,
                          "ppo": {"lr": custom.LR, "rollout": custom.ROLLOUT,
                                  "epochs": custom.EPOCHS, "minibatch": custom.MINIBATCH,
                                  "gamma": custom.GAMMA, "gae_lambda": custom.GAE_LAMBDA,
                                  "clip": custom.CLIP, "ent_coef": custom.ENT_COEF,
                                  "vf_coef": custom.VF_COEF}},
                "git_commit": git_commit(),
            },
            "icc_mean_return": icc_val, "icc_final_mean100": icc_final,
            "correlations": correlations,
            "genomes": [{"index": g, "spec": specs[g], "features": features[g],
                         "net_stats": stats[g], "runs": [runs[g][s] for s in seeds],
                         "mean_perf": float(perf[g]), "std_perf": float(perf_std[g])}
                        for g in range(N_GENOMES)],
        }, f, indent=2, default=to_jsonable)

    try:
        plot_sweep(features, perf, perf_std, out_base + ".png")
        print(f"\nSaved {out_base}.txt, .json and .png")
    except ImportError:
        print(f"\nSaved {out_base}.txt and .json (matplotlib not installed; no plot)")
