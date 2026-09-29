"""
Compare PPO + MLP (SB3) vs. PPO + spatial net (custom) on LunarLander
=====================================================================
  1. SB3 PPO, MLP policy, hyperparameters matched to the custom script
  2. Custom PPO, MLP policy: the same network as (1) inside the custom training
     code. (1) vs (2) isolates implementation differences.
  3. Custom PPO, spatial network policy, sized to roughly the same number of
     trainable parameters as SB3's actor. (2) vs (3) isolates the architecture.
All three use the same 64-64 tanh critic.

Every run uses the FULL step budget and learning curves are logged, so results
are reported as steps-to-threshold, mean return at fixed budgets, and average
return over training, rather than a single "steps to solve" number.

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py in the same folder.

Dependencies:
    pip install "stable-baselines3>=2.0" "gymnasium[box2d]" torch numpy matplotlib
"""

import os

# These runs are CPU-only. Hide the GPU *before* torch is imported, otherwise
# recent PyTorch versions still create a CUDA context in every worker process
# (via Adam's graph-capture check), which fails when many processes do it at once.
# Worker processes inherit this environment variable.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

import spatial_net_cartpole as base          # network settings (RADIUS, LENGTH_SCALE, ...)
import spatial_net_cartpole_ppo as custom

RESULTS_DIR = "results"

ENV_ID      = "LunarLander-v3"   # use "LunarLander-v2" on gymnasium < 1.0
SOLVE_SCORE = 200
TOTAL_STEPS = 500_000
N_SEEDS     = 5
SEED_OFFSET = 0
SEEDS       = list(range(SEED_OFFSET, SEED_OFFSET + N_SEEDS))
N_WORKERS   = None   # None = one per available core (capped at number of runs)

# LunarLander returns run from about -400 (crash) to about +300 (clean landing),
# so the thresholds track the stages of learning: stop crashing, hover, land.
THRESHOLDS  = [-100, 0, 100, 200]
CHECKPOINTS = sorted({round(TOTAL_STEPS * f) for f in (0.15, 0.3, 0.5, 1.0)})

# Same values as in spatial_net_cartpole_ppo.py
MATCHED_HPARAMS = dict(
    n_steps=1024, batch_size=64, n_epochs=10, learning_rate=1e-3,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
)

CONFIGS = {
    "sb3":        "1. SB3 PPO + MLP",
    "custom_mlp": "2. Custom PPO + MLP (control)",
    "spatial":    "3. Custom PPO + spatial net",
}


def env_dims():
    """Input neurons = observation size; output neurons = one per action, plus a
    value neuron when the spatial net also serves as the critic."""
    env = gym.make(ENV_ID)
    n_in, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()
    n_out = n_actions + (1 if custom.CRITIC_MODE == "shared" else 0)
    return n_in, n_out


# ──────────────────────────────────────────────
# Size matching
# ──────────────────────────────────────────────
def sb3_param_counts():
    """Trainable parameters in SB3's PPO MlpPolicy, split into actor and critic.
    The spatial net replaces the actor only, so the actor count is the target."""
    env = make_vec_env(ENV_ID, n_envs=1, seed=0)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu", **MATCHED_HPARAMS)
    actor = critic = 0
    for name, p in model.policy.named_parameters():
        if not p.requires_grad:
            continue
        if "value_net" in name:
            critic += p.numel()
        else:                       # mlp_extractor.policy_net, action_net
            actor += p.numel()
    env.close()
    return actor, critic


def spatial_param_count(n_hidden, seed, n_in, n_out):
    """Effective trainable parameters: existing connections + biases.
    (Masked-out entries of the weight matrices never change, so they don't count.)"""
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, comp = custom.make_positions(custom.GENOME, n_hidden, n_in, n_out, rng)
    net = custom.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS, comp=comp)
    n_conn = sum(int(getattr(net, "M_" + k).sum().item()) for k in ("ih", "hh", "ho", "io"))
    return n_conn + net.b_h.numel() + net.b_o.numel()


def calibrate_n_hidden(target, seeds, n_in, n_out):
    """Hidden size whose mean effective parameter count (over the given seeds)
    is closest to the target."""
    best_n, best_count = None, None
    for n in range(16, 1025, 4):
        count = np.mean([spatial_param_count(n, s, n_in, n_out) for s in seeds])
        if best_n is None or abs(count - target) < abs(best_count - target):
            best_n, best_count = n, count
        if count > target:            # count grows with n, so we can stop here
            break
    return best_n, best_count


# ──────────────────────────────────────────────
# Curve metrics
# ──────────────────────────────────────────────
def mean100(returns):
    """Running mean over the last 100 episodes, one value per episode."""
    c = np.concatenate([[0.0], np.cumsum(returns)])
    idx = np.arange(len(returns))
    lo = np.maximum(0, idx - 99)
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


def curve_metrics(curve):
    """steps-to-threshold and mean-100 at each checkpoint, from (step, return) pairs."""
    steps = np.array([c[0] for c in curve], dtype=float)
    rets = np.array([c[1] for c in curve], dtype=float)
    m100 = mean100(rets)
    full = np.arange(len(rets)) >= 99          # a full 100-episode window exists

    out = {"episodes": len(rets), "mean_return_over_training": float(rets.mean())}
    for thr in THRESHOLDS:
        hit = np.nonzero(full & (m100 >= thr))[0]
        out[f"steps_to_{thr}"] = float(steps[hit[0]]) if len(hit) else None
    for cp in CHECKPOINTS:
        before = np.nonzero(steps <= cp)[0]
        out[f"mean100_at_{cp}"] = float(m100[before[-1]]) if len(before) else None
    return out


# ──────────────────────────────────────────────
# Runners
# ──────────────────────────────────────────────
class CurveCallback(BaseCallback):
    """Records (env step, episode return) for every finished episode."""

    def __init__(self):
        super().__init__()
        self.curve = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:              # added by the Monitor wrapper
                self.curve.append((self.num_timesteps, float(info["episode"]["r"])))
        return True


def run_sb3(seed):
    env = make_vec_env(ENV_ID, n_envs=1, seed=seed)
    if custom.OBS_NORM:
        # Same preprocessing as the custom runs: running mean/std on observations,
        # rewards left alone. Monitor sits inside, so logged returns stay raw.
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=custom.OBS_CLIP)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **MATCHED_HPARAMS)
    cb = CurveCallback()
    t0 = time.perf_counter()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    elapsed = time.perf_counter() - t0
    env.close()
    return {"curve": cb.curve, "steps": model.num_timesteps, "time": elapsed}


def run_custom(seed, n_hidden, policy_mode):
    if not hasattr(custom, "ENV_ID"):
        raise RuntimeError("spatial_net_cartpole_ppo.py is outdated (no ENV_ID).")
    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.SOLVE_SCORE = SOLVE_SCORE
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.STOP_ON_SOLVE = False          # always use the full budget
    custom.N_HIDDEN = n_hidden
    custom.POLICY_MODE = policy_mode
    custom.plot_network = lambda *args, **kwargs: None
    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0
    if result.get("env") != ENV_ID:
        raise RuntimeError(f"Trained on {result.get('env')!r}, expected {ENV_ID!r}")
    if result.get("policy") != policy_mode:
        raise RuntimeError(f"Trained a {result.get('policy')!r} policy, expected {policy_mode!r}")
    return {"curve": result["curve"], "steps": result["steps"], "time": elapsed}


def init_worker():
    torch.set_num_threads(1)


def run_task(config, seed, n_hidden):
    """Runs one (config, seed) pair in a worker process. Module globals set in the
    parent aren't guaranteed to reach workers, so n_hidden is passed explicitly."""
    if config == "sb3":
        result = run_sb3(seed)
    elif config == "custom_mlp":
        result = run_custom(seed, n_hidden, policy_mode="mlp")
    else:
        result = run_custom(seed, n_hidden, policy_mode="spatial")
    result.update(config=config, seed=seed, **curve_metrics(result["curve"]))
    return result


def available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def to_jsonable(obj):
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


def median_or_none(values):
    present = [v for v in values if v is not None]
    return float(np.median(present)) if present else None


def fmt(value, width=9):
    return f"{value:>{width},.0f}" if value is not None else f"{'n/a':>{width}}"


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    n_in, n_out = env_dims()
    target, sb3_critic = sb3_param_counts()
    n_hidden, n_params = calibrate_n_hidden(target, SEEDS, n_in, n_out)

    tasks = [(config, seed) for config in CONFIGS for seed in SEEDS]
    n_workers = N_WORKERS or min(len(tasks), available_cores())

    header = [
        f"Environment: {ENV_ID}, full budget {TOTAL_STEPS:,} steps, seeds {SEEDS}",
        f"SB3 MLP actor: {target:,} parameters | critic: {sb3_critic:,} "
        f"(the custom MLP control uses the same {custom.POLICY_WIDTH}-{custom.POLICY_WIDTH} shape)",
        f"Spatial policy: N_HIDDEN = {n_hidden} -> ~{n_params:,.0f} effective parameters "
        f"(mean over seeds); critic = " + (
            "the same spatial net (shared body, extra value neuron)"
            if custom.CRITIC_MODE == "shared"
            else f"separate {custom.CRITIC_WIDTH}x{custom.CRITIC_WIDTH} tanh MLP"),
        f"Interface: projection zones, radius {base.RADIUS}, min degree {base.MIN_DEGREE} | "
        f"hidden kernel: p_max {base.P_MAX}, length scale {base.LENGTH_SCALE} | "
        f"divisive norm: {base.DIVISIVE_NORM}",
        f"Recurrent steps: {custom.N_STEPS} | observation normalisation: "
        f"{custom.OBS_NORM} (clip {custom.OBS_CLIP}), applied to both methods",
        "PPO: " + ", ".join(f"{k}={v}" for k, v in MATCHED_HPARAMS.items()),
    ]
    print("\n".join(header))
    print(f"\nRunning {len(tasks)} runs on {n_workers} worker processes\n", flush=True)

    all_results = {config: {} for config in CONFIGS}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_task, config, seed, n_hidden): (config, seed)
                   for config, seed in tasks}
        for future in as_completed(futures):
            config, seed = futures[future]
            r = future.result()
            print(f"[done] {CONFIGS[config]} | seed {seed}: "
                  f"final mean-100 = {r[f'mean100_at_{CHECKPOINTS[-1]}']:.1f}, "
                  f"{r['episodes']} episodes, {r['time']:.1f} s", flush=True)
            all_results[config][seed] = r

    lines = header + ["", "=" * 74, "SUMMARY (medians over seeds)", ""]
    summary = []
    for config, label in CONFIGS.items():
        runs = [all_results[config][s] for s in SEEDS]
        lines.append(label)
        lines.append("  steps to mean-100 >= " + " | ".join(
            f"{thr}: {fmt(median_or_none([r[f'steps_to_{thr}'] for r in runs]))}"
            for thr in THRESHOLDS))
        lines.append("  mean-100 at " + " | ".join(
            f"{cp/1000:g}k: {fmt(median_or_none([r[f'mean100_at_{cp}'] for r in runs]), 6)}"
            for cp in CHECKPOINTS))
        lines.append(f"  mean return over training: "
                     f"{np.median([r['mean_return_over_training'] for r in runs]):.1f}")
        lines.append(f"  median time {np.median([r['time'] for r in runs]):.1f} s "
                     f"for {TOTAL_STEPS:,} steps")
        lines.append("")
        summary.append({
            "config": label,
            "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs],
        })

    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(RESULTS_DIR, f"compare_ppo_{stamp}")
    with open(out_base + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(out_base + ".json", "w", encoding="utf-8") as f:
        json.dump({
            "setup": {
                "env_id": ENV_ID, "total_steps": TOTAL_STEPS, "seeds": SEEDS,
                "thresholds": THRESHOLDS, "checkpoints": CHECKPOINTS,
                "sb3_actor_params": target, "sb3_critic_params": sb3_critic,
                "spatial_n_hidden": n_hidden, "spatial_effective_params": n_params,
                "critic_mode": custom.CRITIC_MODE,
                "obs_norm": custom.OBS_NORM, "obs_clip": custom.OBS_CLIP,
                "ppo": MATCHED_HPARAMS,
                "network": {"radius": base.RADIUS, "min_degree": base.MIN_DEGREE,
                            "length_scale": base.LENGTH_SCALE, "p_max": base.P_MAX,
                            "divisive_norm": base.DIVISIVE_NORM,
                            "pool_sigma": base.POOL_SIGMA, "norm_sigma": base.NORM_SIGMA,
                            "n_steps": custom.N_STEPS},
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            },
            "results": summary,
            "curves": {config: {str(s): all_results[config][s]["curve"] for s in SEEDS}
                       for config in CONFIGS},
        }, f, indent=2, default=to_jsonable)
    print(f"Saved {out_base}.txt and {out_base}.json")
