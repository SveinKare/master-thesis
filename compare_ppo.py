"""
Compare PPO + MLP (SB3) vs. PPO + spatial net (custom) on LunarLander
=====================================================================
  1. SB3 PPO, MLP policy, hyperparameters matched to the custom script
  2. Custom PPO, spatial network (spatial_net_cartpole_ppo.py),
     sized to roughly the same number of trainable parameters

All runs stop when the mean return over the last 100 episodes >= SOLVE_SCORE,
or when the step budget runs out.

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py in the same folder.

Dependencies:
    pip install "stable-baselines3>=2.0" "gymnasium[box2d]" torch numpy matplotlib
"""

import os

# These runs are CPU-only. Hide the GPU *before* torch is imported, otherwise
# recent PyTorch versions still create a CUDA context in every worker process
# (via Adam's graph-capture check), which fails when 10 processes do it at once.
# Worker processes inherit this environment variable.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import io
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

import spatial_net_cartpole as base          # network settings (RADIUS, LENGTH_SCALE, ...)
import spatial_net_cartpole_ppo as custom

ENV_ID      = "LunarLander-v3"   # use "LunarLander-v2" on gymnasium < 1.0
SOLVE_SCORE = 200
SEEDS       = [0, 1, 2, 3, 4]
TOTAL_STEPS = 1_000_000
N_WORKERS   = None   # parallel runs; None = one per available core (capped at number of runs)

# Same values as in spatial_net_cartpole_ppo.py
MATCHED_HPARAMS = dict(
    n_steps=1024, batch_size=64, n_epochs=10, learning_rate=1e-3,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
)


def env_dims():
    """Input neurons = observation size; output neurons = actions + 1 value neuron."""
    env = gym.make(ENV_ID)
    n_in, n_out = env.observation_space.shape[0], env.action_space.n + 1
    env.close()
    return n_in, n_out


# ──────────────────────────────────────────────
# Size matching
# ──────────────────────────────────────────────
def sb3_param_count():
    """Trainable parameters in SB3's PPO MlpPolicy (actor + critic)."""
    env = make_vec_env(ENV_ID, n_envs=1, seed=0)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu", **MATCHED_HPARAMS)
    n = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    env.close()
    return n


def spatial_param_count(n_hidden, seed, n_in, n_out):
    """Effective trainable parameters: existing connections + biases.
    (Masked-out entries of the weight matrices never change, so they don't count.)"""
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, _ = custom.make_positions(custom.GENOME, n_hidden, n_in, n_out, rng)
    net = custom.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS)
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
# Runners
# ──────────────────────────────────────────────
class SolveCallback(BaseCallback):
    """Stops training once the mean of the last 100 episodes reaches SOLVE_SCORE."""

    def __init__(self):
        super().__init__()
        self.scores = []
        self.episodes = 0
        self.solved_at = None

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:                  # added by the Monitor wrapper
                self.episodes += 1
                self.scores.append(info["episode"]["r"])
                if len(self.scores) >= 100 and np.mean(self.scores[-100:]) >= SOLVE_SCORE:
                    self.solved_at = self.num_timesteps
                    return False                   # stop training
        return True


def run_sb3(seed):
    env = make_vec_env(ENV_ID, n_envs=1, seed=seed)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **MATCHED_HPARAMS)
    cb = SolveCallback()
    t0 = time.perf_counter()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    elapsed = time.perf_counter() - t0
    env.close()
    solved = cb.solved_at is not None
    return {"solved": solved, "episodes": cb.episodes,
            "steps": cb.solved_at if solved else model.num_timesteps,
            "time": elapsed}


def run_custom(seed):
    if not hasattr(custom, "ENV_ID"):
        raise RuntimeError(
            "spatial_net_cartpole_ppo.py is outdated: it has no ENV_ID setting, "
            "so it would silently train on CartPole. Replace it with the latest version."
        )
    custom.SEED = seed
    custom.ENV_ID = ENV_ID
    custom.SOLVE_SCORE = SOLVE_SCORE
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.plot_network = lambda *args, **kwargs: None   # don't count plotting time
    with contextlib.redirect_stdout(io.StringIO()):     # silence per-rollout prints
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0
    if result.get("env") != ENV_ID:
        raise RuntimeError(f"Custom run trained on {result.get('env')!r}, expected {ENV_ID!r}")
    result["time"] = elapsed
    return result


# ──────────────────────────────────────────────
# Parallel execution
# ──────────────────────────────────────────────
CONFIGS = {
    "sb3":     "1. SB3 PPO + MLP",
    "spatial": "2. Custom PPO + spatial net",
}


def available_cores():
    """Cores this process may use (respects SLURM/cluster allocations on Linux)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # Windows / macOS
        return os.cpu_count() or 1


def init_worker():
    # One PyTorch thread per process, so parallel runs don't fight over cores
    torch.set_num_threads(1)


def run_task(config, seed, n_hidden):
    """Runs one (config, seed) pair in a worker process.
    Module globals set in the parent aren't guaranteed to reach worker processes,
    so n_hidden is passed explicitly."""
    if config == "sb3":
        result = run_sb3(seed)
    else:
        custom.N_HIDDEN = n_hidden
        result = run_custom(seed)
    result["config"] = config
    result["seed"] = seed
    return result


def summarise(name, results):
    steps = [r["steps"] if r["solved"] else TOTAL_STEPS for r in results]
    times = [r["time"] for r in results]
    n_solved = sum(r["solved"] for r in results)
    per_seed_steps = ", ".join(
        f"{r['steps']:>9,d}" if r["solved"] else f">{TOTAL_STEPS:,}" for r in results
    )
    per_seed_time = ", ".join(f"{t:>9.1f}" for t in times)
    ms_per_1k = [1000 * r["time"] / r["steps"] * 1000 for r in results]

    print(f"{name}")
    print(f"  solved {n_solved}/{len(results)} | median steps {np.median(steps):,.0f} "
          f"(unsolved counted as {TOTAL_STEPS:,})")
    print(f"  per seed steps:    {per_seed_steps}")
    print(f"  median time {np.median(times):.1f} s | total time {sum(times):.1f} s | "
          f"median {np.median(ms_per_1k):.0f} ms per 1k steps")
    print(f"  per seed time (s): {per_seed_time}\n")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    n_in, n_out = env_dims()
    target = sb3_param_count()
    n_hidden, n_params = calibrate_n_hidden(target, SEEDS, n_in, n_out)

    tasks = [(config, seed) for config in CONFIGS for seed in SEEDS]
    n_workers = N_WORKERS or min(len(tasks), available_cores())

    print(f"Environment: {ENV_ID} (solve at mean-100 >= {SOLVE_SCORE})")
    print(f"SB3 MLP (actor + critic): {target:,} trainable parameters")
    print(f"Spatial net: N_HIDDEN = {n_hidden} -> ~{n_params:,.0f} effective parameters "
          f"(mean over seeds)")
    print(f"Interface: projection zones, radius {base.RADIUS}, min degree {base.MIN_DEGREE} | "
          f"hidden kernel: p_max {base.P_MAX}, length scale {base.LENGTH_SCALE}")
    print(f"Running {len(tasks)} runs on {n_workers} worker processes\n", flush=True)

    all_results = {config: {} for config in CONFIGS}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = {pool.submit(run_task, config, seed, n_hidden): (config, seed)
                   for config, seed in tasks}
        for future in as_completed(futures):
            config, seed = futures[future]
            r = future.result()
            status = "solved" if r["solved"] else "NOT solved"
            print(f"[done] {CONFIGS[config]} | seed {seed}: {status}, {r['steps']:,} steps, "
                  f"{r['episodes']} episodes, {r['time']:.1f} s", flush=True)
            all_results[config][seed] = r
    print()

    print("=" * 60)
    print("SUMMARY (env steps and wall-clock training time)\n")
    for config, by_seed in all_results.items():
        summarise(CONFIGS[config], [by_seed[s] for s in SEEDS])
