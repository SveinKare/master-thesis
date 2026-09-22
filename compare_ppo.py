"""
Compare PPO variants on CartPole-v1 over several seeds
======================================================
  1. SB3 PPO, MLP policy, SB3 default hyperparameters
  2. SB3 PPO, MLP policy, hyperparameters matched to the custom script
  3. Custom PPO, spatial network (spatial_net_cartpole_ppo.py)

All runs stop when the mean return over the last 100 episodes >= 475,
or when the step budget runs out.

Requires spatial_net_cartpole.py and spatial_net_cartpole_ppo.py in the same folder.

Dependencies:
    pip install "stable-baselines3>=2.0" gymnasium torch numpy matplotlib
"""

import contextlib
import io
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

import spatial_net_cartpole_ppo as custom

SEEDS       = [0, 1, 2, 3, 4]
TOTAL_STEPS = 200_000
SOLVE_SCORE = 475

# Same values as in spatial_net_cartpole_ppo.py
MATCHED_HPARAMS = dict(
    n_steps=1024, batch_size=64, n_epochs=10, learning_rate=1e-3,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
)

# CartPole: 4 observations; 2 action logits + 1 value neuron
N_IN, N_OUT = 4, 3


# ──────────────────────────────────────────────
# Size matching
# ──────────────────────────────────────────────
def sb3_param_count():
    """Trainable parameters in SB3's default PPO MlpPolicy (actor + critic)."""
    env = make_vec_env("CartPole-v1", n_envs=1, seed=0)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    n = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    env.close()
    return n


def spatial_param_count(n_hidden, seed):
    """Effective trainable parameters: existing connections + biases.
    (Masked-out entries of the weight matrices never change, so they don't count.)"""
    rng = np.random.default_rng(seed)   # same seeding as custom.train()
    in_pos, hid_pos, out_pos, _ = custom.make_positions(custom.GENOME, n_hidden, N_IN, N_OUT, rng)
    net = custom.SpatialNet(in_pos, hid_pos, out_pos, rng, custom.N_STEPS)
    n_conn = sum(int(getattr(net, "M_" + k).sum().item()) for k in ("ih", "hh", "ho", "io"))
    return n_conn + net.b_h.numel() + net.b_o.numel()


def calibrate_n_hidden(target, seeds):
    """Hidden size whose mean effective parameter count (over the given seeds)
    is closest to the target."""
    best_n, best_count = None, None
    for n in range(16, 1025, 4):
        count = np.mean([spatial_param_count(n, s) for s in seeds])
        if best_n is None or abs(count - target) < abs(best_count - target):
            best_n, best_count = n, count
        if count > target:            # count grows with n, so we can stop here
            break
    return best_n, best_count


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


def run_sb3(seed, hparams):
    env = make_vec_env("CartPole-v1", n_envs=1, seed=seed)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **hparams)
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
    custom.SEED = seed
    custom.TOTAL_STEPS = TOTAL_STEPS
    custom.plot_network = lambda *args, **kwargs: None   # don't count plotting time
    with contextlib.redirect_stdout(io.StringIO()):     # silence per-rollout prints
        t0 = time.perf_counter()
        result = custom.train()
        elapsed = time.perf_counter() - t0
    result["time"] = elapsed
    return result


def summarise(name, results):
    steps = [r["steps"] if r["solved"] else TOTAL_STEPS for r in results]
    n_solved = sum(r["solved"] for r in results)
    per_seed = ", ".join(
        f"{r['steps']:>7d}" if r["solved"] else f">{TOTAL_STEPS}" for r in results
    )
    times = [r["time"] for r in results]
    per_seed_time = ", ".join(f"{t:>7.1f}" for t in times)
    print(f"{name}")
    print(f"  solved {n_solved}/{len(results)} | median steps {np.median(steps):,.0f} "
          f"(unsolved counted as {TOTAL_STEPS:,})")
    print(f"  per seed steps:    {per_seed}")
    print(f"  median time {np.median(times):.1f} s | total time {sum(times):.1f} s")
    print(f"  per seed time (s): {per_seed_time}\n")


if __name__ == "__main__":
    target = sb3_param_count()
    n_hidden, n_params = calibrate_n_hidden(target, SEEDS)
    custom.N_HIDDEN = n_hidden          # train() reads N_HIDDEN from the custom module
    print(f"SB3 MLP (actor + critic): {target:,} trainable parameters")
    print(f"Spatial net: N_HIDDEN = {n_hidden} -> ~{n_params:,.0f} effective parameters "
          f"(mean over seeds)\n")

    configs = {
        "1. SB3 PPO + MLP (default hparams)": lambda s: run_sb3(s, {}),
        "2. SB3 PPO + MLP (matched hparams)": lambda s: run_sb3(s, MATCHED_HPARAMS),
        "3. Custom PPO + spatial net":        run_custom,
    }

    all_results = {}
    for name, fn in configs.items():
        all_results[name] = []
        for seed in SEEDS:
            print(f"Running {name} | seed {seed} ...", flush=True)
            r = fn(seed)
            status = "solved" if r["solved"] else "NOT solved"
            print(f"  {status}: {r['steps']:,} steps, {r['episodes']} episodes, "
                  f"{r['time']:.1f} s")
            all_results[name].append(r)
        print()

    print("=" * 60)
    print("SUMMARY (env steps and wall-clock training time)\n")
    for name, results in all_results.items():
        summarise(name, results)
