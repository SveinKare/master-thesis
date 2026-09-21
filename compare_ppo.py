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
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, **hparams)
    cb = SolveCallback()
    model.learn(total_timesteps=TOTAL_STEPS, callback=cb)
    env.close()
    solved = cb.solved_at is not None
    return {"solved": solved, "episodes": cb.episodes,
            "steps": cb.solved_at if solved else model.num_timesteps}


def run_custom(seed):
    custom.SEED = seed
    custom.TOTAL_STEPS = TOTAL_STEPS
    with contextlib.redirect_stdout(io.StringIO()):   # silence per-rollout prints
        return custom.train()


def summarise(name, results):
    steps = [r["steps"] if r["solved"] else TOTAL_STEPS for r in results]
    n_solved = sum(r["solved"] for r in results)
    per_seed = ", ".join(
        f"{r['steps']:>7d}" if r["solved"] else f">{TOTAL_STEPS}" for r in results
    )
    print(f"{name}")
    print(f"  solved {n_solved}/{len(results)} | median steps {np.median(steps):,.0f} "
          f"(unsolved counted as {TOTAL_STEPS:,})")
    print(f"  per seed: {per_seed}\n")


if __name__ == "__main__":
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
            print(f"  {status}: {r['steps']:,} steps, {r['episodes']} episodes")
            all_results[name].append(r)
        print()

    print("=" * 60)
    print("SUMMARY (env steps to solve)\n")
    for name, results in all_results.items():
        summarise(name, results)
