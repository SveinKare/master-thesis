"""
PPO on the spatially embedded network, with a separate MLP critic
=================================================================
Reuses the network from spatial_net_cartpole.py (must be in the same folder).

POLICY_MODE picks the policy network:
  "spatial" - the spatial net (default)
  "mlp"     - a plain MLP with the same shape and init as SB3's default actor
              (64-64, tanh, orthogonal init, output gain 0.01). This is the
              control condition: it has the baseline's network but this
              script's training code, which separates implementation effects
              from architecture effects.

CRITIC_MODE picks where the value function lives:
  "mlp"    - the spatial net is the policy only (outputs = action logits) and the
             value comes from a plain MLP (SB3's default critic shape: 64-64,
             tanh, orthogonal init) sharing no weights with it. Andrychowicz et
             al. (ICLR 2021) recommend a value network with no shared layers.
  "shared" - one spatial net does both: it gets one extra output neuron whose
             value is V(s), so policy and value share the whole body.

Dependencies:
    pip install gymnasium torch numpy matplotlib
"""

from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from spatial_net_cartpole import (
    GENOME, N_HIDDEN, N_STEPS,
    make_positions, SpatialNet, report, plot_network,
)

# ──────────────────────────────────────────────
# PPO hyperparameters
# ──────────────────────────────────────────────
SEED        = 0
ENV_ID      = "CartPole-v1"   # overridden by compare_ppo.py / experiments.py
SOLVE_SCORE = 475
TOTAL_STEPS = 200_000   # env step budget
STOP_ON_SOLVE = True    # compare_ppo.py sets this False to always use the full budget
ROLLOUT     = 1024      # steps collected per update
EPOCHS      = 10        # passes over each rollout
MINIBATCH   = 64
LR          = 1e-3
GAMMA       = 0.99
GAE_LAMBDA  = 0.95
CLIP        = 0.2       # PPO clip range
VF_COEF     = 0.5       # weight of value loss
ENT_COEF    = 0.01      # entropy bonus (keeps exploring)
POLICY_MODE  = "spatial"  # "spatial" (default) or "mlp" (control: SB3-style MLP actor)
POLICY_WIDTH = 64       # MLP policy hidden width (only used when POLICY_MODE = "mlp")
CRITIC_MODE  = "mlp"    # "mlp" (separate MLP critic) or "shared" (extra output neuron)
CRITIC_WIDTH = 64       # MLP critic hidden width
OBS_NORM     = True     # normalise observations with running mean/std
OBS_CLIP     = 10.0     # clip normalised observations to +/- this


# ──────────────────────────────────────────────
# Observation normalisation
# ──────────────────────────────────────────────
class RunningMeanStd:
    """Online mean/variance per observation dimension (Welford's algorithm).
    The same scheme SB3's VecNormalize uses, so both methods see the same
    preprocessing. Statistics come from whatever the policy has visited, so
    they keep shifting as behaviour changes."""

    def __init__(self, n_dims, epsilon=1e-4):
        self.mean = np.zeros(n_dims, dtype=np.float64)
        self.var = np.ones(n_dims, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        delta = x - self.mean
        self.count += 1
        self.mean += delta / self.count
        self.var += (delta * (x - self.mean) - self.var) / self.count

    def normalize(self, x, clip=OBS_CLIP):
        out = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(out, -clip, clip).astype(np.float32)


# ──────────────────────────────────────────────
# MLPs (critic, and the control-condition policy)
# ──────────────────────────────────────────────
def make_mlp(n_in, n_out, width, out_gain):
    """64-64 tanh MLP with SB3's initialisation: orthogonal weights, gain sqrt(2)
    on hidden layers and `out_gain` on the output layer, zero biases.
    SB3 uses out_gain = 0.01 for the actor and 1.0 for the critic."""
    def layer(in_f, out_f, gain):
        lin = nn.Linear(in_f, out_f)
        nn.init.orthogonal_(lin.weight, gain=gain)
        nn.init.zeros_(lin.bias)
        return lin

    return nn.Sequential(
        layer(n_in, width, np.sqrt(2)), nn.Tanh(),
        layer(width, width, np.sqrt(2)), nn.Tanh(),
        layer(width, n_out, out_gain),
    )


def make_critic(n_in, width=CRITIC_WIDTH):
    return make_mlp(n_in, 1, width, out_gain=1.0)


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


# ──────────────────────────────────────────────
# Training (PPO)
# ──────────────────────────────────────────────
def train():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    env = gym.make(ENV_ID)
    n_in = env.observation_space.shape[0]
    n_actions = env.action_space.n

    if POLICY_MODE not in ("spatial", "mlp"):
        raise ValueError(f"Unknown POLICY_MODE {POLICY_MODE!r}")
    shared = CRITIC_MODE == "shared"
    if shared and POLICY_MODE == "mlp":
        raise ValueError("CRITIC_MODE='shared' is only supported with the spatial policy")
    n_out = n_actions + (1 if shared else 0)   # shared: last output neuron is V(s)

    if POLICY_MODE == "spatial":
        in_pos, hid_pos, out_pos, comp = make_positions(GENOME, N_HIDDEN, n_in, n_out, rng)
        net = SpatialNet(in_pos, hid_pos, out_pos, rng, N_STEPS, comp=comp)
    else:
        net = make_mlp(n_in, n_actions, POLICY_WIDTH, out_gain=0.01)
    critic = None if shared else make_critic(n_in)

    def policy_value(obs):
        """Action logits and state value, wherever the value comes from."""
        if shared:
            out = net(obs)
            return out[:, :n_actions], out[:, -1]
        return net(obs), critic(obs).squeeze(-1)

    if POLICY_MODE == "spatial":
        report(net)
        try:
            plot_network(net, in_pos, hid_pos, out_pos, comp, path="network_ppo.png")
        except ImportError:
            print("matplotlib not installed; skipping plot\n")

    params = list(net.parameters())
    if critic is not None:
        params += list(critic.parameters())
    opt = torch.optim.Adam(params, lr=LR)

    obs_rms = RunningMeanStd(n_in) if OBS_NORM else None

    def prep(raw, update=True):
        """Raw observation -> what the networks see."""
        if obs_rms is None:
            return raw
        if update:
            obs_rms.update(raw)
        return obs_rms.normalize(raw)

    raw_obs, _ = env.reset(seed=SEED)
    obs = prep(raw_obs)
    ep_return, episodes, total_steps = 0.0, 0, 0
    scores = deque(maxlen=100)
    curve = []          # (env step, episode return) for every finished episode
    solved_at = None
    stop = False

    while total_steps < TOTAL_STEPS and not stop:
        # ── 1. Collect a rollout ──────────────────
        b_obs, b_act, b_logp, b_rew, b_done, b_val = [], [], [], [], [], []

        for _ in range(ROLLOUT):
            with torch.no_grad():
                logits, value = policy_value(to_tensor(obs).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_raw, reward, terminated, truncated, _ = env.step(action.item())
            next_obs = prep(next_raw)
            ep_return += reward
            total_steps += 1

            # Time-limit truncation is not a real failure: bootstrap from V(next_obs)
            if truncated and not terminated:
                with torch.no_grad():
                    _, v_next = policy_value(to_tensor(next_obs).unsqueeze(0))   # normalised
                reward += GAMMA * v_next.item()

            b_obs.append(obs)
            b_act.append(action.item())
            b_logp.append(dist.log_prob(action).item())
            b_rew.append(reward)
            b_done.append(float(terminated or truncated))
            b_val.append(value.item())

            obs = next_obs
            if terminated or truncated:
                episodes += 1
                scores.append(ep_return)
                curve.append((total_steps, ep_return))
                ep_return = 0.0
                raw_obs, _ = env.reset()
                obs = prep(raw_obs)

                if solved_at is None and len(scores) == 100 and np.mean(scores) >= SOLVE_SCORE:
                    solved_at = total_steps
                    if STOP_ON_SOLVE:
                        stop = True
                        break

        if stop:
            break

        # ── 2. GAE advantages ─────────────────────
        with torch.no_grad():
            _, last_v = policy_value(to_tensor(obs).unsqueeze(0))
        last_val = last_v.item()

        n = len(b_rew)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_v = last_val if t == n - 1 else b_val[t + 1]
            not_done = 1.0 - b_done[t]
            delta = b_rew[t] + GAMMA * next_v * not_done - b_val[t]
            gae = delta + GAMMA * GAE_LAMBDA * not_done * gae
            adv[t] = gae
        returns = adv + np.array(b_val, dtype=np.float32)

        O = to_tensor(b_obs)
        A = torch.as_tensor(b_act, dtype=torch.long)
        LOGP_OLD = to_tensor(b_logp)
        ADV = to_tensor(adv)
        RET = to_tensor(returns)

        # ── 3. Clipped PPO updates ────────────────
        for _ in range(EPOCHS):
            idx = rng.permutation(n)
            for start in range(0, n, MINIBATCH):
                mb = idx[start:start + MINIBATCH]
                logits, values = policy_value(O[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(A[mb])

                mb_adv = ADV[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                ratio = torch.exp(new_logp - LOGP_OLD[mb])
                policy_loss = -torch.min(
                    ratio * mb_adv,
                    torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * mb_adv,
                ).mean()
                value_loss = ((values - RET[mb]) ** 2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()

        mean = np.mean(scores) if scores else 0.0
        print(f"Steps {total_steps:7d} | episodes {episodes:5d} | mean-100 {mean:6.1f}")

    if solved_at is not None:
        print(f"\nReached mean-100 >= {SOLVE_SCORE} at {solved_at} env steps "
              f"({episodes} episodes; final mean-100 = {np.mean(scores):.1f})")
    else:
        print(f"\nNot solved within {TOTAL_STEPS} steps (mean-100 = {np.mean(scores):.1f})")

    env.close()
    return {"solved": solved_at is not None, "solved_at": solved_at,
            "episodes": episodes, "steps": total_steps, "env": ENV_ID,
            "policy": POLICY_MODE, "curve": curve}


if __name__ == "__main__":
    train()
