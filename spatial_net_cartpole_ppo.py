"""
PPO on the spatially embedded network (CartPole-v1)
===================================================
Reuses the network from spatial_net_cartpole.py (must be in the same folder).

Changes vs. the REINFORCE version:
  - One extra fixed output neuron outputs V(s), so the spatial network is a
    shared-body actor-critic (last output = value, the others = action logits).
  - Training uses fixed-size rollouts, GAE advantages, and several epochs of
    clipped-surrogate updates per rollout.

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
TOTAL_STEPS = 200_000   # env step budget
ROLLOUT     = 1024      # steps collected per update
EPOCHS      = 10        # passes over each rollout
MINIBATCH   = 64
LR          = 1e-3
GAMMA       = 0.99
GAE_LAMBDA  = 0.95
CLIP        = 0.2       # PPO clip range
VF_COEF     = 0.5       # weight of value loss
ENT_COEF    = 0.01      # entropy bonus (keeps exploring)
ENV_ID      = "CartPole-v1"   # overridden by compare_ppo.py
SOLVE_SCORE = 475


def policy_value(net, obs):
    """Split the network's outputs into action logits and a state value."""
    out = net(obs)
    return out[:, :-1], out[:, -1]


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def train():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    env = gym.make(ENV_ID)
    n_in = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # n_actions + 1 outputs: action logits + one value neuron
    in_pos, hid_pos, out_pos, comp = make_positions(GENOME, N_HIDDEN, n_in, n_actions + 1, rng)
    net = SpatialNet(in_pos, hid_pos, out_pos, rng, N_STEPS)

    report(net)
    try:
        plot_network(net, in_pos, hid_pos, out_pos, comp, path="network_ppo.png")
    except ImportError:
        print("matplotlib not installed; skipping plot\n")

    opt = torch.optim.Adam(net.parameters(), lr=LR)

    obs, _ = env.reset(seed=SEED)
    ep_return, episodes, total_steps = 0.0, 0, 0
    scores = deque(maxlen=100)
    solved = False

    while total_steps < TOTAL_STEPS and not solved:
        # ── 1. Collect a rollout ──────────────────
        b_obs, b_act, b_logp, b_rew, b_done, b_val = [], [], [], [], [], []

        for _ in range(ROLLOUT):
            with torch.no_grad():
                logits, value = policy_value(net, to_tensor(obs).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            ep_return += reward
            total_steps += 1

            # Time-limit truncation is not a real failure: bootstrap from V(next_obs)
            if truncated and not terminated:
                with torch.no_grad():
                    _, v_next = policy_value(net, to_tensor(next_obs).unsqueeze(0))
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
                ep_return = 0.0
                obs, _ = env.reset()

                if len(scores) == 100 and np.mean(scores) >= SOLVE_SCORE:
                    solved = True
                    break

        if solved:
            break

        # ── 2. GAE advantages ─────────────────────
        with torch.no_grad():
            _, last_val = policy_value(net, to_tensor(obs).unsqueeze(0))
        last_val = last_val.item()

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
                logits, values = policy_value(net, O[mb])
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
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        mean = np.mean(scores) if scores else 0.0
        print(f"Steps {total_steps:7d} | episodes {episodes:5d} | mean-100 {mean:6.1f}")

    if solved:
        print(f"\nSolved after {episodes} episodes / {total_steps} env steps "
              f"(mean-100 = {np.mean(scores):.1f})")
    else:
        print(f"\nNot solved within {TOTAL_STEPS} steps (mean-100 = {np.mean(scores):.1f})")

    env.close()
    return {"solved": solved, "episodes": episodes, "steps": total_steps, "env": ENV_ID}


if __name__ == "__main__":
    train()
