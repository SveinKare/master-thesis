"""
PPO on the spatially embedded network (feedforward or recurrent policies)
=========================================================================
Reuses the network from spatial_net_cartpole.py (must be in the same folder).

POLICY_MODE picks the policy network:
  "spatial" - the spatial net (default). With RECURRENT = True its hidden state
              persists across environment steps (reset only between episodes),
              so it can remember; with False it restarts from zero every step.
  "mlp"     - SB3-style MLP actor (64-64 tanh, orthogonal init, output gain 0.01).
              Feedforward control: same training code, no memory.
  "gru"     - a GRU policy (GRU_WIDTH units + linear head). Memory control: the
              standard recurrent architecture, in the same training code.

CRITIC_MODE picks where the value function lives:
  "mlp"    - separate MLP critic (SB3's default shape), sharing nothing with the
             policy. Andrychowicz et al. (ICLR 2021) recommend no shared layers.
  "shared" - the spatial net gets one extra output neuron carrying V(s).
             Only for feedforward spatial policies.

MASK_VELOCITIES removes the velocity components from what the POLICY sees,
which turns CartPole and LunarLander into memory tasks: velocity has to be
inferred from earlier observations. With PRIVILEGED_CRITIC the MLP critic still
sees the full observation (an "asymmetric" critic, a common technique for
partially observable tasks). That is legitimate because the critic is training
scaffolding and is never used to act; only the policy has to cope with the
missing information.

Recurrent policies are trained with truncated backpropagation through time:
each rollout is split into sequences of SEQ_LEN steps, every sequence starts
from the hidden state recorded during the rollout, and the state is reset
where an episode began.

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
    build_network, report, plot_network,
)

# ──────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────
SEED          = 0
ENV_ID        = "CartPole-v1"   # overridden by the experiment scripts
SOLVE_SCORE   = 475
TOTAL_STEPS   = 200_000         # env step budget
STOP_ON_SOLVE = True            # experiment scripts set this False to use the full budget

# PPO
ROLLOUT     = 1024      # steps collected per update
EPOCHS      = 10        # passes over each rollout
MINIBATCH   = 64        # steps per minibatch
LR          = 1e-3
GAMMA       = 0.99
GAE_LAMBDA  = 0.95
CLIP        = 0.2       # PPO clip range
VF_COEF     = 0.5       # weight of value loss
ENT_COEF    = 0.01      # entropy bonus (keeps exploring)

# Networks
POLICY_MODE  = "spatial"  # "spatial", "mlp" (feedforward control) or "gru" (memory control)
RECURRENT    = False      # spatial policy only: keep the hidden state across steps
POLICY_WIDTH = 64         # MLP policy hidden width
GRU_WIDTH    = 16         # GRU policy hidden units
CRITIC_MODE  = "mlp"      # "mlp" (separate MLP critic) or "shared" (extra output neuron)
CRITIC_WIDTH = 64         # MLP critic hidden width
SEQ_LEN      = 16         # recurrent policies: steps per training sequence

# Observations
OBS_NORM          = True    # normalise observations with running mean/std
OBS_CLIP          = 10.0    # clip normalised observations to +/- this
MASK_VELOCITIES   = False   # hide velocity components from the policy (memory task)
PRIVILEGED_CRITIC = True    # the MLP critic sees the full observation anyway

# Velocity components of each observation (dropped when MASK_VELOCITIES is on)
VELOCITY_INDICES = {
    "CartPole-v1":    [1, 3],       # cart velocity, pole angular velocity
    "LunarLander-v3": [2, 3, 5],    # x velocity, y velocity, angular velocity
    "LunarLander-v2": [2, 3, 5],
}


def policy_obs_indices(env_id, n_obs):
    """Which observation components the policy sees."""
    if not MASK_VELOCITIES:
        return list(range(n_obs))
    if env_id not in VELOCITY_INDICES:
        raise ValueError(f"No velocity indices defined for {env_id!r}")
    drop = set(VELOCITY_INDICES[env_id])
    return [i for i in range(n_obs) if i not in drop]


# ──────────────────────────────────────────────
# Observation normalisation
# ──────────────────────────────────────────────
class RunningMeanStd:
    """Online mean/variance per observation dimension (Welford's algorithm).
    The same scheme SB3's VecNormalize uses. Statistics come from whatever the
    policy has visited, so they keep shifting as behaviour changes."""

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
# Networks
# ──────────────────────────────────────────────
def orthogonal_linear(in_f, out_f, gain):
    lin = nn.Linear(in_f, out_f)
    nn.init.orthogonal_(lin.weight, gain=gain)
    nn.init.zeros_(lin.bias)
    return lin


def make_mlp(n_in, n_out, width, out_gain):
    """64-64 tanh MLP with SB3's initialisation: orthogonal weights, gain sqrt(2)
    on hidden layers and `out_gain` on the output layer, zero biases.
    SB3 uses out_gain = 0.01 for the actor and 1.0 for the critic."""
    return nn.Sequential(
        orthogonal_linear(n_in, width, np.sqrt(2)), nn.Tanh(),
        orthogonal_linear(width, width, np.sqrt(2)), nn.Tanh(),
        orthogonal_linear(width, n_out, out_gain),
    )


def make_critic(n_in, width=CRITIC_WIDTH):
    return make_mlp(n_in, 1, width, out_gain=1.0)


class GRUPolicy(nn.Module):
    """Memory control: one GRU layer followed by a linear action head."""

    def __init__(self, n_in, n_actions, width):
        super().__init__()
        self.width = width
        self.cell = nn.GRUCell(n_in, width)
        self.head = orthogonal_linear(width, n_actions, 0.01)

    def forward(self, x, h):
        h = self.cell(x, h)
        return self.head(h), h


def policy_param_count(n_in, n_actions):
    """Trainable parameters of the MLP or GRU policy (for size matching/reporting)."""
    if POLICY_MODE == "mlp":
        net = make_mlp(n_in, n_actions, POLICY_WIDTH, out_gain=0.01)
    elif POLICY_MODE == "gru":
        net = GRUPolicy(n_in, n_actions, GRU_WIDTH)
    else:
        raise ValueError("Use spatial_net_cartpole.net_summary for the spatial policy")
    return sum(p.numel() for p in net.parameters())


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


# ──────────────────────────────────────────────
# Training (PPO)
# ──────────────────────────────────────────────
def train():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    if POLICY_MODE not in ("spatial", "mlp", "gru"):
        raise ValueError(f"Unknown POLICY_MODE {POLICY_MODE!r}")
    stateful = POLICY_MODE == "gru" or (POLICY_MODE == "spatial" and RECURRENT)
    shared = CRITIC_MODE == "shared"
    if shared and (POLICY_MODE != "spatial" or stateful):
        raise ValueError("CRITIC_MODE='shared' needs a feedforward spatial policy")

    env = gym.make(ENV_ID)
    n_obs = env.observation_space.shape[0]
    n_actions = env.action_space.n
    keep = policy_obs_indices(ENV_ID, n_obs)          # what the policy sees
    n_pol = len(keep)
    n_critic_in = n_obs if PRIVILEGED_CRITIC else n_pol

    # ── Policy ──
    if POLICY_MODE == "spatial":
        n_out = n_actions + (1 if shared else 0)       # shared: last output neuron is V(s)
        net, in_pos, hid_pos, out_pos, comp = build_network(
            GENOME, N_HIDDEN, n_pol, n_out, rng, N_STEPS)
        state_size = N_HIDDEN
        report(net)
        try:
            plot_network(net, in_pos, hid_pos, out_pos, comp, path="network_ppo.png")
        except ImportError:
            print("matplotlib not installed; skipping plot\n")
        if stateful:
            def act(x, h):
                return net(x, h0=h, return_state=True)
        else:
            def act(x, h):
                return net(x), None
    elif POLICY_MODE == "mlp":
        net = make_mlp(n_pol, n_actions, POLICY_WIDTH, out_gain=0.01)
        state_size = 0

        def act(x, h):
            return net(x), None
    else:
        net = GRUPolicy(n_pol, n_actions, GRU_WIDTH)
        state_size = GRU_WIDTH

        def act(x, h):
            return net(x, h)

    critic = None if shared else make_critic(n_critic_in)

    def split(out):
        """Policy output -> (logits, value from the shared neuron or None)."""
        return (out[:, :n_actions], out[:, -1]) if shared else (out, None)

    def value_of(x_pol, x_critic, shared_value):
        return shared_value if shared else critic(x_critic).squeeze(-1)

    params = list(net.parameters()) + (list(critic.parameters()) if critic is not None else [])
    opt = torch.optim.Adam(params, lr=LR)

    # ── Observation preprocessing ──
    obs_rms = RunningMeanStd(n_obs) if OBS_NORM else None

    def prep(raw):
        """Raw observation -> (policy input, critic input), both normalised."""
        if obs_rms is not None:
            obs_rms.update(raw)
            full = obs_rms.normalize(raw)
        else:
            full = np.asarray(raw, dtype=np.float32)
        return full[keep], (full if PRIVILEGED_CRITIC else full[keep])

    raw, _ = env.reset(seed=SEED)
    x_pol, x_crit = prep(raw)
    h = torch.zeros(1, state_size) if stateful else None
    episode_start = 1.0

    ep_return, episodes, total_steps = 0.0, 0, 0
    scores = deque(maxlen=100)
    curve = []          # (env step, episode return) for every finished episode
    solved_at = None
    stop = False

    while total_steps < TOTAL_STEPS and not stop:
        # ── 1. Collect a rollout ──────────────────
        b = {k: [] for k in ("pol", "crit", "act", "logp", "rew", "done", "val", "h", "start")}

        for _ in range(ROLLOUT):
            with torch.no_grad():
                out, h_next = act(to_tensor(x_pol).unsqueeze(0), h)
                logits, v_shared = split(out)
                value = value_of(None, to_tensor(x_crit).unsqueeze(0), v_shared)
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_raw, reward, terminated, truncated, _ = env.step(action.item())
            next_pol, next_crit = prep(next_raw)
            ep_return += reward
            total_steps += 1

            # Time-limit truncation is not a real failure: bootstrap from V(next_obs)
            if truncated and not terminated:
                with torch.no_grad():
                    if shared:
                        v_next = split(act(to_tensor(next_pol).unsqueeze(0), None)[0])[1]
                    else:
                        v_next = critic(to_tensor(next_crit).unsqueeze(0)).squeeze(-1)
                reward += GAMMA * v_next.item()

            b["pol"].append(x_pol)
            b["crit"].append(x_crit)
            b["act"].append(action.item())
            b["logp"].append(dist.log_prob(action).item())
            b["rew"].append(reward)
            b["done"].append(float(terminated or truncated))
            b["val"].append(value.item())
            b["start"].append(episode_start)
            if stateful:
                b["h"].append(h.squeeze(0).numpy().copy())   # state the step started from

            x_pol, x_crit, h, episode_start = next_pol, next_crit, h_next, 0.0
            if terminated or truncated:
                episodes += 1
                scores.append(ep_return)
                curve.append((total_steps, ep_return))
                ep_return = 0.0
                raw, _ = env.reset()
                x_pol, x_crit = prep(raw)
                h = torch.zeros(1, state_size) if stateful else None
                episode_start = 1.0

                if solved_at is None and len(scores) == 100 and np.mean(scores) >= SOLVE_SCORE:
                    solved_at = total_steps
                    if STOP_ON_SOLVE:
                        stop = True
                        break

        if stop:
            break

        # ── 2. GAE advantages ─────────────────────
        with torch.no_grad():
            if shared:
                last_val = split(act(to_tensor(x_pol).unsqueeze(0), None)[0])[1].item()
            else:
                last_val = critic(to_tensor(x_crit).unsqueeze(0)).item()

        n = len(b["rew"])
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_v = last_val if t == n - 1 else b["val"][t + 1]
            not_done = 1.0 - b["done"][t]
            delta = b["rew"][t] + GAMMA * next_v * not_done - b["val"][t]
            gae = delta + GAMMA * GAE_LAMBDA * not_done * gae
            adv[t] = gae
        returns = adv + np.array(b["val"], dtype=np.float32)

        O_POL, O_CRIT = to_tensor(b["pol"]), to_tensor(b["crit"])
        A = torch.as_tensor(b["act"], dtype=torch.long)
        LOGP_OLD, ADV, RET = to_tensor(b["logp"]), to_tensor(adv), to_tensor(returns)

        def ppo_loss(logits, values, idx):
            """Clipped PPO loss on the samples `idx` (flat step indices)."""
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(A[idx])
            mb_adv = ADV[idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            ratio = torch.exp(new_logp - LOGP_OLD[idx])
            policy_loss = -torch.min(ratio * mb_adv,
                                     torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * mb_adv).mean()
            value_loss = ((values - RET[idx]) ** 2).mean()
            return policy_loss + VF_COEF * value_loss - ENT_COEF * dist.entropy().mean()

        def step_optimizer(loss):
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()

        # ── 3. PPO updates ────────────────────────
        if not stateful:
            for _ in range(EPOCHS):
                idx_all = rng.permutation(n)
                for start in range(0, n, MINIBATCH):
                    idx = torch.as_tensor(idx_all[start:start + MINIBATCH])
                    logits, v_shared = split(act(O_POL[idx], None)[0])
                    values = v_shared if shared else critic(O_CRIT[idx]).squeeze(-1)
                    step_optimizer(ppo_loss(logits, values, idx))
        else:
            # Truncated BPTT over sequences of SEQ_LEN steps
            n_seq = n // SEQ_LEN
            used = n_seq * SEQ_LEN
            H0 = to_tensor(np.array(b["h"][:used]).reshape(n_seq, SEQ_LEN, -1)[:, 0])
            STARTS = to_tensor(np.array(b["start"][:used]).reshape(n_seq, SEQ_LEN))
            seq_per_mb = max(1, MINIBATCH // SEQ_LEN)
            for _ in range(EPOCHS):
                order = rng.permutation(n_seq)
                for start in range(0, n_seq, seq_per_mb):
                    seqs = torch.as_tensor(order[start:start + seq_per_mb])
                    hh = H0[seqs]
                    logits_t = []
                    for t in range(SEQ_LEN):
                        hh = hh * (1.0 - STARTS[seqs, t]).unsqueeze(-1)   # reset at episode start
                        step_idx = seqs * SEQ_LEN + t
                        out, hh = act(O_POL[step_idx], hh)
                        logits_t.append(out)
                    idx = (seqs.unsqueeze(1) * SEQ_LEN + torch.arange(SEQ_LEN)).reshape(-1)
                    logits = torch.stack(logits_t, dim=1).reshape(len(idx), -1)
                    values = critic(O_CRIT[idx]).squeeze(-1)
                    step_optimizer(ppo_loss(logits, values, idx))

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
            "policy": POLICY_MODE, "recurrent": stateful, "masked": MASK_VELOCITIES,
            "curve": curve}


if __name__ == "__main__":
    train()
