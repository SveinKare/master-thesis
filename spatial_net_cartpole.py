"""
Spatially embedded network (GMM-sampled neurons) + REINFORCE on CartPole-v1
===========================================================================
- Hidden neurons are sampled from a Gaussian (mixture) defined by a "genome".
  The number of dimensions is taken from the genome, so 2D and 3D both work.
- Input and output neurons sit at fixed positions (inputs at x=-1, outputs at x=+1),
  spread along y; any further coordinates are 0.
- Hidden-to-hidden connections are drawn with P = P_MAX * exp(-distance / LENGTH_SCALE).
- Input and output connections use PROJECTION ZONES instead: each interface neuron
  has a target point inside the hidden cloud at its own y (a topographic mapping)
  and connects to every hidden neuron within RADIUS of it, plus its MIN_DEGREE
  nearest ones so nothing can end up disconnected. ZONE_TARGET sets the target's
  x coordinate: "centroid" uses the centre of all hidden neurons (which falls in
  the gap between separated clusters); "nearest_cluster" uses the centre of the
  cluster closest to the interface neuron.
- Hidden-to-hidden connections may form cycles, so the net is run recurrently
  for N_STEPS internal iterations per observation.
- Optional divisive normalisation: each neuron's drive is divided by the pooled
  drive of its spatial neighbours, response = drive / (NORM_SIGMA + pooled).
  Pooling weights fall off as a Gaussian of distance (width POOL_SIGMA), so the
  same geometry that decides the wiring also decides the normalisation pool.
- Topology is fixed after sampling; only weights are trained, with REINFORCE.

Dependencies:
    pip install gymnasium torch numpy matplotlib
"""

from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# ──────────────────────────────────────────────
# Genome (fixed here; this is what evolution would later mutate)
# Each component = one Gaussian; its length sets the number of dimensions.
# Add a second entry to each list to get two clusters.
# ──────────────────────────────────────────────
GENOME = {
    "means":   [[0.0, 0.0]],     # centre of each component
    "stds":    [[0.35, 0.35]],   # per-axis std of each component
    "weights": [1.0],            # mixture weights (normalised automatically)
}

N_HIDDEN     = 48
P_MAX        = 1.0     # hidden-hidden connection probability at distance 0
LENGTH_SCALE = 0.35    # how quickly that probability decays with distance
RADIUS       = 0.35    # projection zone radius for input/output connections
MIN_DEGREE   = 4       # nearest hidden neurons always included in a zone
ZONE_TARGET  = "centroid"   # "centroid" or "nearest_cluster" (see docstring)
N_STEPS      = 4       # recurrent iterations per environment step

DIVISIVE_NORM = True   # divisive normalisation of the hidden drive
POOL_SIGMA    = 0.35   # spatial width of the normalisation pool
NORM_SIGMA    = 1.0    # semi-saturation constant in the denominator

# ──────────────────────────────────────────────
# Training hyperparameters (REINFORCE; the PPO script has its own)
# ──────────────────────────────────────────────
SEED         = 0
LR           = 5e-3
GAMMA        = 0.99
MAX_EPISODES = 1500
SOLVE_SCORE  = 475     # CartPole-v1 solved threshold (mean over 100 episodes)


# ──────────────────────────────────────────────
# Development: genome -> neuron positions -> connection masks
# ──────────────────────────────────────────────
def make_positions(genome, n_hidden, n_in, n_out, rng):
    means = np.array(genome["means"], dtype=float)
    stds = np.array(genome["stds"], dtype=float)
    w = np.array(genome["weights"], dtype=float)
    w /= w.sum()
    dims = means.shape[1]

    in_pos = np.zeros((n_in, dims))
    in_pos[:, 0] = -1.0
    in_pos[:, 1] = np.linspace(-0.6, 0.6, n_in)

    out_pos = np.zeros((n_out, dims))
    out_pos[:, 0] = 1.0
    out_pos[:, 1] = np.linspace(-0.3, 0.3, n_out)

    comp = rng.choice(len(w), size=n_hidden, p=w)   # which cluster each neuron comes from
    hid_pos = rng.normal(means[comp], stds[comp])   # sample a position per neuron
    return in_pos, hid_pos, out_pos, comp


def sample_mask(src, dst, rng, exclude_self=False):
    """Distance-kernel wiring. Returns mask of shape (n_dst, n_src); 1 = src -> dst exists."""
    d = np.linalg.norm(dst[:, None, :] - src[None, :, :], axis=-1)
    p = P_MAX * np.exp(-d / LENGTH_SCALE)
    m = rng.random(p.shape) < p
    if exclude_self:
        np.fill_diagonal(m, False)
    return m.astype(np.float32)


def pool_weights(hid_pos, pool_sigma=None):
    """Row-normalised Gaussian pooling weights over hidden neurons: P[i, j] is how
    much neuron j contributes to the pool that divides neuron i. Includes self."""
    pool_sigma = POOL_SIGMA if pool_sigma is None else pool_sigma
    d = np.linalg.norm(hid_pos[:, None, :] - hid_pos[None, :, :], axis=-1)
    w = np.exp(-(d ** 2) / (2 * pool_sigma ** 2))
    w /= w.sum(axis=1, keepdims=True)
    return w.astype(np.float32)


def zone_targets(iface_pos, hid_pos, comp=None, mode=None):
    """Target point inside the hidden cloud for each interface neuron: its own
    coordinates, with x moved to either the centre of all hidden neurons
    ("centroid") or the centre of the cluster nearest to it ("nearest_cluster")."""
    mode = ZONE_TARGET if mode is None else mode
    targets = iface_pos.copy()
    if mode == "centroid":
        targets[:, 0] = hid_pos[:, 0].mean()
    elif mode == "nearest_cluster":
        if comp is None:
            raise ValueError("ZONE_TARGET='nearest_cluster' needs cluster labels (comp)")
        labels = np.unique(comp)                      # skips clusters with no neurons
        centres = np.array([hid_pos[comp == c].mean(axis=0) for c in labels])
        d = np.linalg.norm(iface_pos[:, None, :] - centres[None, :, :], axis=-1)
        targets[:, 0] = centres[d.argmin(axis=1), 0]
    else:
        raise ValueError(f"Unknown ZONE_TARGET {mode!r}")
    return targets


def zone_mask(iface_pos, hid_pos, radius=None, min_degree=None, comp=None):
    """Projection-zone wiring. Returns mask of shape (n_iface, n_hidden).
    Each interface neuron connects to every hidden neuron within `radius` of its
    target point (see zone_targets), plus its `min_degree` nearest ones."""
    radius = RADIUS if radius is None else radius
    min_degree = MIN_DEGREE if min_degree is None else min_degree

    targets = zone_targets(iface_pos, hid_pos, comp)
    d = np.linalg.norm(hid_pos[None, :, :] - targets[:, None, :], axis=-1)
    m = d <= radius
    if min_degree:
        k = min(min_degree, hid_pos.shape[0])
        nearest = np.argsort(d, axis=1)[:, :k]
        for i in range(len(iface_pos)):
            m[i, nearest[i]] = True
    return m.astype(np.float32)


# ──────────────────────────────────────────────
# The network
# ──────────────────────────────────────────────
class SpatialNet(nn.Module):
    def __init__(self, in_pos, hid_pos, out_pos, rng, n_steps, comp=None):
        """comp: cluster label per hidden neuron (from make_positions); only
        needed when ZONE_TARGET = "nearest_cluster"."""
        super().__init__()
        self.n_steps = n_steps
        I, H, O = len(in_pos), len(hid_pos), len(out_pos)

        masks = {
            "ih": np.ascontiguousarray(zone_mask(in_pos, hid_pos, comp=comp).T),   # (H, I)
            "hh": sample_mask(hid_pos, hid_pos, rng, exclude_self=True),
            "ho": zone_mask(out_pos, hid_pos, comp=comp),                          # (O, H)
            "io": sample_mask(in_pos, out_pos, rng),
        }
        for k, m in masks.items():
            self.register_buffer("M_" + k, torch.tensor(m))

        self.divisive = DIVISIVE_NORM
        self.norm_sigma = NORM_SIGMA
        self.register_buffer("P", torch.tensor(pool_weights(hid_pos)))

        # Scale initial weights by each neuron's actual fan-in
        fan_h = np.clip(masks["ih"].sum(1) + masks["hh"].sum(1), 1, None)
        fan_o = np.clip(masks["ho"].sum(1) + masks["io"].sum(1), 1, None)

        def init(shape, fan, gain=1.0):
            scale = torch.tensor(gain / np.sqrt(fan), dtype=torch.float32).unsqueeze(1)
            return nn.Parameter(torch.randn(shape) * scale)

        self.W_ih = init((H, I), fan_h)
        self.W_hh = init((H, H), fan_h, gain=0.9)
        self.W_ho = init((O, H), fan_o, gain=0.1)   # small -> near-uniform initial policy
        self.W_io = init((O, I), fan_o, gain=0.1)
        self.b_h = nn.Parameter(torch.zeros(H))
        self.b_o = nn.Parameter(torch.zeros(O))

    def forward(self, x):
        W_ih = self.W_ih * self.M_ih
        W_hh = self.W_hh * self.M_hh
        W_ho = self.W_ho * self.M_ho
        W_io = self.W_io * self.M_io

        drive = x @ W_ih.T + self.b_h
        h = torch.zeros(x.shape[0], W_hh.shape[0])
        for _ in range(self.n_steps):
            z = drive + h @ W_hh.T
            if self.divisive:
                pooled = z.abs() @ self.P.T          # local activity around each neuron
                z = z / (self.norm_sigma + pooled)
            h = torch.tanh(z)
        return h @ W_ho.T + x @ W_io.T + self.b_o   # action logits (+ value, in the PPO script)


# ──────────────────────────────────────────────
# Diagnostics
# ──────────────────────────────────────────────
def report(net):
    ih, hh, ho, io = (getattr(net, "M_" + k).numpy().astype(bool) for k in ("ih", "hh", "ho", "io"))

    # Hidden neurons reachable from any input
    reach = ih.any(axis=1)
    while True:
        new = hh[:, reach].any(axis=1) & ~reach
        if not new.any():
            break
        reach |= new

    outputs_reached = ho[:, reach].any(axis=1) | io.any(axis=1)
    in_degree = ih.sum(axis=0)      # hidden neurons each input projects to
    out_degree = ho.sum(axis=1)     # hidden neurons each output reads from

    print("Connections: in->hid %d | hid->hid %d | hid->out %d | in->out %d"
          % (ih.sum(), hh.sum(), ho.sum(), io.sum()))
    print("Input fan-out: mean %.1f, min %d | output fan-in: mean %.1f, min %d"
          % (in_degree.mean(), in_degree.min(), out_degree.mean(), out_degree.min()))
    print("Hidden neurons reachable from inputs: %d / %d" % (reach.sum(), len(reach)))
    print("Outputs reachable from inputs: %d / %d" % (outputs_reached.sum(), len(outputs_reached)))
    if not outputs_reached.all():
        print("WARNING: some outputs are unreachable. Try another SEED or a larger RADIUS.")
    print()


def plot_network(net, in_pos, hid_pos, out_pos, comp, path="network.png"):
    """Plots the first two coordinates (a projection, if the genome is 3D+)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))

    def draw(mask, src, dst, color):
        for j, i in zip(*np.nonzero(mask)):   # mask[dst, src]
            ax.plot([src[i, 0], dst[j, 0]], [src[i, 1], dst[j, 1]],
                    color=color, lw=0.4, alpha=0.3)

    draw(net.M_ih.numpy(), in_pos, hid_pos, "tab:blue")
    draw(net.M_hh.numpy(), hid_pos, hid_pos, "gray")
    draw(net.M_ho.numpy(), hid_pos, out_pos, "tab:red")
    draw(net.M_io.numpy(), in_pos, out_pos, "tab:purple")

    ax.scatter(hid_pos[:, 0], hid_pos[:, 1], c=comp, cmap="tab10", s=30, label="hidden", zorder=3)
    ax.scatter(in_pos[:, 0], in_pos[:, 1], marker="s", c="tab:blue", s=70, label="input", zorder=3)
    ax.scatter(out_pos[:, 0], out_pos[:, 1], marker="D", c="tab:red", s=70, label="output", zorder=3)
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title("Sampled network")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Network plot saved to {path}\n")


# ──────────────────────────────────────────────
# Training (REINFORCE)
# ──────────────────────────────────────────────
def train():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    env = gym.make("CartPole-v1")
    env.reset(seed=SEED)

    n_in = env.observation_space.shape[0]
    n_out = env.action_space.n

    in_pos, hid_pos, out_pos, comp = make_positions(GENOME, N_HIDDEN, n_in, n_out, rng)
    net = SpatialNet(in_pos, hid_pos, out_pos, rng, N_STEPS, comp=comp)

    report(net)
    try:
        plot_network(net, in_pos, hid_pos, out_pos, comp)
    except ImportError:
        print("matplotlib not installed; skipping plot\n")

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    scores = deque(maxlen=100)

    for ep in range(1, MAX_EPISODES + 1):
        obs, _ = env.reset()
        logps, rewards = [], []
        done = False

        while not done:
            logits = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            logps.append(dist.log_prob(action))
            obs, r, terminated, truncated, _ = env.step(action.item())
            rewards.append(r)
            done = terminated or truncated

        # Discounted returns, normalised as a simple baseline
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.append(G)
        returns = torch.tensor(returns[::-1], dtype=torch.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        loss = -(torch.cat(logps) * returns).sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        scores.append(sum(rewards))
        mean = np.mean(scores)
        if ep % 25 == 0:
            print(f"Episode {ep:5d} | score {sum(rewards):6.1f} | mean-100 {mean:6.1f}")
        if len(scores) == 100 and mean >= SOLVE_SCORE:
            print(f"\nSolved in {ep} episodes (mean-100 = {mean:.1f})")
            break

    env.close()
    return net


if __name__ == "__main__":
    train()
