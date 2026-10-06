"""
Spatially embedded network with region-based wiring
===================================================
Development: genome -> neuron positions -> regions -> connections.

- Hidden neurons are sampled from a Gaussian mixture defined by the genome. Each
  mixture component is a REGION: its neurons share an identity, and the number
  of dimensions is taken from the genome.
- Within a region, neurons connect locally by physical distance:
      P(i -> j) = proj[k][k] * exp(-distance / LENGTH_SCALE)
  so tight regions are densely interconnected and broad ones sparsely.
- Between regions k -> l, connections follow a TOPOGRAPHIC projection:
      P(i -> j) = proj[k][l] * exp(-|z_i - z_j|^2 / (2 * TOPO_SIGMA^2))
  where z is a neuron's position relative to its own region (standardised by
  the region's mean and std). Neighbours in the source region connect to
  neighbours in the target region, however far apart the regions are.
- Inputs and outputs are mapped topographically into the regions too, scaled by
  each region's input affinity (in_aff) and output affinity (out_aff), so the
  genome decides which regions are sensory and which are motor. Every input and
  output is guaranteed at least MIN_DEGREE connections.
- Hidden connections may form cycles, so the net is run recurrently for N_STEPS
  internal iterations per observation, with optional divisive normalisation
  pooled over physically nearby neurons.
- Optional conduction delays (DELAYS): a connection of physical length d delivers
  its signal ceil(d / CONDUCTION_SPEED) iterations later (between 1 and MAX_DELAY),
  so distant neurons and regions work with older information. This makes the
  forward pass itself depend on where neurons are. With DELAYS off every delay is
  1 and the forward pass is the plain recurrent update. Because the hidden state
  resets every environment step, delayed signals must arrive within N_STEPS
  iterations; net_summary reports whether the outputs are reachable in time.
- Topology is fixed after development; only weights are trained.

Genome fields (per region k, K regions):
    means[k], stds[k]  placement (one value per dimension)
    weights[k]         share of the hidden neurons
    proj[k][l]         projection strength from region k to region l (K x K)
    in_aff[k]          how strongly region k receives the inputs
    out_aff[k]         how strongly region k drives the outputs
proj, in_aff and out_aff are optional; complete_genome() fills defaults.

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
# ──────────────────────────────────────────────
GENOME = {
    "means":   [[0.0, 0.0]],
    "stds":    [[0.35, 0.35]],
    "weights": [1.0],
    "proj":    [[1.0]],
    "in_aff":  [1.0],
    "out_aff": [1.0],
}

# Defaults used by complete_genome() for genomes that omit the region fields
DEFAULT_PROJ_WITHIN  = 1.0
DEFAULT_PROJ_BETWEEN = 0.5
DEFAULT_AFFINITY     = 1.0

N_HIDDEN     = 48
LENGTH_SCALE = 0.35    # within-region local wiring: decay with physical distance
TOPO_SIGMA   = 0.7     # between-region/interface wiring: precision of the topographic map,
                       # in units of region std (smaller = more point-to-point)
MIN_DEGREE   = 4       # every input/output gets at least this many connections
N_STEPS      = 4       # recurrent iterations per environment step

DELAYS           = False   # conduction delays proportional to connection length
CONDUCTION_SPEED = 0.5     # distance a signal travels per iteration
MAX_DELAY        = 4       # longest delay, in iterations (also caps the cost)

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
SOLVE_SCORE  = 475


# ──────────────────────────────────────────────
# Genome handling
# ──────────────────────────────────────────────
def complete_genome(genome):
    """Returns a copy with proj / in_aff / out_aff filled in if missing, and checks shapes."""
    g = {k: v for k, v in genome.items()}
    k = len(g["means"])
    if "proj" not in g:
        g["proj"] = [[DEFAULT_PROJ_WITHIN if a == b else DEFAULT_PROJ_BETWEEN
                      for b in range(k)] for a in range(k)]
    g.setdefault("in_aff", [DEFAULT_AFFINITY] * k)
    g.setdefault("out_aff", [DEFAULT_AFFINITY] * k)

    if not (len(g["stds"]) == len(g["weights"]) == len(g["in_aff"]) == len(g["out_aff"]) == k):
        raise ValueError("Genome lists must all have one entry per region")
    if np.array(g["proj"]).shape != (k, k):
        raise ValueError(f"proj must be {k}x{k}")
    return g


# ──────────────────────────────────────────────
# Development: genome -> positions
# ──────────────────────────────────────────────
def make_positions(genome, n_hidden, n_in, n_out, rng):
    """Samples hidden positions and region labels. Input/output positions are only
    used for plotting; their wiring is topographic, not positional."""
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

    comp = rng.choice(len(w), size=n_hidden, p=w)   # region of each hidden neuron
    hid_pos = rng.normal(means[comp], stds[comp])
    return in_pos, hid_pos, out_pos, comp


# ──────────────────────────────────────────────
# Development: positions -> connections
# ──────────────────────────────────────────────
def region_coords(hid_pos, comp, genome):
    """Each hidden neuron's position relative to its own region, in units of the
    region's std. This is the coordinate system topographic maps are drawn in."""
    means = np.array(genome["means"], dtype=float)
    stds = np.array(genome["stds"], dtype=float)
    return (hid_pos - means[comp]) / stds[comp]


def interface_coords(n, dims):
    """Topographic coordinates for inputs/outputs: spread evenly along the second
    axis (-1 .. 1), centred on every other axis."""
    z = np.zeros((n, dims))
    if n > 1:
        z[:, 1] = np.linspace(-1.0, 1.0, n)
    return z


def topo_kernel(za, zb, sigma=None):
    """Gaussian similarity of topographic coordinates, shape (len(za), len(zb))."""
    sigma = TOPO_SIGMA if sigma is None else sigma
    d2 = ((za[:, None, :] - zb[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def hidden_mask(hid_pos, comp, genome, rng):
    """Hidden -> hidden connections, shape (n_dst, n_src).
    Within a region: local, by physical distance. Between regions: topographic,
    scaled by the projection strength from the source region to the target region."""
    proj = np.array(genome["proj"], dtype=float)
    same_region = comp[:, None] == comp[None, :]

    d = np.linalg.norm(hid_pos[:, None, :] - hid_pos[None, :, :], axis=-1)
    local = np.exp(-d / LENGTH_SCALE)
    z = region_coords(hid_pos, comp, genome)
    topo = topo_kernel(z, z)

    strength = proj[comp[None, :], comp[:, None]]      # [dst, src] = proj[src region][dst region]
    p = strength * np.where(same_region, local, topo)
    m = rng.random(p.shape) < p
    np.fill_diagonal(m, False)
    return m.astype(np.float32)


def interface_mask(n_iface, hid_pos, comp, genome, affinity_key, rng):
    """Input -> hidden (affinity_key="in_aff") or hidden -> output ("out_aff")
    connections, shape (n_iface, n_hidden). Topographic, scaled by each region's
    affinity; the MIN_DEGREE best-matching hidden neurons are always connected."""
    aff = np.array(genome[affinity_key], dtype=float)
    topo = topo_kernel(interface_coords(n_iface, hid_pos.shape[1]),
                       region_coords(hid_pos, comp, genome))
    p = aff[comp][None, :] * topo
    m = rng.random(p.shape) < p

    if MIN_DEGREE:
        k = min(MIN_DEGREE, hid_pos.shape[0])
        # Rank by the connection probability; if every affinity is zero, fall back
        # to topographic match so the guarantee still picks sensible neurons.
        rank = np.where(p.max(axis=1, keepdims=True) > 0, p, topo)
        best = np.argsort(-rank, axis=1)[:, :k]
        m[np.arange(n_iface)[:, None], best] = True
    return m.astype(np.float32)


def conduction_delays(src_pos, dst_pos):
    """Delay in iterations for every possible connection, shape (n_dst, n_src).
    All ones when DELAYS is off."""
    d = np.linalg.norm(dst_pos[:, None, :] - src_pos[None, :, :], axis=-1)
    if not DELAYS:
        return np.ones(d.shape, dtype=int)
    return np.clip(np.ceil(d / CONDUCTION_SPEED), 1, MAX_DELAY).astype(int)


def split_by_delay(mask, delay, n_delays):
    """Stacks a mask into one layer per delay value: out[k] keeps the connections
    whose delay is k + 1. Shape (n_delays, *mask.shape)."""
    return np.stack([mask * (delay == k + 1) for k in range(n_delays)]).astype(np.float32)


def pool_weights(hid_pos, pool_sigma=None):
    """Row-normalised Gaussian pooling weights over hidden neurons by physical
    distance: P[i, j] is how much neuron j contributes to the pool dividing neuron i."""
    pool_sigma = POOL_SIGMA if pool_sigma is None else pool_sigma
    d = np.linalg.norm(hid_pos[:, None, :] - hid_pos[None, :, :], axis=-1)
    w = np.exp(-(d ** 2) / (2 * pool_sigma ** 2))
    w /= w.sum(axis=1, keepdims=True)
    return w.astype(np.float32)


# ──────────────────────────────────────────────
# The network
# ──────────────────────────────────────────────
class SpatialNet(nn.Module):
    def __init__(self, in_pos, out_pos, hid_pos, comp, genome, rng, n_steps):
        super().__init__()
        genome = complete_genome(genome)
        self.n_steps = n_steps
        self.region = np.asarray(comp).copy()      # region label per hidden neuron
        H, n_in, n_out = len(hid_pos), len(in_pos), len(out_pos)

        masks = {
            "ih": np.ascontiguousarray(
                interface_mask(n_in, hid_pos, comp, genome, "in_aff", rng).T),   # (H, I)
            "hh": hidden_mask(hid_pos, comp, genome, rng),                        # (H, H)
            "ho": interface_mask(n_out, hid_pos, comp, genome, "out_aff", rng),  # (O, H)
        }
        for k, m in masks.items():
            self.register_buffer("M_" + k, torch.tensor(m))

        # Conduction delays per connection (same orientation as the masks), and the
        # masks split into one layer per delay value for the forward pass
        self.delays = {
            "ih": conduction_delays(in_pos, hid_pos),    # (H, I)
            "hh": conduction_delays(hid_pos, hid_pos),   # (H, H)
            "ho": conduction_delays(hid_pos, out_pos),   # (O, H)
        }
        self.n_delays = int(max(d[m > 0].max() if (m > 0).any() else 1
                                for d, m in ((self.delays[k], masks[k]) for k in masks)))
        for k, m in masks.items():
            self.register_buffer("D_" + k, torch.tensor(split_by_delay(m, self.delays[k],
                                                                       self.n_delays)))

        self.divisive = DIVISIVE_NORM
        self.norm_sigma = NORM_SIGMA
        self.register_buffer("P", torch.tensor(pool_weights(hid_pos)))

        # Scale initial weights by each neuron's actual fan-in
        fan_h = np.clip(masks["ih"].sum(1) + masks["hh"].sum(1), 1, None)
        fan_o = np.clip(masks["ho"].sum(1), 1, None)

        def init(shape, fan, gain=1.0):
            scale = torch.tensor(gain / np.sqrt(fan), dtype=torch.float32).unsqueeze(1)
            return nn.Parameter(torch.randn(shape) * scale)

        self.W_ih = init((H, n_in), fan_h)
        self.W_hh = init((H, H), fan_h, gain=0.9)
        self.W_ho = init((n_out, H), fan_o, gain=0.1)   # small -> near-uniform initial policy
        self.b_h = nn.Parameter(torch.zeros(H))
        self.b_o = nn.Parameter(torch.zeros(n_out))

    def forward(self, x, h0=None, return_state=False):
        """Recurrent update with conduction delays. A connection with delay k carries
        the sender's activity from k iterations ago; inputs switch on at iteration 0
        and reach a neuron at iteration k. With every delay equal to 1 this reduces
        exactly to  h_t = f(W_ih x + b_h + W_hh h_{t-1}),  out = W_ho h_T + b_o.

        h0: hidden state to start from, shape (batch, H). None starts from zero,
        i.e. no memory of previous environment steps. Passing the previous step's
        final state gives the network memory across time (recurrent policies).
        return_state: if True, returns (out, final hidden state)."""
        D, T = self.n_delays, self.n_steps
        if h0 is not None and D > 1:
            raise ValueError("Persistent hidden state is not supported with conduction "
                             "delays (they would need a multi-step history across steps)")
        W_ih = self.W_ih * self.D_ih     # (D, H, I)
        W_hh = self.W_hh * self.D_hh     # (D, H, H)
        W_ho = self.W_ho * self.D_ho     # (D, O, H)

        # Input drive that has arrived by iteration t: sum over delays k <= t
        in_k = [x @ W_ih[k].T for k in range(D)]
        hist = [h0]                      # hist[t] = h_t; h_0 = None contributes nothing
        for t in range(1, T + 1):
            z = self.b_h + sum(in_k[k] for k in range(min(D, t)))
            for k in range(D):
                src = t - (k + 1)        # iteration the delayed signal was sent
                if src >= 0 and hist[src] is not None:
                    z = z + hist[src] @ W_hh[k].T
            if self.divisive:
                pooled = z.abs() @ self.P.T          # local activity around each neuron
                z = z / (self.norm_sigma + pooled)
            hist.append(torch.tanh(z))

        # Outputs read at iteration T + 1: a delay-k connection sees h_{T+1-k}
        out = self.b_o
        for k in range(D):
            src = T - k
            if src >= 1:
                out = out + hist[src] @ W_ho[k].T
        return (out, hist[-1]) if return_state else out


def build_network(genome, n_hidden, n_in, n_out, rng, n_steps):
    """Genome -> network. Returns (net, in_pos, hid_pos, out_pos, comp).
    Every script builds networks through this, so a given genome and seed always
    produce the same network whether it is trained or only measured."""
    in_pos, hid_pos, out_pos, comp = make_positions(genome, n_hidden, n_in, n_out, rng)
    net = SpatialNet(in_pos, out_pos, hid_pos, comp, genome, rng, n_steps)
    return net, in_pos, hid_pos, out_pos, comp


# ──────────────────────────────────────────────
# Diagnostics
# ──────────────────────────────────────────────
def net_summary(net):
    """Structural statistics of a built network (used by all experiment scripts)."""
    ih = net.M_ih.numpy().astype(bool)   # (H, I)
    hh = net.M_hh.numpy().astype(bool)   # (H_dst, H_src)
    ho = net.M_ho.numpy().astype(bool)   # (O, H)
    region = net.region

    reach = ih.any(axis=1)               # hidden neurons reachable from the inputs
    while True:
        new = hh[:, reach].any(axis=1) & ~reach
        if not new.any():
            break
        reach |= new
    outputs_reached = ho[:, reach].any(axis=1)

    # Earliest iteration at which input information reaches each hidden neuron,
    # following delays; outputs are read at iteration n_steps + 1.
    INF = 10 ** 6
    arrival = np.where(ih, net.delays["ih"], INF).min(axis=1)
    for _ in range(len(arrival)):
        cand = np.where(hh, arrival[None, :] + net.delays["hh"], INF).min(axis=1)
        new = np.minimum(arrival, cand)
        if (new == arrival).all():
            break
        arrival = new
    output_latency = np.where(ho, arrival[None, :] + net.delays["ho"], INF).min(axis=1)
    in_time = output_latency <= net.n_steps + 1

    between = region[:, None] != region[None, :]
    in_deg = ih.sum(axis=0)
    out_deg = ho.sum(axis=1)
    hh_delays = net.delays["hh"][hh]
    return {
        "effective_params": int(ih.sum() + hh.sum() + ho.sum()) + net.b_h.numel() + net.b_o.numel(),
        "hidden_connections": int(hh.sum()),
        "within_region_connections": int((hh & ~between).sum()),
        "between_region_connections": int((hh & between).sum()),
        "input_degrees": in_deg.astype(int).tolist(),
        "output_degrees": out_deg.astype(int).tolist(),
        "mean_input_fanout": float(in_deg.mean()),
        "min_input_fanout": int(in_deg.min()),
        "mean_output_fanin": float(out_deg.mean()),
        "hidden_reachable": int(reach.sum()),
        "outputs_reachable": int(outputs_reached.sum()),
        "outputs_reachable_in_time": int(in_time.sum()),
        "min_output_latency": int(output_latency.min()) if output_latency.min() < INF else None,
        "mean_hidden_delay": float(hh_delays.mean()) if hh_delays.size else 0.0,
        "n_steps": int(net.n_steps),
        "n_outputs": int(len(outputs_reached)),
        "neurons_per_region": np.bincount(region).astype(int).tolist(),
    }


def report(net):
    s = net_summary(net)
    print("Connections: in->hid %d | hid->hid %d (within regions %d, between %d) | hid->out %d"
          % (net.M_ih.sum().item(), s["hidden_connections"], s["within_region_connections"],
             s["between_region_connections"], net.M_ho.sum().item()))
    print("Neurons per region: %s" % s["neurons_per_region"])
    print("Input fan-out: mean %.1f, min %d | output fan-in: mean %.1f"
          % (s["mean_input_fanout"], s["min_input_fanout"], s["mean_output_fanin"]))
    print("Hidden neurons reachable from inputs: %d / %d" % (s["hidden_reachable"], len(net.region)))
    print("Outputs reachable from inputs: %d / %d (within %d iterations: %d)"
          % (s["outputs_reachable"], s["n_outputs"], s["n_steps"], s["outputs_reachable_in_time"]))
    if DELAYS:
        print("Delays on: mean hidden delay %.2f, earliest output latency %s iterations"
              % (s["mean_hidden_delay"], s["min_output_latency"]))
    if s["outputs_reachable_in_time"] < s["n_outputs"]:
        print("WARNING: some outputs cannot receive input information within N_STEPS.")
    print()


def plot_network(net, in_pos, hid_pos, out_pos, comp, path="network.png"):
    """Plots the first two coordinates (a projection, if the genome is 3D+).
    Interface lines are drawn from the fixed input/output positions for readability;
    their wiring itself is topographic, not positional."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))

    def draw(mask, src, dst, color):
        for j, i in zip(*np.nonzero(mask)):   # mask[dst, src]
            ax.plot([src[i, 0], dst[j, 0]], [src[i, 1], dst[j, 1]],
                    color=color, lw=0.4, alpha=0.3)

    draw(net.M_ih.numpy(), in_pos, hid_pos, "tab:blue")
    draw(net.M_hh.numpy(), hid_pos, hid_pos, "gray")
    draw(net.M_ho.numpy(), hid_pos, out_pos, "tab:red")

    ax.scatter(hid_pos[:, 0], hid_pos[:, 1], c=comp, cmap="tab10", s=30, label="hidden", zorder=3)
    ax.scatter(in_pos[:, 0], in_pos[:, 1], marker="s", c="tab:blue", s=70, label="input", zorder=3)
    ax.scatter(out_pos[:, 0], out_pos[:, 1], marker="D", c="tab:red", s=70, label="output", zorder=3)
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title("Sampled network (colour = region)")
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

    net, in_pos, hid_pos, out_pos, comp = build_network(GENOME, N_HIDDEN, n_in, n_out, rng, N_STEPS)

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
