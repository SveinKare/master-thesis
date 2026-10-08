"""Growth operators: decide what a newly added hidden unit looks like.

RandomGrower  - the paper's growth: new unit densely connected, random weights.
SpatialGrower - PLACEHOLDER for the spatial encoding. Implements my reading of it
                (unit position sampled from a Gaussian mixture, connections sampled
                with a probability that decays with distance). Replace `new_unit`
                with your own implementation; keep the UnitSpec interface.

Both use the same weight-scale rule, so the only difference between them is
connectivity: bound = 1/sqrt(number of incoming connections).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .nets import UnitSpec


def growth_schedule(n_samples: int, K: int) -> list[int]:
    """Sample indices (within a task) at which a unit is added.

    'After the first K samples ... a new hidden unit is incorporated'; the counter
    restarts each task. Gives 1/2/3 units per task for (N, K) = (10000, 6500/4000/3000)
    and 1/3 for (40000, 24000/12000), matching the paper.
    """
    return [i for i in range(1, n_samples) if i % K == 0]


def _incoming_init(rng, fan_in, n, init, dtype):
    if init == "torch_uniform":
        bound = 1.0 / np.sqrt(fan_in)
        return rng.uniform(-bound, bound, n).astype(dtype), float(rng.uniform(-bound, bound))
    if init == "kaiming_normal":
        return (rng.standard_normal(n) * np.sqrt(2.0 / fan_in)).astype(dtype), 0.0
    raise ValueError(f"unknown init {init!r}")


def _outgoing_init(rng, net, n, dtype):
    # Output layer fan-in after the new unit is added (input->output + hidden->output).
    bound = 1.0 / np.sqrt(net.n_in + net.H + 1)
    return rng.uniform(-bound, bound, n).astype(dtype)


class RandomGrower:
    name = "random"
    sparse = False

    def __init__(self, init: str = "torch_uniform"):
        self.init = init

    def config(self) -> dict:
        return {"name": self.name, "init": self.init}

    def new_unit(self, net, rng) -> UnitSpec:
        D, H, dt = net.n_in, net.H, net.dtype
        n_hh = H if net.hh else 0
        w, b = _incoming_init(rng, D + n_hh, D + n_hh, self.init, dt)
        v = w[D:] if net.hh else np.zeros(H, dt)
        return UnitSpec(u=w[:D], v=v, b=b, c_out=_outgoing_init(rng, net, net.n_out, dt))


@dataclass
class SpatialGenome:
    """Parameters of the spatial encoding. These are what evolution would act on."""
    dim: int = 3
    weights: list = field(default_factory=lambda: [1.0])
    means: list = field(default_factory=lambda: [[0.5, 0.5, 0.5]])
    stds: list = field(default_factory=lambda: [[0.25, 0.25, 0.15]])
    conn_scale: float = 0.3   # length scale of the connection kernel
    p_max: float = 1.0        # connection probability at distance 0

    @classmethod
    def from_json(cls, path) -> "SpatialGenome":
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)


def default_layout(n_in: int, n_out: int, dim: int):
    """Fixed positions of input and output units.

    dim 3: inputs on a sqrt(n_in) x sqrt(n_in) grid at z=0, outputs on a line at z=1.
    dim 2: inputs on a line at y=0, outputs on a line at y=1.
    Note: in permuted MNIST, input position i holds a different pixel in every task,
    so input-side locality carries no image structure.
    """
    if dim == 3:
        side = int(round(np.sqrt(n_in)))
        if side * side != n_in:
            raise ValueError("dim=3 layout needs a square number of inputs")
        g = (np.arange(side) + 0.5) / side
        gx, gy = np.meshgrid(g, g, indexing="ij")
        inp = np.stack([gx.ravel(), gy.ravel(), np.zeros(n_in)], axis=1)
        out = np.stack([(np.arange(n_out) + 0.5) / n_out, np.full(n_out, 0.5), np.ones(n_out)], axis=1)
    elif dim == 2:
        inp = np.stack([(np.arange(n_in) + 0.5) / n_in, np.zeros(n_in)], axis=1)
        out = np.stack([(np.arange(n_out) + 0.5) / n_out, np.ones(n_out)], axis=1)
    else:
        raise ValueError("dim must be 2 or 3")
    return inp, out


class SpatialGrower:
    """shuffle=True is the control: masks are sampled spatially, then randomly permuted
    within each block (inputs, hidden, outputs). Per-unit connection counts are identical,
    but which units are connected no longer depends on space."""
    sparse = True

    def __init__(self, genome: SpatialGenome, n_in: int, n_out: int, init: str = "torch_uniform",
                 shuffle: bool = False):
        self.g = genome
        self.init = init
        self.shuffle = shuffle
        self.name = "spatial_shuffled" if shuffle else "spatial"
        self.inp_pos, self.out_pos = default_layout(n_in, n_out, genome.dim)
        w = np.asarray(genome.weights, float)
        self.w = w / w.sum()
        self.means = np.asarray(genome.means, float)
        self.stds = np.asarray(genome.stds, float)
        if self.means.shape != (len(w), genome.dim) or self.stds.shape != self.means.shape:
            raise ValueError("genome means/stds must have shape (n_components, dim)")

    def config(self) -> dict:
        return {"name": self.name, "init": self.init, "shuffle": self.shuffle,
                "genome": self.g.to_dict()}

    def _connect(self, rng, d):
        p = self.g.p_max * np.exp(-0.5 * (d / self.g.conn_scale) ** 2)
        return rng.random(d.shape) < p

    def new_unit(self, net, rng) -> UnitSpec:
        D, H, dt = net.n_in, net.H, net.dtype
        k = rng.choice(len(self.w), p=self.w)
        pos = self.means[k] + self.stds[k] * rng.standard_normal(self.g.dim)

        d_in = np.linalg.norm(self.inp_pos - pos, axis=1)
        mu = self._connect(rng, d_in)
        if net.hh and H > 0:
            mv = self._connect(rng, np.linalg.norm(net.attrs["pos"] - pos, axis=1))
        else:
            mv = np.zeros(H, bool)
        d_out = np.linalg.norm(self.out_pos - pos, axis=1)
        mc = self._connect(rng, d_out)
        # Guarantee the unit is connected on both sides.
        if mu.sum() + mv.sum() == 0:
            mu[np.argmin(d_in)] = True
        if mc.sum() == 0:
            mc[np.argmin(d_out)] = True
        if self.shuffle:
            mu, mv, mc = rng.permutation(mu), rng.permutation(mv), rng.permutation(mc)

        fan_in = int(mu.sum() + mv.sum())
        w, b = _incoming_init(rng, fan_in, D + H, self.init, dt)
        u = w[:D] * mu
        v = w[D:] * mv
        c_out = _outgoing_init(rng, net, net.n_out, dt) * mc
        return UnitSpec(u=u, v=v, b=b, c_out=c_out, mu=mu, mv=mv if net.hh else None,
                        mc=mc, attrs={"pos": pos})
