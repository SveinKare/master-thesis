"""Networks for the Kong & Sutton (2026) reproduction.

Pure NumPy with manual backprop: training is online (one sample per SGD step), where
per-op framework overhead dominates and a GPU does not help.

CascadeNet covers SGN, AGN, AEN and their two-layer variants:
  - direct input -> output connections (A, c), always adaptive;
  - hidden unit i receives all inputs (U[i]) and, if hidden_to_hidden, all earlier
    hidden units (V[i, :i], strictly lower triangular), and feeds all outputs (C[:, i]);
  - freeze_old (SGN): when a unit is added, incoming weights and biases of all
    existing units are frozen; outgoing weights stay adaptive.
  - sparse: per-connection masks (MU, MV, MC), used by the spatial grower.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def torch_linear_init(rng, fan_in, shape, dtype):
    """PyTorch nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / np.sqrt(fan_in)
    return rng.uniform(-bound, bound, size=shape).astype(dtype)


def softmax_ce(o: np.ndarray, y: int):
    """Cross-entropy loss and its gradient w.r.t. the logits."""
    m = float(o.max())
    e = np.exp(o - m)
    s = float(e.sum())
    loss = m + np.log(s) - float(o[y])
    g = e / s
    g[y] -= 1.0
    return loss, g


@dataclass
class UnitSpec:
    """A new hidden unit, produced by a grower."""
    u: np.ndarray                 # (n_in,) incoming weights from inputs (masked if sparse)
    v: np.ndarray                 # (H,) incoming weights from existing hidden units
    b: float                      # bias
    c_out: np.ndarray             # (n_out,) outgoing weights to outputs
    mu: np.ndarray | None = None  # (n_in,) input mask (sparse nets)
    mv: np.ndarray | None = None  # (H,) hidden mask (None = all earlier units)
    mc: np.ndarray | None = None  # (n_out,) output mask (sparse nets)
    attrs: dict = field(default_factory=dict)  # per-unit metadata, e.g. spatial position


class CascadeNet:
    def __init__(self, n_in, n_out, rng, hidden_to_hidden=True, freeze_old=False,
                 sparse=False, dtype=np.float32):
        self.n_in, self.n_out = n_in, n_out
        self.hh = hidden_to_hidden
        self.freeze_old = freeze_old
        self.sparse = sparse
        self.dtype = dtype
        # Initial linear network (paper does not specify init; PyTorch default used).
        self.A = torch_linear_init(rng, n_in, (n_out, n_in), dtype)
        self.c = torch_linear_init(rng, n_in, (n_out,), dtype)
        self.U = np.zeros((0, n_in), dtype)
        self.b = np.zeros(0, dtype)
        self.C = np.zeros((n_out, 0), dtype)
        self.V = np.zeros((0, 0), dtype)
        self.MV = np.zeros((0, 0), dtype)
        self.MU = np.zeros((0, n_in), dtype) if sparse else None
        self.MC = np.zeros((n_out, 0), dtype) if sparse else None
        self.trainable = np.zeros(0, dtype)  # 1 = incoming weights adaptive, 0 = frozen
        self.attrs: dict[str, np.ndarray] = {}
        self._next_uid = 0

    @property
    def H(self) -> int:
        return self.U.shape[0]

    # ---------------------------------------------------------------- structure
    def add_unit(self, spec: UnitSpec, birth_task: int = -1):
        H, dt = self.H, self.dtype
        if self.freeze_old:
            self.trainable[:] = 0
        self.U = np.vstack([self.U, np.asarray(spec.u, dt)[None]])
        self.b = np.concatenate([self.b, np.array([spec.b], dt)])
        self.C = np.hstack([self.C, np.asarray(spec.c_out, dt)[:, None]])
        if self.hh:
            mv = np.ones(H, dt) if spec.mv is None else np.asarray(spec.mv, dt)
            V = np.zeros((H + 1, H + 1), dt)
            V[:H, :H] = self.V
            V[H, :H] = np.asarray(spec.v, dt) * mv
            MV = np.zeros((H + 1, H + 1), dt)
            MV[:H, :H] = self.MV
            MV[H, :H] = mv
            self.V, self.MV = V, MV
        if self.sparse:
            if spec.mu is None or spec.mc is None:
                raise ValueError("sparse net requires unit masks mu and mc")
            self.MU = np.vstack([self.MU, np.asarray(spec.mu, dt)[None]])
            self.MC = np.hstack([self.MC, np.asarray(spec.mc, dt)[:, None]])
        self.trainable = np.concatenate([self.trainable, np.ones(1, dt)])
        meta = {"birth_task": birth_task, "uid": self._next_uid, **spec.attrs}
        self._next_uid += 1
        for k, val in meta.items():
            val = np.asarray(val)[None]
            if k in self.attrs:
                self.attrs[k] = np.concatenate([self.attrs[k], val])
            elif H == 0:
                self.attrs[k] = val
            else:
                raise ValueError(f"attribute {k!r} missing on existing units")

    def prune(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return
        keep = np.setdiff1d(np.arange(self.H), idx)
        self.U, self.b, self.C = self.U[keep], self.b[keep], self.C[:, keep]
        if self.hh:
            self.V = self.V[np.ix_(keep, keep)]
            self.MV = self.MV[np.ix_(keep, keep)]
        if self.sparse:
            self.MU, self.MC = self.MU[keep], self.MC[:, keep]
        self.trainable = self.trainable[keep]
        self.attrs = {k: v[keep] for k, v in self.attrs.items()}

    def n_connections(self) -> int:
        """Number of weights, excluding biases."""
        H, D, O = self.H, self.n_in, self.n_out
        n = D * O
        n += int(self.MU.sum()) if self.sparse else H * D
        n += int(self.MC.sum()) if self.sparse else H * O
        if self.hh:
            n += int(self.MV.sum())
        return n

    # ---------------------------------------------------------------- single sample
    def forward(self, x):
        H = self.H
        z = self.U @ x + self.b
        if self.hh and H > 1:
            h = np.empty_like(z)
            V = self.V
            for i in range(H):
                if i:
                    z[i] += V[i, :i] @ h[:i]
                h[i] = z[i] if z[i] > 0 else 0.0
        else:
            h = np.maximum(z, 0)
        o = self.A @ x + self.C @ h + self.c
        return o, z, h

    def loss(self, x, y) -> float:
        return softmax_ce(self.forward(x)[0], y)[0]

    def compute_grads(self, x, y):
        o, z, h = self.forward(x)
        loss, go = softmax_ce(o, y)
        dh = self.C.T @ go
        H = self.H
        if self.hh and H > 1:
            dz = np.zeros_like(z)
            V = self.V
            for i in range(H - 1, -1, -1):
                if z[i] > 0:
                    dz[i] = dh[i] + V[i + 1:, i] @ dz[i + 1:]
        else:
            dz = dh * (z > 0)
        dzt = dz * self.trainable
        g = {
            "A": np.outer(go, x),
            "c": go,
            "C": np.outer(go, h),
            "U": np.outer(dzt, x),
            "b": dzt,
        }
        if self.hh:
            g["V"] = np.outer(dzt, h) * self.MV
        if self.sparse:
            g["U"] *= self.MU
            g["C"] *= self.MC
        return o, loss, g

    def apply_grads(self, g, lr):
        for k, gk in g.items():
            p = getattr(self, k)
            p -= lr * gk

    def step(self, x, y, lr):
        """One online SGD step. Returns (correct prediction before update, loss)."""
        o, loss, g = self.compute_grads(x, y)
        correct = int(np.argmax(o)) == y
        self.apply_grads(g, lr)
        return correct, loss

    # ---------------------------------------------------------------- batch (no grad)
    def forward_batch(self, X):
        Z = X @ self.U.T + self.b
        if self.hh and self.H > 1:
            Hm = np.empty_like(Z)
            for i in range(self.H):
                if i:
                    Z[:, i] += Hm[:, :i] @ self.V[i, :i]
                Hm[:, i] = np.maximum(Z[:, i], 0)
        else:
            Hm = np.maximum(Z, 0)
        O = X @ self.A.T + Hm @ self.C.T + self.c
        return O, Hm

    def dead_units(self, X) -> np.ndarray:
        """Boolean (H,): unit outputs 0 on every sample in X."""
        _, Hm = self.forward_batch(X)
        return ~(Hm > 0).any(axis=0)


class FixedMLP:
    """F-FCNN baseline: fixed fully connected ReLU network."""

    def __init__(self, n_in, n_out, hidden, rng, dtype=np.float32):
        sizes = [n_in, *hidden, n_out]
        self.hidden = list(hidden)
        self.W = [torch_linear_init(rng, a, (b, a), dtype) for a, b in zip(sizes[:-1], sizes[1:])]
        self.bias = [torch_linear_init(rng, a, (b,), dtype) for a, b in zip(sizes[:-1], sizes[1:])]

    @property
    def H(self) -> int:
        return sum(self.hidden)

    def n_connections(self) -> int:
        return sum(W.size for W in self.W)

    def _forward(self, x):
        acts, pres = [x], []
        L = len(self.W)
        for l in range(L):
            z = self.W[l] @ acts[-1] + self.bias[l]
            if l < L - 1:
                pres.append(z)
                acts.append(np.maximum(z, 0))
            else:
                return z, acts, pres

    def forward(self, x):
        return self._forward(x)[0]

    def loss(self, x, y) -> float:
        return softmax_ce(self.forward(x), y)[0]

    def compute_grads(self, x, y):
        o, acts, pres = self._forward(x)
        loss, delta = softmax_ce(o, y)
        L = len(self.W)
        gW, gb = [None] * L, [None] * L
        for l in range(L - 1, -1, -1):
            gW[l] = np.outer(delta, acts[l])
            gb[l] = delta
            if l > 0:
                delta = (self.W[l].T @ delta) * (pres[l - 1] > 0)
        return o, loss, {"W": gW, "bias": gb}

    def apply_grads(self, g, lr):
        for l in range(len(self.W)):
            self.W[l] -= lr * g["W"][l]
            self.bias[l] -= lr * g["bias"][l]

    def step(self, x, y, lr):
        o, loss, g = self.compute_grads(x, y)
        correct = int(np.argmax(o)) == y
        self.apply_grads(g, lr)
        return correct, loss

    def dead_units(self, X) -> np.ndarray:
        A, out = X, []
        for l in range(len(self.W) - 1):
            A = np.maximum(A @ self.W[l].T + self.bias[l], 0)
            out.append(~(A > 0).any(axis=0))
        return np.concatenate(out)
