"""Function-preserving architecture changes ("network morphisms") for MLPs.

A network is an nn.Sequential of nn.Linear, parameter-free activations and ResidualBlock.
Linear layers are modified in place (their Parameters are replaced), and insertions rebuild
the Sequential in place, so module objects referenced elsewhere stay valid. Parameters are
new tensors afterwards, so any optimizer over them must be rebuilt.

Every op leaves the network function unchanged (up to float rounding):
  widen           add k units to a Linear. mode "zero": new incoming weights random, new
                  outgoing weights 0. mode "split" (Net2Net): new units copy existing ones,
                  outgoing weights are split between copies with random ratios summing to 1,
                  which keeps the function exact but breaks the symmetry between copies.
  widen_residual  add k hidden units inside a ResidualBlock (same two modes).
  deepen          insert Linear(identity) + ReLU after a ReLU (exact because input >= 0).
  residual        insert x + fc2(act(fc1(x))) with fc2 = 0, after an activation or block.

Widening a Linear whose output passes through ResidualBlocks before the next Linear is
supported in "zero" mode only.
"""
from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
from torch import nn

MODES = ("zero", "split")
OPS = ("widen", "widen_residual", "deepen", "residual")


class ResidualBlock(nn.Module):
    """x + fc2(act(fc1(x)))."""

    def __init__(self, dim: int, hidden: int, act: nn.Module, device=None, dtype=None):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, device=device, dtype=dtype)
        self.act = act
        self.fc2 = nn.Linear(hidden, dim, device=device, dtype=dtype)

    @property
    def dim(self) -> int:
        return self.fc1.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


# ----------------------------------------------------------------------------- helpers

def _has_params(m: nn.Module) -> bool:
    return any(True for _ in m.parameters())


def _check_seq(seq: nn.Sequential) -> None:
    for m in seq:
        if _has_params(m) and not isinstance(m, (nn.Linear, ResidualBlock)):
            raise TypeError(f"Unsupported module with parameters: {type(m).__name__}")


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def _gen(generator: torch.Generator | None) -> torch.Generator:
    return generator if generator is not None else torch.default_generator


def _uniform(shape, bound: float, g: torch.Generator, like: torch.Tensor) -> torch.Tensor:
    """U(-bound, bound) drawn on CPU in float64, then cast to like's dtype/device."""
    return torch.empty(shape, dtype=torch.float64).uniform_(-bound, bound, generator=g).to(like)


def _ref_param(seq: nn.Sequential) -> torch.Tensor:
    return next(seq.parameters())


def _set_linear(lin: nn.Linear, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    lin.weight = nn.Parameter(weight.detach().clone())
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().clone())
    lin.out_features, lin.in_features = weight.shape


def _insert(seq: nn.Sequential, at: int, new: Sequence[nn.Module]) -> None:
    layers = list(seq)
    layers[at:at] = list(new)
    for key in list(seq._modules):
        del seq._modules[key]
    for i, m in enumerate(layers):
        seq.add_module(str(i), m)


def _stream_dim(seq: nn.Sequential, pos: int) -> int:
    """Feature dimension of the output of seq[pos]."""
    for q in range(pos, -1, -1):
        m = seq[q]
        if isinstance(m, nn.Linear):
            return m.out_features
        if isinstance(m, ResidualBlock):
            return m.dim
    raise ValueError(f"No Linear or ResidualBlock at or before position {pos}")


def _first_activation(seq: nn.Sequential) -> nn.Module:
    for m in seq:
        if not _has_params(m):
            return m
    return nn.ReLU()


def _consumers(seq: nn.Sequential, pos: int):
    """ResidualBlocks between seq[pos] and the next Linear, and that Linear (None = output)."""
    blocks = []
    for q in range(pos + 1, len(seq)):
        m = seq[q]
        if isinstance(m, ResidualBlock):
            blocks.append(m)
        elif isinstance(m, nn.Linear):
            return blocks, m
    return blocks, None


def _pick_sources(n: int, k: int, g: torch.Generator) -> torch.Tensor:
    if k <= n:
        return torch.randperm(n, generator=g)[:k]
    return torch.randint(0, n, (k,), generator=g)


def _split_ratios(n: int, idx: torch.Tensor, g: torch.Generator):
    """Random positive ratios per unit and per copy; each unit's group sums to exactly 1."""
    r_old = torch.empty(n, dtype=torch.float64).uniform_(0.5, 1.5, generator=g)
    r_new = torch.empty(len(idx), dtype=torch.float64).uniform_(0.5, 1.5, generator=g)
    total = r_old.clone().index_add_(0, idx, r_new)
    return r_old / total, r_new / total[idx]


def _add_outputs(lin: nn.Linear, k: int, mode: str, g: torch.Generator):
    """Append k output units to lin. Returns source indices (split) or None (zero)."""
    W = lin.weight.detach()
    b = lin.bias.detach() if lin.bias is not None else None
    if mode == "zero":
        bound = 1.0 / math.sqrt(lin.in_features)  # PyTorch's default Linear init range
        W_new = _uniform((k, lin.in_features), bound, g, W)
        b_new = _uniform((k,), bound, g, W) if b is not None else None
        idx = None
    else:
        idx = _pick_sources(lin.out_features, k, g)
        W_new = W[idx.to(W.device)]
        b_new = b[idx.to(W.device)] if b is not None else None
    _set_linear(lin, torch.cat([W, W_new], 0), torch.cat([b, b_new]) if b is not None else None)
    return idx


def _add_inputs(lin: nn.Linear, k: int, split=None) -> None:
    """Append k input columns. split=None: zero columns; else (idx, r_old, r_new)."""
    W = lin.weight.detach()
    if split is None:
        W_old = W
        W_new = torch.zeros(W.shape[0], k, dtype=W.dtype, device=W.device)
    else:
        idx, r_old, r_new = split
        W_old = W * r_old.to(W)[None, :]
        W_new = W[:, idx.to(W.device)] * r_new.to(W)[None, :]
    b = lin.bias.detach() if lin.bias is not None else None
    _set_linear(lin, torch.cat([W_old, W_new], 1), b)


def _grow_residual_stream(block: ResidualBlock, k: int) -> None:
    """New stream dims pass through the skip only: fc1 ignores them, fc2 writes 0 to them."""
    _add_inputs(block.fc1, k)
    fc2 = block.fc2
    W = fc2.weight.detach()
    W = torch.cat([W, torch.zeros(k, W.shape[1], dtype=W.dtype, device=W.device)], 0)
    b = fc2.bias.detach() if fc2.bias is not None else None
    if b is not None:
        b = torch.cat([b, torch.zeros(k, dtype=b.dtype, device=b.device)])
    _set_linear(fc2, W, b)


# ----------------------------------------------------------------------------- ops

@torch.no_grad()
def widen(seq: nn.Sequential, pos: int, k: int, *, heads: Sequence[nn.Linear] = (),
          mode: str = "zero", generator: torch.Generator | None = None):
    """Add k output units to the Linear at seq[pos].

    heads: Linear modules outside seq that consume seq's output (e.g. SB3 actor mu/log_std).
    Needed when seq[pos] is the last Linear. Returns source indices in split mode, else None.
    """
    _check_seq(seq)
    _check_mode(mode)
    if k < 1:
        raise ValueError("k must be >= 1")
    lin = seq[pos]
    if not isinstance(lin, nn.Linear):
        raise TypeError(f"seq[{pos}] is {type(lin).__name__}, expected Linear")
    blocks, nxt = _consumers(seq, pos)
    consumers = [nxt] if nxt is not None else list(heads)
    if not consumers:
        raise ValueError(f"seq[{pos}] is the network output; widening would change its dimension")
    if blocks and mode == "split":
        raise ValueError("split mode cannot widen through ResidualBlocks; use mode='zero'")
    g = _gen(generator)
    n = lin.out_features
    idx = _add_outputs(lin, k, mode, g)
    split = (idx, *_split_ratios(n, idx, g)) if mode == "split" else None
    for b in blocks:
        _grow_residual_stream(b, k)
    for c in consumers:
        _add_inputs(c, k, split)
    return idx


@torch.no_grad()
def widen_residual(seq: nn.Sequential, pos: int, k: int, *, mode: str = "zero",
                   generator: torch.Generator | None = None):
    """Add k hidden units inside the ResidualBlock at seq[pos]."""
    _check_mode(mode)
    if k < 1:
        raise ValueError("k must be >= 1")
    block = seq[pos]
    if not isinstance(block, ResidualBlock):
        raise TypeError(f"seq[{pos}] is {type(block).__name__}, expected ResidualBlock")
    g = _gen(generator)
    n = block.fc1.out_features
    idx = _add_outputs(block.fc1, k, mode, g)
    split = (idx, *_split_ratios(n, idx, g)) if mode == "split" else None
    _add_inputs(block.fc2, k, split)
    return idx


@torch.no_grad()
def deepen(seq: nn.Sequential, pos: int) -> None:
    """Insert Linear(identity) + ReLU directly after the ReLU at seq[pos]."""
    _check_seq(seq)
    act = seq[pos]
    if type(act) is not nn.ReLU:
        raise ValueError("deepen is only exact after a ReLU; use add_residual instead")
    dim = _stream_dim(seq, pos)
    ref = _ref_param(seq)
    lin = nn.Linear(dim, dim, device=ref.device, dtype=ref.dtype)
    lin.weight.copy_(torch.eye(dim, dtype=ref.dtype, device=ref.device))
    lin.bias.zero_()
    _insert(seq, pos + 1, [lin, copy.deepcopy(act)])


@torch.no_grad()
def add_residual(seq: nn.Sequential, pos: int, hidden: int | None = None, *,
                 act: nn.Module | None = None, generator: torch.Generator | None = None) -> None:
    """Insert a ResidualBlock (starting as the identity) after seq[pos].

    seq[pos] must be an activation or a ResidualBlock. hidden defaults to the stream width.
    """
    _check_seq(seq)
    m = seq[pos]
    if _has_params(m) and not isinstance(m, ResidualBlock):
        raise ValueError("insert a residual block after an activation or another block")
    dim = _stream_dim(seq, pos)
    hidden = hidden or dim
    ref = _ref_param(seq)
    block = ResidualBlock(dim, hidden, copy.deepcopy(act if act is not None else _first_activation(seq)),
                          device=ref.device, dtype=ref.dtype)
    g = _gen(generator)
    bound = 1.0 / math.sqrt(dim)
    block.fc1.weight.copy_(_uniform((hidden, dim), bound, g, ref))
    block.fc1.bias.copy_(_uniform((hidden,), bound, g, ref))
    block.fc2.weight.zero_()
    block.fc2.bias.zero_()
    _insert(seq, pos + 1, [block])


def apply(seq: nn.Sequential, op: str, pos: int, amount: int = 0, *,
          heads: Sequence[nn.Linear] = (), mode: str = "zero",
          generator: torch.Generator | None = None):
    """Dispatch by name. amount: units to add (widen ops) or hidden size (residual, 0 = width)."""
    if op == "widen":
        return widen(seq, pos, amount, heads=heads, mode=mode, generator=generator)
    if op == "widen_residual":
        return widen_residual(seq, pos, amount, mode=mode, generator=generator)
    if op == "deepen":
        return deepen(seq, pos)
    if op == "residual":
        return add_residual(seq, pos, amount or None, generator=generator)
    raise ValueError(f"Unknown op {op!r}; expected one of {OPS}")


def valid_ops(seq: nn.Sequential, *, has_heads: bool, mode: str = "zero") -> list[tuple[str, int]]:
    """All (op, pos) pairs that can be applied exactly to seq in its current state."""
    _check_seq(seq)
    _check_mode(mode)
    out: list[tuple[str, int]] = []
    seen_stream = False
    for p, m in enumerate(seq):
        if isinstance(m, nn.Linear):
            seen_stream = True
            blocks, nxt = _consumers(seq, p)
            if (nxt is not None or has_heads) and not (blocks and mode == "split"):
                out.append(("widen", p))
        elif isinstance(m, ResidualBlock):
            out.append(("widen_residual", p))
            out.append(("residual", p))
        elif seen_stream:  # parameter-free activation with a defined stream width
            if type(m) is nn.ReLU:
                out.append(("deepen", p))
            out.append(("residual", p))
    return out


def describe(seq: nn.Sequential) -> str:
    parts = []
    for m in seq:
        if isinstance(m, nn.Linear):
            parts.append(f"L{m.in_features}>{m.out_features}")
        elif isinstance(m, ResidualBlock):
            parts.append(f"Res{m.dim}(h{m.fc1.out_features})")
        else:
            parts.append(type(m).__name__)
    return " ".join(parts)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
