"""Carry optimizer state (e.g. Adam moments) across a network morphism.

Parameters are identified by (owning module, attribute name). Morphisms keep module objects and
only replace their Parameters, so this identity survives a mutation. Modules created by the
mutation have no saved state and start fresh.

For a tensor that grew (widening appends rows/columns at the end):
  exp_avg                     old entries copied, new entries 0
  exp_avg_sq, max_exp_avg_sq  old entries copied, new entries = mean of the old entries
  step and other scalars      copied
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

_FIRST_MOMENT = ("exp_avg",)
_SECOND_MOMENT = ("exp_avg_sq", "max_exp_avg_sq")


def capture(pairs: Iterable[tuple[nn.Module, torch.optim.Optimizer]]) -> dict:
    saved = {}
    for net, opt in pairs:
        for mod in net.modules():
            for name, p in mod.named_parameters(recurse=False):
                st = opt.state.get(p)
                if st:
                    # keep mod referenced so its id cannot be reused by a new module
                    saved[(id(mod), name)] = (mod, {k: v.detach().clone() if torch.is_tensor(v) else v
                                                    for k, v in st.items()})
    return saved


def restore(pairs: Iterable[tuple[nn.Module, torch.optim.Optimizer]], saved: dict) -> None:
    for net, opt in pairs:
        for mod in net.modules():
            for name, p in mod.named_parameters(recurse=False):
                entry = saved.get((id(mod), name))
                if entry is None or entry[0] is not mod:
                    continue
                new_state = {}
                for k, v in entry[1].items():
                    if (k in _FIRST_MOMENT or k in _SECOND_MOMENT) and torch.is_tensor(v) and v.dim() > 0:
                        if v.dim() != p.dim() or any(n < o for n, o in zip(p.shape, v.shape)):
                            raise RuntimeError(f"cannot map state {tuple(v.shape)} onto {tuple(p.shape)}")
                        fill = 0.0 if k in _FIRST_MOMENT else float(v.mean())
                        nv = torch.full_like(p, fill)
                        nv[tuple(slice(0, s) for s in v.shape)] = v
                        new_state[k] = nv
                    else:
                        new_state[k] = v
                opt.state[p] = new_state
