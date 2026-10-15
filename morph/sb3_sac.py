"""Adapter: morph.ops mutations for a stable-baselines3 SAC agent.

Assumes the default MlpPolicy without gSDE.
- "actor" mutations act on actor.latent_pi, with actor.mu and actor.log_std as heads.
- "critic" mutations are applied identically to every Q-network in both critic and
  critic_target. Each critic/target pair uses the same seed, so the new parameters match
  and Polyak averaging still lines up.
- Optimizer state after a mutation (adam=...):
    "reset": both optimizers start fresh.
    "keep":  state carried over for existing weights (see morph.optim_state). In split mode the
             copied columns were rescaled, so their carried-over moments are only approximate.

SB3's save/load rebuilds networks from net_arch, so a mutated model cannot be reloaded with
SAC.load alone. Use snapshot()/restore() below.

Every adapter module exposes the same interface, used by evolve.py and replay_schedule.py:
ALGO, model_kwargs, step_multiple, check_supported, valid_mutations, apply_mutation,
replay_history, arch_summary, net_params, params_after, snapshot, restore, reinit.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from stable_baselines3 import SAC
from torch import nn

from morph import ops, optim_state

ALGO = SAC
ACTOR, CRITIC = "actor", "critic"
ADAM_MODES = ("keep", "reset")


@dataclass(frozen=True)
class Mutation:
    net: str      # "actor" or "critic"
    op: str       # one of ops.OPS
    pos: int      # index into the Sequential
    amount: int = 0  # units to add (widen ops) or residual hidden size (0 = stream width)


def model_kwargs(args) -> dict:
    """Algorithm-specific constructor arguments."""
    return {"buffer_size": args.buffer_size, "learning_starts": args.learning_starts}


def step_multiple(args) -> int:
    """learn(n) is exact for any n."""
    return 1


def check_supported(model) -> None:
    if not isinstance(model, SAC):
        raise TypeError(f"Expected SAC, got {type(model).__name__}")
    if model.use_sde or getattr(model.actor, "use_sde", False):
        raise NotImplementedError("gSDE is not supported")
    actor = model.actor
    if not all(isinstance(getattr(actor, n, None), nn.Linear) for n in ("mu", "log_std")):
        raise NotImplementedError("Expected actor.mu and actor.log_std to be nn.Linear")
    if not isinstance(actor.latent_pi, nn.Sequential):
        raise NotImplementedError("Expected actor.latent_pi to be nn.Sequential")


def valid_mutations(model, *, widen_amount: int = 32, residual_hidden: int = 0,
                    mode: str = "zero") -> list[Mutation]:
    check_supported(model)

    def amount(op: str) -> int:
        if op.startswith("widen"):
            return widen_amount
        return residual_hidden if op == "residual" else 0

    out = [Mutation(ACTOR, op, p, amount(op))
           for op, p in ops.valid_ops(model.actor.latent_pi, has_heads=True, mode=mode)]
    out += [Mutation(CRITIC, op, p, amount(op))
            for op, p in ops.valid_ops(model.critic.q_networks[0], has_heads=False, mode=mode)]
    return out


def _optimized(model):
    return ((model.actor, model.actor.optimizer), (model.critic, model.critic.optimizer))


def _rebuild_optimizers(model) -> None:
    p = model.policy
    lr = model.lr_schedule(model._current_progress_remaining)
    model.actor.optimizer = p.optimizer_class(model.actor.parameters(), lr=lr, **p.optimizer_kwargs)
    if p.share_features_extractor:
        critic_params = [q for n, q in model.critic.named_parameters() if "features_extractor" not in n]
    else:
        critic_params = list(model.critic.parameters())
    model.critic.optimizer = p.optimizer_class(critic_params, lr=lr, **p.optimizer_kwargs)


def apply_mutation(model, m: Mutation, *, seed: int, mode: str = "zero", adam: str = "reset") -> None:
    """Apply m in place, rebuild optimizers (state per `adam`) and append to model.morph_history."""
    check_supported(model)
    if adam not in ADAM_MODES:
        raise ValueError(f"adam must be one of {ADAM_MODES}, got {adam!r}")
    saved = optim_state.capture(_optimized(model)) if adam == "keep" else None
    if m.net == ACTOR:
        ops.apply(model.actor.latent_pi, m.op, m.pos, m.amount,
                  heads=(model.actor.mu, model.actor.log_std), mode=mode,
                  generator=torch.Generator().manual_seed(seed))
    elif m.net == CRITIC:
        pairs = zip(model.critic.q_networks, model.critic_target.q_networks, strict=True)
        for i, (q, q_target) in enumerate(pairs):
            net_seed = seed + 7919 * (i + 1)  # different new units per Q-network
            for net in (q, q_target):
                ops.apply(net, m.op, m.pos, m.amount, mode=mode,
                          generator=torch.Generator().manual_seed(net_seed))
            assert ops.describe(q) == ops.describe(q_target)
    else:
        raise ValueError(f"Unknown net {m.net!r}")
    _rebuild_optimizers(model)
    if saved is not None:
        optim_state.restore(_optimized(model), saved)
    if not hasattr(model, "morph_history"):
        model.morph_history = []
    model.morph_history.append({**asdict(m), "seed": seed, "mode": mode, "adam": adam,
                                "step": int(model.num_timesteps)})


def replay_history(model, history: list[dict]) -> None:
    """Recreate a mutated architecture on a fresh model (weights must be loaded afterwards).

    The original history entries (including their "step") are kept on the model. Optimizer
    state is not rebuilt here; load it from a snapshot afterwards.
    """
    for h in history:
        apply_mutation(model, Mutation(h["net"], h["op"], h["pos"], h["amount"]),
                       seed=h["seed"], mode=h["mode"])
    model.morph_history = [dict(h) for h in history]


def arch_summary(model) -> dict:
    return {
        "actor": ops.describe(model.actor.latent_pi),
        "critic": ops.describe(model.critic.q_networks[0]),
        "n_params_actor": ops.n_params(model.actor),
        "n_params_critic": ops.n_params(model.critic),
        "history": list(getattr(model, "morph_history", [])),
    }


# ----------------------------------------------------------------------------- size cap

def _actor_params(seq, heads) -> int:
    return ops.n_params(seq) + sum(ops.n_params(h) for h in heads)


def net_params(model) -> dict:
    """Parameter counts that the size cap applies to."""
    a = model.actor
    return {ACTOR: _actor_params(a.latent_pi, (a.mu, a.log_std)),
            CRITIC: ops.n_params(model.critic.q_networks[0]) * len(model.critic.q_networks)}


def params_after(model, m: Mutation, mode: str) -> int:
    """Parameter count of m.net if m were applied (computed on throwaway copies)."""
    g = torch.Generator().manual_seed(0)
    if m.net == ACTOR:
        seq = copy.deepcopy(model.actor.latent_pi)
        heads = (copy.deepcopy(model.actor.mu), copy.deepcopy(model.actor.log_std))
        ops.apply(seq, m.op, m.pos, m.amount, heads=heads, mode=mode, generator=g)
        return _actor_params(seq, heads)
    seq = copy.deepcopy(model.critic.q_networks[0])
    ops.apply(seq, m.op, m.pos, m.amount, mode=mode, generator=g)
    return ops.n_params(seq) * len(model.critic.q_networks)


# ----------------------------------------------------------------------------- checkpoints

_RB_FIELDS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def _buffer_state(rb) -> dict:
    """Only the filled part of the replay buffer."""
    n = rb.buffer_size if rb.full else rb.pos
    state = {"buffer_size": rb.buffer_size, "pos": rb.pos, "full": rb.full}
    for f in _RB_FIELDS:
        arr = getattr(rb, f, None)
        if arr is not None:
            state[f] = np.ascontiguousarray(arr[:n])
    return state


def _load_buffer(rb, state: dict) -> None:
    """Copy a saved buffer into the (already allocated) buffer of a fresh model."""
    if state["buffer_size"] != rb.buffer_size:
        raise ValueError(f"buffer size mismatch: saved {state['buffer_size']}, model {rb.buffer_size}")
    n = rb.buffer_size if state["full"] else state["pos"]
    for f in _RB_FIELDS:
        if f in state:
            getattr(rb, f)[:n] = state[f]
    rb.pos, rb.full = state["pos"], state["full"]


def snapshot(model) -> dict:
    has_ent = getattr(model, "log_ent_coef", None) is not None
    return {
        "history": list(getattr(model, "morph_history", [])),
        "policy": model.policy.state_dict(),
        "actor_opt": model.actor.optimizer.state_dict(),
        "critic_opt": model.critic.optimizer.state_dict(),
        "log_ent_coef": model.log_ent_coef.detach().clone() if has_ent else None,
        "ent_opt": model.ent_coef_optimizer.state_dict() if has_ent else None,
        "replay_buffer": _buffer_state(model.replay_buffer),
        "num_timesteps": model.num_timesteps,
        "n_updates": model._n_updates,
    }


def restore(model, s: dict) -> None:
    replay_history(model, s["history"])            # same architecture (rebuilds optimizers)
    model.policy.load_state_dict(s["policy"])      # actor, critic, critic_target
    model.actor.optimizer.load_state_dict(s["actor_opt"])
    model.critic.optimizer.load_state_dict(s["critic_opt"])
    if s["log_ent_coef"] is not None:
        with torch.no_grad():
            model.log_ent_coef.copy_(s["log_ent_coef"])
        model.ent_coef_optimizer.load_state_dict(s["ent_opt"])
    _load_buffer(model.replay_buffer, s["replay_buffer"])
    model.num_timesteps = s["num_timesteps"]
    model._n_updates = s["n_updates"]


RESIDUAL_INIT = "pytorch_default"  # recorded in replay results


def reinit(model) -> None:
    """SB3's SAC init (PyTorch default) for every Linear layer, residual blocks included (the
    naive default, no identity/zero-init trick); critic_target copies critic."""
    for net in (model.actor, model.critic):
        for mod in net.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
    model.critic_target.load_state_dict(model.critic.state_dict())
    _rebuild_optimizers(model)
