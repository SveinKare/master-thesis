"""Adapter: morph.ops mutations for a stable-baselines3 PPO agent.

Assumes the default MlpPolicy (ActorCriticPolicy) of SB3 >= 2.0, without gSDE and with a
parameter-free features extractor (Flatten):
- "actor" mutations act on policy.mlp_extractor.policy_net, with policy.action_net as head.
  The state-independent log_std (continuous actions) has one entry per action dimension and is
  unaffected by mutations.
- "critic" mutations act on policy.mlp_extractor.value_net, with policy.value_net as head.
- One optimizer covers the whole policy. adam="keep" carries its state over a mutation for
  existing weights (see morph.optim_state); adam="reset" restarts it.

PPO's default activation is Tanh. `deepen` is only exact after ReLU, so with Tanh the valid
mutations are widen, widen_residual and residual (pass activation_fn=nn.ReLU to allow deepen).
PPO trains in whole rollouts of n_steps * n_envs steps; learn(n) is only exact when n is a
multiple of that (step_multiple).

The rollout buffer is refilled every rollout, so snapshots hold weights, optimizer state and
counters only. Same interface as morph.sb3_sac.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from functools import partial

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from morph import ops, optim_state
from morph.sb3_sac import ACTOR, ADAM_MODES, CRITIC, Mutation  # shared definitions

ALGO = PPO


def model_kwargs(args) -> dict:
    return {"n_steps": args.n_steps}


def step_multiple(args) -> int:
    return args.n_steps  # one environment


def check_supported(model) -> None:
    if not isinstance(model, PPO):
        raise TypeError(f"Expected PPO, got {type(model).__name__}")
    p = model.policy
    if p.use_sde:
        raise NotImplementedError("gSDE is not supported")
    mlp = p.mlp_extractor
    if not (isinstance(getattr(mlp, "policy_net", None), nn.Sequential)
            and isinstance(getattr(mlp, "value_net", None), nn.Sequential)):
        raise NotImplementedError("Expected mlp_extractor.policy_net/value_net to be nn.Sequential")
    if not (isinstance(p.action_net, nn.Linear) and isinstance(p.value_net, nn.Linear)):
        raise NotImplementedError("Expected policy.action_net and policy.value_net to be nn.Linear")
    extractors = [p.features_extractor] if p.share_features_extractor else \
        [p.pi_features_extractor, p.vf_features_extractor]
    if any(ops.n_params(e) for e in extractors):
        raise NotImplementedError("Features extractors with parameters are not supported")


def _net(model, net: str):
    p = model.policy
    if net == ACTOR:
        return p.mlp_extractor.policy_net, (p.action_net,)
    if net == CRITIC:
        return p.mlp_extractor.value_net, (p.value_net,)
    raise ValueError(f"Unknown net {net!r}")


def valid_mutations(model, *, widen_amount: int = 32, residual_hidden: int = 0,
                    mode: str = "zero") -> list[Mutation]:
    check_supported(model)

    def amount(op: str) -> int:
        if op.startswith("widen"):
            return widen_amount
        return residual_hidden if op == "residual" else 0

    out = []
    for net in (ACTOR, CRITIC):
        seq, _ = _net(model, net)
        out += [Mutation(net, op, pos, amount(op)) for op, pos in ops.valid_ops(seq, has_heads=True, mode=mode)]
    return out


def _optimized(model):
    return ((model.policy, model.policy.optimizer),)


def _rebuild_optimizer(model) -> None:
    p = model.policy
    lr = model.lr_schedule(model._current_progress_remaining)
    p.optimizer = p.optimizer_class(p.parameters(), lr=lr, **p.optimizer_kwargs)


def _sync_latent_dims(model) -> None:
    mlp = model.policy.mlp_extractor
    mlp.latent_dim_pi = ops._stream_dim(mlp.policy_net, len(mlp.policy_net) - 1)
    mlp.latent_dim_vf = ops._stream_dim(mlp.value_net, len(mlp.value_net) - 1)


def apply_mutation(model, m: Mutation, *, seed: int, mode: str = "zero", adam: str = "reset") -> None:
    """Apply m in place, rebuild the optimizer (state per `adam`) and append to model.morph_history."""
    check_supported(model)
    if adam not in ADAM_MODES:
        raise ValueError(f"adam must be one of {ADAM_MODES}, got {adam!r}")
    saved = optim_state.capture(_optimized(model)) if adam == "keep" else None
    seq, heads = _net(model, m.net)
    ops.apply(seq, m.op, m.pos, m.amount, heads=heads, mode=mode,
              generator=torch.Generator().manual_seed(seed))
    _sync_latent_dims(model)
    _rebuild_optimizer(model)
    if saved is not None:
        optim_state.restore(_optimized(model), saved)
    if not hasattr(model, "morph_history"):
        model.morph_history = []
    model.morph_history.append({**asdict(m), "seed": seed, "mode": mode, "adam": adam,
                                "step": int(model.num_timesteps)})


def replay_history(model, history: list[dict]) -> None:
    """Recreate a mutated architecture on a fresh model (weights must be loaded afterwards)."""
    for h in history:
        apply_mutation(model, Mutation(h["net"], h["op"], h["pos"], h["amount"]),
                       seed=h["seed"], mode=h["mode"])
    model.morph_history = [dict(h) for h in history]


# ----------------------------------------------------------------------------- size cap

def _actor_params(seq, heads, policy) -> int:
    log_std = getattr(policy, "log_std", None)
    extra = log_std.numel() if isinstance(log_std, torch.Tensor) else 0
    return ops.n_params(seq) + sum(ops.n_params(h) for h in heads) + extra


def net_params(model) -> dict:
    a_seq, a_heads = _net(model, ACTOR)
    c_seq, c_heads = _net(model, CRITIC)
    return {ACTOR: _actor_params(a_seq, a_heads, model.policy),
            CRITIC: ops.n_params(c_seq) + sum(ops.n_params(h) for h in c_heads)}


def params_after(model, m: Mutation, mode: str) -> int:
    seq, heads = _net(model, m.net)
    seq, heads = copy.deepcopy(seq), tuple(copy.deepcopy(h) for h in heads)
    ops.apply(seq, m.op, m.pos, m.amount, heads=heads, mode=mode, generator=torch.Generator().manual_seed(0))
    if m.net == ACTOR:
        return _actor_params(seq, heads, model.policy)
    return ops.n_params(seq) + sum(ops.n_params(h) for h in heads)


def arch_summary(model) -> dict:
    counts = net_params(model)
    return {
        "actor": ops.describe(model.policy.mlp_extractor.policy_net),
        "critic": ops.describe(model.policy.mlp_extractor.value_net),
        "n_params_actor": counts[ACTOR],
        "n_params_critic": counts[CRITIC],
        "history": list(getattr(model, "morph_history", [])),
    }


# ----------------------------------------------------------------------------- checkpoints

def snapshot(model) -> dict:
    return {
        "history": list(getattr(model, "morph_history", [])),
        "policy": model.policy.state_dict(),
        "opt": model.policy.optimizer.state_dict(),
        "num_timesteps": model.num_timesteps,
        "n_updates": model._n_updates,
    }


def restore(model, s: dict) -> None:
    replay_history(model, s["history"])
    model.policy.load_state_dict(s["policy"])
    model.policy.optimizer.load_state_dict(s["opt"])
    model.num_timesteps = s["num_timesteps"]
    model._n_updates = s["n_updates"]


RESIDUAL_INIT = "pytorch_default"  # recorded in replay results


def reinit(model) -> None:
    """Fresh random init of the whole policy, as a from-scratch network would get it:
    - plain layers: SB3's own PPO init (orthogonal with SB3's gains, or PyTorch default if
      ortho_init=False);
    - residual blocks (which SB3 does not have): PyTorch's default nn.Linear init for both
      layers, i.e. the naive default with no identity/zero-init trick;
    - log_std back to log_std_init."""
    p = model.policy
    if p.ortho_init:
        gains = {p.features_extractor: np.sqrt(2), p.mlp_extractor: np.sqrt(2),
                 p.action_net: 0.01, p.value_net: 1}
        for module, gain in gains.items():
            module.apply(partial(p.init_weights, gain=gain))
    else:
        for mod in p.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
    for mod in p.modules():
        if isinstance(mod, ops.ResidualBlock):
            mod.fc1.reset_parameters()
            mod.fc2.reset_parameters()
    log_std = getattr(p, "log_std", None)
    if isinstance(log_std, torch.Tensor):
        with torch.no_grad():
            log_std.fill_(p.log_std_init)
    _rebuild_optimizer(model)
