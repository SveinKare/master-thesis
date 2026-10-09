"""Apply morph.ops mutations to a stable-baselines3 SAC agent.

Assumes the default MlpPolicy without gSDE.
- Actor mutations act on actor.latent_pi, with actor.mu and actor.log_std as heads.
- Critic mutations are applied identically to every Q-network in both critic and
  critic_target. Each critic/target pair uses the same seed, so the new parameters match
  and Polyak averaging still lines up.
- Adam state is reset after every mutation (both optimizers are rebuilt). This is a design
  choice worth ablating later.

SB3's save/load rebuilds networks from net_arch, so a mutated model cannot be reloaded with
SAC.load alone: create a fresh model, call replay_history(model, history), then load the
saved state dicts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from stable_baselines3 import SAC

from morph import ops

ACTOR, CRITIC = "actor", "critic"


@dataclass(frozen=True)
class Mutation:
    net: str      # "actor" or "critic"
    op: str       # one of ops.OPS
    pos: int      # index into the Sequential
    amount: int = 0  # units to add (widen ops) or residual hidden size (0 = stream width)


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


def _rebuild_optimizers(model) -> None:
    p = model.policy
    lr = model.lr_schedule(model._current_progress_remaining)
    model.actor.optimizer = p.optimizer_class(model.actor.parameters(), lr=lr, **p.optimizer_kwargs)
    if p.share_features_extractor:
        critic_params = [q for n, q in model.critic.named_parameters() if "features_extractor" not in n]
    else:
        critic_params = list(model.critic.parameters())
    model.critic.optimizer = p.optimizer_class(critic_params, lr=lr, **p.optimizer_kwargs)


def apply_mutation(model, m: Mutation, *, seed: int, mode: str = "zero") -> None:
    """Apply m in place, rebuild optimizers and append to model.morph_history."""
    check_supported(model)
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
    if not hasattr(model, "morph_history"):
        model.morph_history = []
    model.morph_history.append({**asdict(m), "seed": seed, "mode": mode,
                                "step": int(model.num_timesteps)})


def replay_history(model, history: list[dict]) -> None:
    """Recreate a mutated architecture on a fresh model (weights must be loaded afterwards).

    The original history entries (including their "step") are kept on the model.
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
