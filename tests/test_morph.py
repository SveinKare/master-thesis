"""Checks that every morphism leaves the network function unchanged.

Run from the repo root:  python -m pytest tests/test_morph.py -q
"""
import random

import numpy as np
import pytest
import torch
from torch import nn

from morph import ops


def make_trunk(act_cls, sizes=(6, 16, 16)):
    """Like SB3's actor.latent_pi: Linear/act pairs, output consumed by external heads."""
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act_cls()]
    return nn.Sequential(*layers).double()


def make_full(act_cls, sizes=(6, 16, 16, 1)):
    """Like an SB3 Q-network: ends in a Linear output layer."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(act_cls())
    return nn.Sequential(*layers).double()


def forward(seq, heads, x):
    h = seq(x)
    return torch.cat([hd(h) for hd in heads], 1) if heads else h


@pytest.mark.parametrize("act", [nn.ReLU, nn.Tanh])
@pytest.mark.parametrize("mode", ops.MODES)
@pytest.mark.parametrize("with_heads", [True, False])
def test_random_mutation_sequence_preserves_function(act, mode, with_heads):
    torch.manual_seed(0)
    rng = random.Random(0)
    if with_heads:
        seq, heads = make_trunk(act), [nn.Linear(16, 2).double() for _ in range(2)]
    else:
        seq, heads = make_full(act), []
    x = torch.randn(128, 6, dtype=torch.float64)
    with torch.no_grad():
        ref = forward(seq, heads, x)
    g = torch.Generator().manual_seed(1)
    n0 = ops.n_params(seq)
    for _ in range(15):
        op, pos = rng.choice(ops.valid_ops(seq, has_heads=with_heads, mode=mode))
        amount = rng.randint(1, 8) if op.startswith("widen") else rng.choice([0, 8])
        ops.apply(seq, op, pos, amount, heads=heads, mode=mode, generator=g)
        with torch.no_grad():
            torch.testing.assert_close(forward(seq, heads, x), ref, rtol=1e-10, atol=1e-10,
                                       msg=lambda m: f"{op}@{pos}: {ops.describe(seq)}\n{m}")
    assert ops.n_params(seq) > n0


def _train(seq, x, y, steps):
    opt = torch.optim.SGD(seq.parameters(), lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        ((seq(x) - y) ** 2).mean().backward()
        opt.step()


def test_zero_widen_new_units_learn():
    torch.manual_seed(0)
    seq = make_full(nn.ReLU)
    ops.widen(seq, 0, 8, mode="zero", generator=torch.Generator().manual_seed(0))
    w_in = seq[0].weight[16:].detach().clone()
    w_out = seq[2].weight[:, 16:].detach().clone()
    assert torch.all(w_out == 0)
    x, y = torch.randn(256, 6, dtype=torch.float64), torch.randn(256, 1, dtype=torch.float64)
    _train(seq, x, y, steps=2)  # step 1 moves outgoing weights, step 2 then moves incoming
    assert not torch.equal(seq[2].weight[:, 16:], w_out)
    assert not torch.equal(seq[0].weight[16:], w_in)


def test_split_widen_breaks_symmetry():
    torch.manual_seed(0)
    seq = make_full(nn.Tanh)  # Tanh: no dead units that could keep copies identical
    idx = ops.widen(seq, 0, 4, mode="split", generator=torch.Generator().manual_seed(0))
    for c, j in enumerate(idx.tolist()):
        assert torch.equal(seq[0].weight[16 + c], seq[0].weight[j])
    x, y = torch.randn(256, 6, dtype=torch.float64), torch.randn(256, 1, dtype=torch.float64)
    _train(seq, x, y, steps=3)
    for c, j in enumerate(idx.tolist()):
        assert not torch.allclose(seq[0].weight[16 + c], seq[0].weight[j])


def test_widen_through_residual():
    torch.manual_seed(0)
    seq, heads = make_trunk(nn.ReLU), [nn.Linear(16, 2).double()]
    ops.add_residual(seq, 1)  # Linear, ReLU, Res, Linear, ReLU
    x = torch.randn(64, 6, dtype=torch.float64)
    with torch.no_grad():
        ref = forward(seq, heads, x)
    with pytest.raises(ValueError):
        ops.widen(seq, 0, 4, heads=heads, mode="split")
    ops.widen(seq, 0, 4, heads=heads, mode="zero")
    assert seq[2].dim == 20
    with torch.no_grad():
        torch.testing.assert_close(forward(seq, heads, x), ref, rtol=1e-10, atol=1e-10)


def test_invalid_ops_raise():
    seq = make_full(nn.Tanh)
    with pytest.raises(ValueError):
        ops.deepen(seq, 1)  # Tanh: identity insertion would not be exact
    with pytest.raises(ValueError):
        ops.widen(seq, len(seq) - 1, 4)  # output layer
    assert ("widen", len(seq) - 1) not in ops.valid_ops(seq, has_heads=False)


def test_sac_mutations_preserve_function():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC

    from morph.sb3_sac import apply_mutation, arch_summary, valid_mutations

    model = SAC("MlpPolicy", "Pendulum-v1", learning_starts=100, buffer_size=5_000,
                batch_size=64, seed=0, device="cpu")
    model.learn(300)
    model.observation_space.seed(0)
    model.action_space.seed(0)
    obs = torch.as_tensor(np.stack([model.observation_space.sample() for _ in range(64)]))
    act = torch.as_tensor(np.stack([model.action_space.sample() for _ in range(64)]))

    def snapshot():
        with torch.no_grad():
            mean, log_std, _ = model.actor.get_action_dist_params(obs)
            q = torch.cat(model.critic(obs, act), 1)
            q_t = torch.cat(model.critic_target(obs, act), 1)
        return mean, log_std, q, q_t

    ref = snapshot()
    rng = random.Random(0)
    for i in range(10):
        mode = rng.choice(ops.MODES)
        m = rng.choice(valid_mutations(model, widen_amount=32, mode=mode))
        apply_mutation(model, m, seed=i, mode=mode)
        for a, b in zip(snapshot(), ref):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4, msg=lambda s: f"{m}\n{s}")

    # optimizers cover exactly the current parameters
    opt_ids = {id(p) for g in model.actor.optimizer.param_groups for p in g["params"]}
    assert opt_ids == {id(p) for p in model.actor.parameters()}
    opt_ids = {id(p) for g in model.critic.optimizer.param_groups for p in g["params"]}
    assert opt_ids == {id(p) for p in model.critic.parameters()}

    model.learn(300, reset_num_timesteps=False)  # training and Polyak updates still run
    for p, p_t in zip(model.critic.parameters(), model.critic_target.parameters(), strict=True):
        assert p.shape == p_t.shape
    print(arch_summary(model))
