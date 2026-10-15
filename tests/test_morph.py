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


def test_sac_adam_keep_carries_state():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC

    from morph.sb3_sac import Mutation, apply_mutation

    model = SAC("MlpPolicy", "Pendulum-v1", learning_starts=100, buffer_size=5_000,
                batch_size=64, seed=0, device="cpu", policy_kwargs=dict(net_arch=[16, 16]))
    model.learn(300)

    def state(opt, p):
        return {k: v.clone() for k, v in opt.state[p].items()}

    lin0 = model.actor.latent_pi[0]
    actor_opt, critic_opt = model.actor.optimizer, model.critic.optimizer
    before_w = state(actor_opt, lin0.weight)
    crit_p = next(model.critic.parameters())
    before_c = state(critic_opt, crit_p)

    # widen the first actor layer by 4: rows are appended to lin0.weight
    apply_mutation(model, Mutation("actor", "widen", 0, 4), seed=0, adam="keep")
    after_w = model.actor.optimizer.state[lin0.weight]
    assert lin0.weight.shape[0] == 20
    torch.testing.assert_close(after_w["exp_avg"][:16], before_w["exp_avg"])
    torch.testing.assert_close(after_w["exp_avg_sq"][:16], before_w["exp_avg_sq"])
    assert torch.all(after_w["exp_avg"][16:] == 0)
    torch.testing.assert_close(after_w["exp_avg_sq"][16:],
                               torch.full_like(after_w["exp_avg_sq"][16:], float(before_w["exp_avg_sq"].mean())))
    torch.testing.assert_close(after_w["step"], before_w["step"])
    # untouched critic parameter: state unchanged
    after_c = model.critic.optimizer.state[crit_p]
    for k in before_c:
        torch.testing.assert_close(after_c[k], before_c[k])

    # a newly inserted layer starts with no state; training still runs
    apply_mutation(model, Mutation("actor", "deepen", 1), seed=1, adam="keep")
    new_lin = model.actor.latent_pi[2]
    assert model.actor.optimizer.state.get(new_lin.weight) is None
    model.learn(200, reset_num_timesteps=False)

    # reset mode: no state carried over
    apply_mutation(model, Mutation("actor", "widen", 0, 4), seed=2, adam="reset")
    assert len(model.actor.optimizer.state) == 0


def _pendulum_obs(model, n=64):
    model.observation_space.seed(0)
    return torch.as_tensor(np.stack([model.observation_space.sample() for _ in range(n)]))


def test_sac_snapshot_restore_roundtrip():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC

    from morph import sb3_sac

    kw = dict(learning_starts=100, buffer_size=5_000, batch_size=64, device="cpu")
    model = SAC("MlpPolicy", "Pendulum-v1", seed=0, **kw)
    model.learn(300)
    sb3_sac.apply_mutation(model, sb3_sac.Mutation("critic", "widen", 0, 8), seed=0, adam="keep")
    sb3_sac.apply_mutation(model, sb3_sac.Mutation("actor", "deepen", 1), seed=1, adam="keep")
    model.learn(200, reset_num_timesteps=False)

    fresh = SAC("MlpPolicy", "Pendulum-v1", seed=1, **kw)
    sb3_sac.restore(fresh, sb3_sac.snapshot(model))
    obs = _pendulum_obs(model)
    act = torch.as_tensor(np.stack([model.action_space.sample() for _ in range(64)]))
    with torch.no_grad():
        torch.testing.assert_close(fresh.actor(obs, deterministic=True), model.actor(obs, deterministic=True))
        for a, b in zip(fresh.critic(obs, act), model.critic(obs, act)):
            torch.testing.assert_close(a, b)
    assert fresh.replay_buffer.pos == model.replay_buffer.pos
    n = model.replay_buffer.pos
    np.testing.assert_array_equal(fresh.replay_buffer.observations[:n], model.replay_buffer.observations[:n])
    assert fresh.num_timesteps == model.num_timesteps
    fresh.learn(100, reset_num_timesteps=False)


def test_ppo_mutations_preserve_function():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    from morph import sb3_ppo

    kw = dict(n_steps=256, batch_size=64, device="cpu")
    model = PPO("MlpPolicy", "Pendulum-v1", seed=0, **kw)
    model.learn(512)
    obs = _pendulum_obs(model)

    def outputs(m):
        with torch.no_grad():
            d = m.policy.get_distribution(obs).distribution
            return d.mean, d.stddev, m.policy.predict_values(obs)

    ref = outputs(model)
    rng = random.Random(0)
    for i in range(10):
        mode = rng.choice(ops.MODES)
        m = rng.choice(sb3_ppo.valid_mutations(model, widen_amount=16, mode=mode))
        assert m.op != "deepen"  # PPO default activation is Tanh
        sb3_ppo.apply_mutation(model, m, seed=i, mode=mode, adam=rng.choice(sb3_ppo.ADAM_MODES))
        for a, b in zip(outputs(model), ref):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4, msg=lambda s: f"{m}\n{s}")

    opt_ids = {id(p) for g in model.policy.optimizer.param_groups for p in g["params"]}
    assert opt_ids == {id(p) for p in model.policy.parameters()}
    model.learn(512, reset_num_timesteps=False)  # training still runs
    assert model.num_timesteps == 1024  # learn is exact for multiples of n_steps

    # checkpoint round trip
    fresh = PPO("MlpPolicy", "Pendulum-v1", seed=1, **kw)
    sb3_ppo.restore(fresh, sb3_ppo.snapshot(model))
    for a, b in zip(outputs(fresh), outputs(model)):
        torch.testing.assert_close(a, b)
    assert sb3_ppo.arch_summary(fresh)["actor"] == sb3_ppo.arch_summary(model)["actor"]
    fresh.learn(256, reset_num_timesteps=False)


def test_ppo_adam_keep_carries_state():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    from morph import sb3_ppo

    model = PPO("MlpPolicy", "Pendulum-v1", n_steps=256, batch_size=64, seed=0, device="cpu")
    model.learn(512)
    opt = model.policy.optimizer
    lin0 = model.policy.mlp_extractor.policy_net[0]
    before_w = {k: v.clone() for k, v in opt.state[lin0.weight].items()}
    before_ls = {k: v.clone() for k, v in opt.state[model.policy.log_std].items()}

    sb3_ppo.apply_mutation(model, sb3_ppo.Mutation("actor", "widen", 0, 8), seed=0, adam="keep")
    after = model.policy.optimizer.state
    torch.testing.assert_close(after[lin0.weight]["exp_avg"][:64], before_w["exp_avg"])
    assert torch.all(after[lin0.weight]["exp_avg"][64:] == 0)
    for k in before_ls:  # parameter not owned by a Linear layer
        torch.testing.assert_close(after[model.policy.log_std][k], before_ls[k])
    model.learn(256, reset_num_timesteps=False)
