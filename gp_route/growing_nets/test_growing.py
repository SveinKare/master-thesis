"""Correctness tests. Run from repo root:
    python -m pytest growing_nets        (if pytest is installed)
    python -m growing_nets.test_growing  (no pytest)
"""
import numpy as np

from growing_nets.growth import RandomGrower, SpatialGenome, SpatialGrower, growth_schedule
from growing_nets.nets import CascadeNet, FixedMLP

D, O = 16, 4  # 4x4 "image", 4 classes


def _cascade(hh=True, freeze=False, spatial=False, n_units=5, seed=0):
    rng = np.random.default_rng(seed)
    if spatial:
        genome = SpatialGenome(dim=3, conn_scale=0.5)
        grower = SpatialGrower(genome, D, O)
    else:
        grower = RandomGrower()
    net = CascadeNet(D, O, rng, hidden_to_hidden=hh, freeze_old=freeze,
                     sparse=grower.sparse, dtype=np.float64)
    for _ in range(n_units):
        net.add_unit(grower.new_unit(net, rng), birth_task=0)
    return net, rng


def _fd_check(net, x, y, params, rng, eps=1e-6, n_check=15, tol=1e-6):
    _, _, g = net.compute_grads(x, y)
    for name in params:
        P = getattr(net, name)
        for fi in rng.choice(P.size, min(n_check, P.size), replace=False):
            idx = np.unravel_index(fi, P.shape)
            old = P[idx]
            P[idx] = old + eps
            lp = net.loss(x, y)
            P[idx] = old - eps
            lm = net.loss(x, y)
            P[idx] = old
            fd = (lp - lm) / (2 * eps)
            assert abs(fd - g[name][idx]) < tol * max(1.0, abs(fd)), (name, idx, fd, g[name][idx])


def test_cascade_gradients():
    net, rng = _cascade(hh=True)
    x, y = rng.random(D), 2
    _fd_check(net, x, y, ["A", "c", "U", "b", "V", "C"], rng)


def test_two_layer_gradients():
    net, rng = _cascade(hh=False)
    x, y = rng.random(D), 1
    _fd_check(net, x, y, ["A", "c", "U", "b", "C"], rng)


def test_mlp_gradients():
    rng = np.random.default_rng(1)
    net = FixedMLP(D, O, [7, 5], rng, dtype=np.float64)
    x, y = rng.random(D), 3
    _, _, g = net.compute_grads(x, y)
    eps = 1e-6
    for l, W in enumerate(net.W):
        for fi in rng.choice(W.size, min(10, W.size), replace=False):
            idx = np.unravel_index(fi, W.shape)
            old = W[idx]
            W[idx] = old + eps
            lp = net.loss(x, y)
            W[idx] = old - eps
            lm = net.loss(x, y)
            W[idx] = old
            fd = (lp - lm) / (2 * eps)
            assert abs(fd - g["W"][l][idx]) < 1e-6 * max(1.0, abs(fd))


def test_forward_batch_matches_forward():
    for hh in (True, False):
        net, rng = _cascade(hh=hh)
        X = rng.random((8, D))
        O_b, H_b = net.forward_batch(X.copy())
        for j in range(8):
            o, _, h = net.forward(X[j])
            assert np.allclose(o, O_b[j]) and np.allclose(h, H_b[j])


def test_prune_dead_unit_preserves_outputs():
    net, rng = _cascade(hh=True, n_units=5)
    net.U[2] = 0.0
    net.V[2] = 0.0
    net.b[2] = -1.0  # unit 2 is dead on every input
    X = rng.random((32, D))
    dead = net.dead_units(X)
    assert dead[2]
    before = net.forward_batch(X.copy())[0]
    uids = net.attrs["uid"].copy()
    net.prune(np.flatnonzero(dead))
    after = net.forward_batch(X.copy())[0]
    # Mathematically identical (dead units contribute exact zeros), but BLAS may sum the
    # remaining terms in a different order once the inner dimension shrinks, so compare
    # to float64 rounding level. A real pruning bug gives differences of order 1e-2.
    diff = float(np.abs(before - after).max())
    assert diff < 1e-12, f"max |before - after| = {diff:.3e}"
    assert 2 not in net.attrs["uid"] and len(net.attrs["uid"]) == len(uids) - dead.sum()


def test_sgn_freezes_old_units():
    net, rng = _cascade(hh=True, freeze=True, n_units=4)
    net.U[3] = np.abs(net.U[3])
    net.V[3] = np.abs(net.V[3])
    net.b[3] = 0.5  # newest unit active on all (non-negative) inputs
    U0, V0, b0, C0 = net.U.copy(), net.V.copy(), net.b.copy(), net.C.copy()
    for _ in range(50):
        net.step(rng.random(D), int(rng.integers(O)), 0.1)
    assert np.array_equal(net.U[:3], U0[:3]) and np.array_equal(net.b[:3], b0[:3])
    assert np.array_equal(net.V[:3], V0[:3])
    assert not np.array_equal(net.U[3], U0[3])          # newest unit learns
    assert not np.array_equal(net.C, C0)                # outgoing weights adaptive


def test_cascade_V_stays_strictly_lower():
    net, rng = _cascade(hh=True)
    for _ in range(50):
        net.step(rng.random(D), int(rng.integers(O)), 0.1)
    assert np.all(np.triu(net.V) == 0)


def test_spatial_masks_respected():
    net, rng = _cascade(hh=True, spatial=True, n_units=6)
    for _ in range(100):
        net.step(rng.random(D), int(rng.integers(O)), 0.1)
    assert np.all(net.U[net.MU == 0] == 0)
    assert np.all(net.C[net.MC == 0] == 0)
    assert np.all(net.V[net.MV == 0] == 0)
    assert net.attrs["pos"].shape == (6, 3)
    net.prune([0, 3])
    assert net.attrs["pos"].shape == (4, 3) and net.MU.shape == (4, D)


def test_shuffled_spatial_preserves_counts():
    genome = SpatialGenome(dim=3, conn_scale=0.5)
    nets = [CascadeNet(D, O, np.random.default_rng(0), sparse=True, dtype=np.float64) for _ in range(2)]
    growers = [SpatialGrower(genome, D, O), SpatialGrower(genome, D, O, shuffle=True)]
    for i in range(6):  # same seed per unit -> same position and masks before shuffling
        for net, gr in zip(nets, growers):
            net.add_unit(gr.new_unit(net, np.random.default_rng([7, i])))
    assert np.array_equal(nets[0].MU.sum(1), nets[1].MU.sum(1))
    assert np.array_equal(nets[0].MC.sum(0), nets[1].MC.sum(0))


def test_n_connections_dense():
    net, _ = _cascade(hh=True, n_units=5)
    H = 5
    assert net.n_connections() == D * O + H * D + H * O + H * (H - 1) // 2
    net2, _ = _cascade(hh=False, n_units=5)
    assert net2.n_connections() == D * O + H * D + H * O


def test_task_streams():
    from growing_nets.data import TaskStream
    rng = np.random.default_rng(0)
    X = rng.random((50, D)).astype(np.float32)
    y = np.repeat(np.arange(10), 5)
    # label-permuted: same images (rows unchanged), consistent class -> label map per task
    Xt, yt = TaskStream(X, y, seed=0, task_type="permuted_labels").next_task()
    rows = {r.tobytes(): i for i, r in enumerate(X)}
    src = np.array([rows[r.tobytes()] for r in Xt])
    mapping = {}
    for s, lab in zip(src, yt):
        assert mapping.setdefault(y[s], lab) == lab
    assert sorted(mapping.values()) == list(range(10))
    # pixel-permuted: labels unchanged, each row is a permutation of its source row
    Xp, yp = TaskStream(X, y, seed=0, task_type="permuted_pixels").next_task()
    sorted_rows = {np.sort(r).tobytes(): y[i] for i, r in enumerate(X)}
    for r, lab in zip(Xp, yp):
        assert sorted_rows[np.sort(r).tobytes()] == lab  # same pixel values, original label


def test_growth_schedule_matches_paper():
    assert len(growth_schedule(10000, 6500)) == 1
    assert len(growth_schedule(10000, 4000)) == 2
    assert len(growth_schedule(10000, 3000)) == 3
    assert len(growth_schedule(40000, 24000)) == 1
    assert len(growth_schedule(40000, 12000)) == 3


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
