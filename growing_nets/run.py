"""Run one Kong & Sutton (2026) configuration.

Example (repo root):
    python -m growing_nets.run --method aen --dataset mnist --n-per-task 10000 --K 6500 --seed 0
    python -m growing_nets.run --method aen --grower spatial --genome growing_nets/configs/spatial_default.json
"""
import os

# Online SGD uses tiny matrix ops; multithreaded BLAS only adds overhead.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .data import TASK_TYPES, TaskStream, load_subset
from .growth import RandomGrower, SpatialGenome, SpatialGrower, growth_schedule
from .nets import CascadeNet, FixedMLP

METHODS = {
    "ffcnn": dict(kind="mlp"),
    "sgn": dict(kind="cascade", hh=True, freeze=True, prune="none"),
    "agn": dict(kind="cascade", hh=True, freeze=False, prune="none"),
    "aen": dict(kind="cascade", hh=True, freeze=False, prune="dead"),
    "aen_random": dict(kind="cascade", hh=True, freeze=False, prune="random"),
    "agn2": dict(kind="cascade", hh=False, freeze=False, prune="none"),
    "aen2": dict(kind="cascade", hh=False, freeze=False, prune="dead"),
}
DEFAULT_K = {10000: 6500, 40000: 24000}  # one new unit per task
DEFAULT_TASKS = {10000: 2000, 40000: 500}  # equal total samples (20M)


def git_info() -> dict:
    root = Path(__file__).resolve().parent.parent

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    return {"commit": git("rev-parse", "HEAD") or "unknown",
            "dirty": bool(git("status", "--porcelain"))}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=list(METHODS), required=True)
    p.add_argument("--grower", choices=["random", "spatial", "spatial_shuffled"], default="random",
                   help="spatial_shuffled: same per-unit connection counts as spatial, random placement")
    p.add_argument("--genome", type=str, default=None, help="JSON SpatialGenome (spatial grower)")
    p.add_argument("--dataset", choices=["mnist", "fmnist"], default="mnist")
    p.add_argument("--task-type", choices=list(TASK_TYPES), default="permuted_pixels",
                   help="permuted_labels keeps pixel layout (input locality meaningful)")
    p.add_argument("--n-per-task", type=int, default=10000)
    p.add_argument("--K", type=int, default=None, help="add a unit every K samples (per task)")
    p.add_argument("--n-tasks", type=int, default=None,
                   help="default: 2000 for N=10000, 500 for N=40000 (paper figures)")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--est-frac", type=float, default=0.05, help="fraction of N used to estimate dead units")
    p.add_argument("--init", choices=["torch_uniform", "kaiming_normal"], default="torch_uniform")
    p.add_argument("--ffcnn-layers", type=int, default=3)
    p.add_argument("--ffcnn-width", type=int, default=200)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--name", default=None)
    p.add_argument("--tag", default=None, help="label distinguishing otherwise identical configs (e.g. genome id)")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--log-every", type=int, default=1)
    return p.parse_args(argv)


def build(args, rng_model):
    spec = METHODS[args.method]
    dtype = np.dtype(args.dtype).type
    if spec["kind"] == "mlp":
        if args.grower != "random":
            raise SystemExit("--grower only applies to growing methods")
        net = FixedMLP(784, 10, [args.ffcnn_width] * args.ffcnn_layers, rng_model, dtype)
        return net, None
    if args.grower == "random":
        grower = RandomGrower(init=args.init)
    else:
        genome = SpatialGenome.from_json(args.genome) if args.genome else SpatialGenome()
        grower = SpatialGrower(genome, 784, 10, init=args.init,
                               shuffle=args.grower == "spatial_shuffled")
    net = CascadeNet(784, 10, rng_model, hidden_to_hidden=spec["hh"], freeze_old=spec["freeze"],
                     sparse=grower.sparse, dtype=dtype)
    return net, grower


def summarise(records, frac=0.1) -> dict:
    n = max(1, int(len(records) * frac))
    def mean(key, recs):
        vals = [r[key] for r in recs if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    first, last = records[:n], records[-n:]
    return {
        "n_tasks_done": len(records),
        "window": n,
        "acc_first": mean("acc", first),
        "acc_last": mean("acc", last),
        "acc_max": float(max(r["acc"] for r in records)),
        "dormancy_pre_last": mean("dormancy_pre", last),
        "hidden_end_last": mean("hidden_end", last),
        "connections_end_last": mean("connections_end", last),
    }


def save(path_base: Path, payload: dict):
    tmp = path_base.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path_base.with_suffix(".json"))
    s = payload["summary"]
    lines = [f"# {path_base.name}", f"started: {payload['started']}",
             f"git: {payload['git']['commit']} (dirty={payload['git']['dirty']})", "", "## config"]
    lines += [f"{k}: {v}" for k, v in payload["config"].items()]
    lines += ["", "## summary"] + [f"{k}: {v}" for k, v in s.items()]
    path_base.with_suffix(".txt").write_text("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    spec = METHODS[args.method]
    N = args.n_per_task
    K = args.K or DEFAULT_K.get(N)
    if spec["kind"] == "cascade" and K is None:
        raise SystemExit(f"--K required for n-per-task={N}")
    grow_at = set(growth_schedule(N, K)) if spec["kind"] == "cascade" else set()
    if args.n_tasks is None:
        if N not in DEFAULT_TASKS:
            raise SystemExit(f"--n-tasks required for n-per-task={N}")
        args.n_tasks = DEFAULT_TASKS[N]

    X, y = load_subset(args.dataset, N, args.data_dir)
    stream = TaskStream(X, y, args.seed, args.task_type)
    rng_model = np.random.default_rng([args.seed, 1])
    rng_est = np.random.default_rng([args.seed, 2])
    net, grower = build(args, rng_model)
    n_est = max(1, round(args.est_frac * N))

    name = args.name or "_".join(filter(None, [
        "ks", args.method, args.grower if grower else None, args.tag,
        f"{args.dataset}{N // 1000}k", "labelperm" if args.task_type == "permuted_labels" else None,
        f"K{K}" if grower else None, f"s{args.seed}"]))
    started = datetime.datetime.now()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_base = out_dir / f"{name}_{started.strftime('%Y%m%d-%H%M%S')}"

    config = {**vars(args), "K": K, "units_per_task": len(grow_at), "n_est": n_est,
              "grower_config": grower.config() if grower else None}
    payload = {"config": config, "git": git_info(), "started": started.isoformat(),
               "env": {"python": sys.version.split()[0], "numpy": np.__version__,
                       "platform": platform.platform()},
               "records": [], "summary": {}}
    records = payload["records"]
    print(f"[{name}] units/task={len(grow_at)} n_est={n_est} -> {path_base}.json", flush=True)

    try:
        for t in range(args.n_tasks):
            t0 = time.perf_counter()
            Xt, yt = stream.next_task()
            yt = yt.tolist()
            rec = {"task": t, "hidden_before_prune": net.H, "n_pruned": 0,
                   "dormancy_pre": None, "dormancy_post": None}

            # Start of task: estimate dead units (dormancy) and prune (AEN variants).
            if net.H > 0:
                dead = net.dead_units(Xt[rng_est.choice(N, n_est, replace=False)])
                rec["dormancy_pre"] = float(dead.mean())
                prune = spec.get("prune", "none")
                if prune == "dead":
                    to_prune = np.flatnonzero(dead)
                elif prune == "random":
                    k = int(rng_model.integers(0, net.H + 1))  # 0..H inclusive
                    to_prune = rng_model.choice(net.H, k, replace=False)
                else:
                    to_prune = np.array([], dtype=np.int64)
                if len(to_prune):  # FixedMLP has no prune(); it never reaches here with units to prune
                    net.prune(to_prune)
                rec["n_pruned"] = int(len(to_prune))
                if prune == "none":
                    rec["dormancy_post"] = rec["dormancy_pre"]
                elif net.H > 0:  # independent estimation sample
                    dead2 = net.dead_units(Xt[rng_est.choice(N, n_est, replace=False)])
                    rec["dormancy_post"] = float(dead2.mean())
            rec["hidden_start"] = net.H

            # Online training on the task.
            correct, loss_sum = 0, 0.0
            for i in range(N):
                if i in grow_at:
                    net.add_unit(grower.new_unit(net, rng_model), birth_task=t)
                c, l = net.step(Xt[i], yt[i], args.lr)
                correct += c
                loss_sum += l

            rec.update(acc=correct / N, loss=loss_sum / N, hidden_end=net.H,
                       connections_end=net.n_connections(), seconds=time.perf_counter() - t0)
            records.append(rec)

            if (t + 1) % args.log_every == 0:
                d = rec["dormancy_pre"]
                print(f"task {t:4d} acc={rec['acc']:.4f} H={net.H:4d} "
                      f"pruned={rec['n_pruned']:3d} dorm={'-' if d is None else f'{d:.3f}'} "
                      f"conn={rec['connections_end']} {rec['seconds']:.1f}s", flush=True)
            if (t + 1) % args.save_every == 0:
                payload["summary"] = summarise(records)
                save(path_base, payload)
    finally:
        if records:
            payload["summary"] = summarise(records)
            payload["finished"] = datetime.datetime.now().isoformat()
            save(path_base, payload)
            print(f"saved {path_base}.json", flush=True)


if __name__ == "__main__":
    main()
