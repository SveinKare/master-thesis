"""Sweep over randomly sampled spatial genomes.

    python -m growing_nets.sweep run --n-genomes 5 --n-tasks 200 --seeds 0 --workers 6
    python -m growing_nets.sweep summarize results/sweeps/<sweep_dir>

`run` samples genomes from a broad prior and, per seed, launches:
  - one random-growth baseline (dense new units),
  - each genome with --grower spatial,
  - each genome with --grower spatial_shuffled (same connection counts, random placement).
All runs with the same seed see the same task sequence. Runs execute in parallel as
separate processes; each writes its own log and result JSON into the sweep directory.

When all runs finish, the learning curves of every run are saved to <sweep_dir>/curves.png
and shown in a window (--no-show to skip the window). Colour = genome, dashed = shuffled control.

`summarize` prints a table and saves a dot plot (accuracy over the last 10% of tasks and
final hidden units, per genome, spatial vs shuffled, with the random baseline as reference).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .data import TASK_TYPES
from .growth import SpatialGenome, default_layout
from .run import git_info


# ------------------------------------------------------------------ genome prior
def sample_genome(rng, dim: int) -> SpatialGenome:
    """Broad prior: 1-3 components anywhere in the unit cube, log-uniform widths."""
    k = int(rng.integers(1, 4))
    return SpatialGenome(
        dim=dim,
        weights=rng.dirichlet(np.ones(k)).round(4).tolist(),
        means=rng.uniform(0.0, 1.0, (k, dim)).round(4).tolist(),
        stds=np.exp(rng.uniform(np.log(0.05), np.log(0.4), (k, dim))).round(4).tolist(),
        conn_scale=round(float(np.exp(rng.uniform(np.log(0.1), np.log(0.6)))), 4),
        p_max=round(float(rng.uniform(0.3, 1.0)), 4),
    )


def expected_degree(g: SpatialGenome, n_in=784, n_out=10, n_samples=2000, seed=0) -> dict:
    """Monte Carlo estimate of a new unit's expected input and output connections
    (before the at-least-one fix). Hidden-hidden degree depends on the population and is omitted."""
    rng = np.random.default_rng(seed)
    inp, out = default_layout(n_in, n_out, g.dim)
    w = np.asarray(g.weights, float)
    comp = rng.choice(len(w), size=n_samples, p=w / w.sum())
    pos = np.asarray(g.means)[comp] + np.asarray(g.stds)[comp] * rng.standard_normal((n_samples, g.dim))

    def deg(targets):
        d = np.linalg.norm(pos[:, None, :] - targets[None, :, :], axis=2)
        return float((g.p_max * np.exp(-0.5 * (d / g.conn_scale) ** 2)).sum(1).mean())

    return {"in_mean": deg(inp), "out_mean": deg(out)}


# ------------------------------------------------------------------ run
def cmd_run(args):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    sweep_dir = Path(args.results_dir) / f"{args.name}_{stamp}"
    (sweep_dir / "genomes").mkdir(parents=True)
    (sweep_dir / "logs").mkdir()

    rng = np.random.default_rng(args.genome_seed)
    genomes = {}
    for i in range(args.n_genomes):
        g = sample_genome(rng, args.dim)
        path = sweep_dir / "genomes" / f"g{i}.json"
        path.write_text(json.dumps(g.to_dict(), indent=1))
        genomes[f"g{i}"] = {"path": str(path), "genome": g.to_dict(), "degree": expected_degree(g)}

    data_args = ["--dataset", args.dataset, "--n-per-task", str(args.n_per_task),
                 "--task-type", args.task_type, "--n-tasks", str(args.n_tasks),
                 "--results-dir", str(sweep_dir), "--save-every", "10", "--log-every", "10"]
    common = ["--method", args.method] + data_args
    if args.K:
        common += ["--K", str(args.K)]
    jobs = []
    for seed in args.seeds:
        if args.ffcnn:
            jobs.append((f"ffcnn_s{seed}", ["--method", "ffcnn"] + data_args + ["--seed", str(seed)]))
        if not args.no_baseline:
            jobs.append((f"random_s{seed}", common + ["--grower", "random", "--seed", str(seed)]))
        for gid, info in genomes.items():
            growers = ["spatial"] if args.no_control else ["spatial", "spatial_shuffled"]
            for gr in growers:
                jobs.append((f"{gr}_{gid}_s{seed}", common + [
                    "--grower", gr, "--genome", info["path"], "--tag", gid, "--seed", str(seed)]))

    manifest = {"sweep": vars(args), "git": git_info(), "started": stamp, "genomes": genomes,
                "jobs": [{"id": j, "args": a} for j, a in jobs]}
    (sweep_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    print(f"sweep dir: {sweep_dir}")
    for gid, info in genomes.items():
        d = info["degree"]
        print(f"  {gid}: {len(info['genome']['weights'])} comp, conn_scale={info['genome']['conn_scale']}, "
              f"p_max={info['genome']['p_max']}, E[in]~{d['in_mean']:.0f}, E[out]~{d['out_mean']:.1f}")
    print(f"{len(jobs)} runs on {args.workers} workers")

    def launch(job_id, job_args):
        t0 = time.time()
        with open(sweep_dir / "logs" / f"{job_id}.log", "w") as log:
            rc = subprocess.run([sys.executable, "-m", "growing_nets.run", *job_args],
                                stdout=log, stderr=subprocess.STDOUT).returncode
        return job_id, rc, time.time() - t0

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(launch, j, a) for j, a in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            job_id, rc, secs = fut.result()
            status = "ok" if rc == 0 else f"FAILED (rc={rc}, see logs/{job_id}.log)"
            print(f"[{n}/{len(jobs)}] {job_id}: {status} {secs / 60:.1f} min", flush=True)
            if rc:
                failed.append(job_id)
    print(f"done; {len(failed)} failed" + (f": {failed}" if failed else ""))
    if len(failed) == len(jobs):
        return

    # Learning curves of all runs: saved to <sweep_dir>/curves.png/.pdf and shown as a popup.
    from . import plot
    plot_args = [str(sweep_dir), "--out", str(sweep_dir / "curves"),
                 "--bin", str(max(1, args.n_tasks // 200))]
    if not args.no_show:
        plot_args.append("--show")
    plot.main(plot_args)
    print(f"per-genome dot plot: python -m growing_nets.sweep summarize {sweep_dir}")


# ------------------------------------------------------------------ summarize
def cmd_summarize(args):
    import matplotlib.pyplot as plt
    from .plot import INK, INK2, MUTED, SERIES, SURFACE, style

    sweep_dir = Path(args.sweep_dir)
    manifest = json.loads((sweep_dir / "manifest.json").read_text())
    genomes = manifest["genomes"]

    stats = defaultdict(list)  # (grower, tag) -> list of per-seed dicts
    for f in sorted(sweep_dir.glob("*.json")):
        if f.name == "manifest.json":
            continue
        run = json.loads(f.read_text())
        recs = run.get("records") or []
        if not recs:
            continue
        cfg = run["config"]
        if cfg["method"] == "ffcnn":  # shown in the curves plot, not in the per-genome summary
            continue
        w = max(1, len(recs) // 10)
        stats[(cfg["grower"], cfg.get("tag"))].append({
            "seed": cfg["seed"], "tasks": len(recs),
            "acc_last": float(np.mean([r["acc"] for r in recs[-w:]])),
            "acc_mean": float(np.mean([r["acc"] for r in recs])),
            "hidden_end": recs[-1]["hidden_end"],
            "conn_end": recs[-1]["connections_end"],
        })

    def agg(key, field):
        vals = [s[field] for s in stats.get(key, [])]
        return (float(np.mean(vals)), vals) if vals else (np.nan, [])

    head = ["genome", "grower", "seeds", "tasks", "E[in]", "acc last10%", "acc mean", "H end", "conn end"]
    rows = []
    for key in [("random", None)] + [(gr, gid) for gid in genomes for gr in ("spatial", "spatial_shuffled")]:
        if key not in stats:
            continue
        gid = key[1] or "-"
        deg = f"{genomes[gid]['degree']['in_mean']:.0f}" if gid in genomes else "784"
        rows.append([gid, key[0], str(len(stats[key])), str(min(s["tasks"] for s in stats[key])), deg,
                     f"{agg(key, 'acc_last')[0]:.4f}", f"{agg(key, 'acc_mean')[0]:.4f}",
                     f"{agg(key, 'hidden_end')[0]:.0f}", f"{agg(key, 'conn_end')[0]:.0f}"])
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(c.ljust(wd) for c, wd in zip(r, widths)))

    gids = list(genomes)
    x = np.arange(len(gids))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    panels = [("acc_last", "Online accuracy, last 10% of tasks"), ("hidden_end", "Hidden units at end")]
    for ax, (field, title) in zip(axes, panels):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        base, base_vals = agg(("random", None), field)
        if base_vals:
            ax.axhline(base, color=INK2, linestyle="--", linewidth=1.2, label="Random growth (dense)")
        for off, gr, color, lbl in [(-0.12, "spatial", SERIES[0], "Spatial"),
                                    (0.12, "spatial_shuffled", SERIES[1], "Shuffled spatial (control)")]:
            means = [agg((gr, g), field)[0] for g in gids]
            ax.plot(x + off, means, "o", markersize=8, color=color, label=lbl,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none")
            for xi, g in zip(x, gids):  # individual seeds
                vals = agg((gr, g), field)[1]
                if len(vals) > 1:
                    ax.plot([xi + off] * len(vals), vals, ".", color=color, alpha=0.4, markersize=5)
        ax.set_xticks(x, [f"{g}\nE[in]≈{genomes[g]['degree']['in_mean']:.0f}" for g in gids])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    n_seeds = sorted({len(v) for v in stats.values()})
    fig.text(0.5, 0.01, f"seeds per point: {n_seeds}; large marker = mean, small = individual seeds",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    out = sweep_dir / "summary"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"saved {out.with_suffix('.png')} and .pdf")
    if args.show:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--name", default="spatial_sweep")
    r.add_argument("--n-genomes", type=int, default=5)
    r.add_argument("--genome-seed", type=int, default=0, help="seed for sampling genomes")
    r.add_argument("--dim", type=int, choices=[2, 3], default=3)
    r.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds")
    r.add_argument("--method", default="aen", choices=["sgn", "agn", "aen", "aen_random", "agn2", "aen2"])
    r.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist"])
    r.add_argument("--task-type", default="permuted_pixels", choices=list(TASK_TYPES))
    r.add_argument("--ffcnn", action="store_true",
                   help="also run the fixed F-FCNN per seed (checks that plasticity is lost at all)")
    r.add_argument("--n-per-task", type=int, default=10000)
    r.add_argument("--K", type=int, default=None)
    r.add_argument("--n-tasks", type=int, default=200)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--no-baseline", action="store_true", help="skip the random-growth baseline")
    r.add_argument("--no-control", action="store_true", help="skip the shuffled-spatial control")
    r.add_argument("--results-dir", default="results/sweeps")
    r.add_argument("--no-show", action="store_true",
                   help="save the curves figure without a popup (e.g. on the supercomputer)")

    s = sub.add_parser("summarize")
    s.add_argument("sweep_dir")
    s.add_argument("--show", action="store_true")

    args = p.parse_args(argv)
    cmd_run(args) if args.cmd == "run" else cmd_summarize(args)


if __name__ == "__main__":
    main()
