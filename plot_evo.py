"""Plot a finished (or running) evolve.py run from its JSON, without retraining anything.

Reads results/evo_<...>.json and writes, next to it (the original files are not touched):
  <stem>_replot_<timestamp>.png
showing per generation: every individual's fitness (dots), population mean ±1 std, median,
and the best individual. The figure is shown at the end unless --no-show is given.

The best-individual curve is biased upward: it is the maximum of a noisy evaluation.
No randomness is involved, so no seeds are needed.

Run from the repo root:
  python plot_evo.py results/evo_ppo_Ant-v5_<timestamp>.json
  python plot_evo.py <json> --no-show
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evo_json", help="results JSON written by evolve.py")
    p.add_argument("--no-show", action="store_true", help="save the figure without showing it")
    return p.parse_args()


def plot(record: dict, path: str) -> None:
    cfg = record["config"]
    gens = record["generations"]
    if not gens:
        raise SystemExit("the file has no completed generations yet")
    x = np.array([g["generation"] for g in gens])
    fits = [np.array([i["fitness"] for i in g["individuals"]]) for g in gens]
    mean = np.array([f.mean() for f in fits])
    std = np.array([f.std() for f in fits])
    median = np.array([np.median(f) for f in fits])
    best = np.array([f.max() for f in fits])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for xi, f in zip(x, fits):
        ax.scatter(np.full(len(f), xi), f, s=8, color="grey", alpha=0.35, linewidths=0,
                   label="individuals" if xi == x[0] else None)
    ax.plot(x, mean, marker="o", markersize=3, label="population mean")
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, label="±1 std across individuals")
    ax.plot(x, median, linestyle=":", label="median")
    ax.plot(x, best, marker="s", markersize=3, linestyle="--", label="best individual (upward-biased)")
    ax.set_xlabel("generation")
    if "replicas" in cfg:
        ax.set_ylabel(f"fitness: {cfg['fitness_agg']} over {cfg['replicas']} replicas of\n"
                      f"mean of last {cfg['fitness_window']} evals ({cfg['eval_episodes']} episodes each)")
    else:  # runs before replicas existed
        ax.set_ylabel(f"return (mean of {cfg['eval_episodes']} eval episodes)")
    ax.set_title(f"{cfg.get('algo', 'sac').upper()} on {cfg['env']}: morphism evolution "
                 f"(pop {cfg['pop']}, {cfg['steps_per_gen']} steps/gen)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    cli = parse_args()
    src = Path(cli.evo_json)
    record = json.loads(src.read_text())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = src.with_name(f"{src.stem}_replot_{stamp}.png")
    plot(record, str(out))

    for g in record["generations"]:
        b = g["individuals"][0]
        print(f"gen {g['generation']:3d}  mean {g['mean']:9.1f} ± {g['std']:7.1f}  "
              f"median {g['median']:9.1f}  best {g['best']:9.1f}  "
              f"best arch: actor [{b['actor']}] critic [{b['critic']}]")
    print(f"\nWritten: {out}")
    if not cli.no_show:
        plt.show()


if __name__ == "__main__":
    main()
