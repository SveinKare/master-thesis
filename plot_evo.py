"""Plot a finished (or running) evolve.py run from its JSON, without retraining anything.

Reads results/evo_<...>.json and writes <same name>.png next to it (overwriting the PNG
evolve.py wrote for that run), showing per generation: every individual's fitness (dots), population mean ±1 std, median,
and the best individual. No title unless --title is given. Shown only with --show.

Fitness is the aggregate over replicas of each replica's mean evaluation return; the y-axis is
labelled "Mean reward". The best-individual curve is biased upward (maximum of noisy values).
No randomness is involved, so no seeds are needed.

Run from the repo root:
  python plot_evo.py results/evo_ppo_Ant-v5_<timestamp>.json
  python plot_evo.py <json> --title "PPO on Ant-v5" --show
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evo_json", help="results JSON written by evolve.py")
    p.add_argument("--title", default=None, help="figure title (default: none)")
    p.add_argument("--show", action="store_true", help="show the figure after saving it")
    return p.parse_args()


def plot(record: dict, path: str, title: str | None = None) -> None:
    gens = record["generations"]
    if not gens:
        raise SystemExit("the file has no completed generations yet")
    x = np.array([g["generation"] for g in gens])
    fits = [np.array([i["fitness"] for i in g["individuals"]]) for g in gens]
    mean = np.array([f.mean() for f in fits])
    std = np.array([f.std() for f in fits])
    median = np.array([np.median(f) for f in fits])
    best = np.array([f.max() for f in fits])

    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = np.concatenate([np.full(len(f), xi) for xi, f in zip(x, fits)])
    ax.scatter(xs, np.concatenate(fits), s=8, color="grey", alpha=0.35, linewidths=0, label="individuals")
    line, = ax.plot(x, mean, linewidth=1.8, label="mean ± std")
    ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.2, linewidth=0)
    ax.plot(x, median, linewidth=1.2, linestyle=":", label="median")
    ax.plot(x, best, linewidth=1.2, linestyle="--", label="best")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean reward")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if title:
        ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    cli = parse_args()
    src = Path(cli.evo_json)
    record = json.loads(src.read_text())
    out = src.with_suffix(".png")
    plot(record, str(out), cli.title)

    for g in record["generations"]:
        b = g["individuals"][0]
        print(f"gen {g['generation']:3d}  mean {g['mean']:9.1f} ± {g['std']:7.1f}  "
              f"median {g['median']:9.1f}  best {g['best']:9.1f}  "
              f"best arch: actor [{b['actor']}] critic [{b['critic']}]")
    print(f"\nWritten: {out}")
    if cli.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
