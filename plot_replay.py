"""Re-plot a finished replay_schedule.py run without retraining anything.

Reads results/replay_<...>.json and writes <same name>.png next to it: mean over seeds with
a 95% bootstrap CI. This overwrites the PNG replay_schedule.py wrote for that run. The summary (mean and IQM of final return and AUC, paired comparisons against schedule) is
printed to the console only. The figure is shown at the end only with --show.

The figure has no title unless --title is given. In the legend, final_scratch is labelled
"regular" (the data and the printed summary keep the original condition names).

Bootstrap seeds derive from the replay's own master seed if the file has one, so the CIs
match what replay_schedule.py would draw. Older files without one get a random bootstrap master
seed. Either way, the seed and the source file are printed and stored in the PNGs' metadata
(read them with e.g. PIL: Image.open(path).text); pass --bootstrap-seed to reproduce a re-plot.

Run from the repo root:
  python plot_replay.py results/replay_ppo_Ant-v5_<...>.json
  python plot_replay.py <json> --conditions final_scratch schedule --title "Ant-v5" --show
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from evolve import derive_seed, git_commit, random_seed
from replay_schedule import SEED_BOOTSTRAP, STATS, _stat_rows, bootstrap_ci, summarize

LABELS = {"final_scratch": "regular"}  # legend names; anything not listed is shown as is


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("replay_json", help="results JSON written by replay_schedule.py")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="subset and order of conditions to show (default: all in the file)")
    p.add_argument("--bootstrap-seed", type=int, default=None,
                   help="master seed for bootstrap CIs (default: the replay's own, else random)")
    p.add_argument("--title", default=None, help="figure title (default: none)")
    p.add_argument("--show", action="store_true", help="show the figure after saving it")
    return p.parse_args()


def load(path: Path, conditions: list[str] | None, bootstrap_seed: int | None) -> tuple[dict, str]:
    rec = json.loads(path.read_text())
    cfg = dict(rec["config"])
    cfg.setdefault("algo", "sac")
    results = [dict(r) for r in rec["results"]]

    # seed_index pairs runs across conditions; older files only have the seed value
    if any("seed_index" not in r for r in results):
        order = {s: i for i, s in enumerate(rec.get("seeds") or sorted({r["seed"] for r in results}))}
        for r in results:
            r["seed_index"] = order[r["seed"]]

    present = list(dict.fromkeys(r["condition"] for r in results))
    conds = conditions or [c for c in cfg.get("conditions", present) if c in present]
    missing = [c for c in conds if c not in present]
    if missing:
        raise SystemExit(f"conditions not in the file: {missing} (available: {present})")
    seed_sets = {c: sorted(r["seed_index"] for r in results if r["condition"] == c) for c in conds}
    if len({tuple(v) for v in seed_sets.values()}) > 1:
        raise SystemExit(f"conditions do not share the same seeds, so they cannot be paired: {seed_sets}")

    if bootstrap_seed is not None:
        master, source = bootstrap_seed, "given"
    elif cfg.get("replay_seed") is not None:
        master, source = cfg["replay_seed"], "the replay's master seed"
    else:
        master, source = random_seed(), "random (file has no master seed)"
    cfg["replay_seed"] = master
    cfg["conditions"] = conds
    return {**rec, "config": cfg, "results": [r for r in results if r["condition"] in conds]}, source


def print_summary(summary: dict, src: Path, master: int, seed_source: str, conds: list[str]) -> None:
    print(f"source:          {src}")
    print(f"bootstrap seed:  {master} ({seed_source})")
    print(f"conditions:      {', '.join(conds)}\n")
    for k, v in summary.items():
        lo, hi = v["ci95"]
        extra = f"  P(schedule better) {v['p_better']:.2f}" if "p_better" in v else ""
        print(f"{k:36s} {v['stat']:4s} {v['estimate']:9.1f}  95% CI [{lo:9.1f}, {hi:9.1f}]  "
              f"n={v['n']}{extra}")


def _steps(x, _pos) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:g}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:g}k"
    return f"{x:g}"


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)


def plot_curves(record: dict, path: str, *, title: str | None, metadata: dict) -> None:
    """Learning curves: mean over seeds per evaluation point with a 95% bootstrap CI.
    The CI seeds are derived exactly as in replay_schedule.plot_curves."""
    cfg = record["config"]
    stat = "mean"
    master, stat_idx = cfg["replay_seed"], STATS.index(stat)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for ci_idx, c in enumerate(cfg["conditions"]):
        rs = [r for r in record["results"] if r["condition"] == c]
        if not rs:
            continue
        steps = [p["step"] for p in rs[0]["curve"]]
        y = np.array([[p["mean"] for p in r["curve"]] for r in rs])  # seeds x eval points
        center = _stat_rows(y.T, stat)
        ci = np.array([bootstrap_ci(y[:, j], derive_seed(master, SEED_BOOTSTRAP, 10**6, stat_idx, ci_idx, j), stat)
                       for j in range(y.shape[1])])
        line, = ax.plot(steps, center, linewidth=1.8, label=LABELS.get(c, c))
        ax.fill_between(steps, ci[:, 0], ci[:, 1], color=line.get_color(), alpha=0.2, linewidth=0)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean reward")
    ax.xaxis.set_major_formatter(FuncFormatter(_steps))
    if title:
        ax.set_title(title)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, metadata=metadata)  # PNG text chunks, e.g. seeds and source


def main() -> None:
    cli = parse_args()
    src = Path(cli.replay_json)
    record, seed_source = load(src, cli.conditions, cli.bootstrap_seed)
    cfg = record["config"]
    out = src.with_suffix(".png")

    summary = summarize(record["results"], cfg["conditions"], cfg["replay_seed"])
    print_summary(summary, src, cfg["replay_seed"], seed_source, cfg["conditions"])

    meta = {"Source": str(src), "Description": f"bootstrap seed {cfg['replay_seed']} ({seed_source}); "
            f"conditions: {', '.join(cfg['conditions'])}; git commit: {git_commit()}"}
    plot_curves(record, str(out), title=cli.title, metadata=meta)
    print(f"\nWritten: {out}")
    if cli.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
