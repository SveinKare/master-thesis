"""Re-plot a finished replay_schedule.py run without retraining anything.

Reads results/replay_<...>.json and writes, next to it (the original files are not touched):
  <stem>_replot_<timestamp>.png       mean over seeds, 95% bootstrap CI
  <stem>_replot_<timestamp>_iqm.png   IQM over seeds, 95% bootstrap CI
The summary (mean and IQM of final return and AUC, paired comparisons against schedule) is
printed to the console only. Both figures are shown at the end unless --no-show is given.

Bootstrap seeds derive from the replay's own master seed if the file has one, so the numbers
match what replay_schedule.py would print. Older files without one get a random bootstrap master
seed. Either way, the seed and the source file are printed and stored in the PNGs' metadata
(read them with e.g. PIL: Image.open(path).text); pass --bootstrap-seed to reproduce a re-plot.

Run from the repo root:
  python plot_replay.py results/replay_sac_Hopper-v5_<timestamp>.json
  python plot_replay.py <json> --conditions schedule baseline final_scratch
"""
from __future__ import annotations

import argparse
import inspect
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from evolve import git_commit, random_seed
from replay_schedule import plot_curves, summarize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("replay_json", help="results JSON written by replay_schedule.py")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="subset and order of conditions to show (default: all in the file)")
    p.add_argument("--bootstrap-seed", type=int, default=None,
                   help="master seed for bootstrap CIs (default: the replay's own, else random)")
    p.add_argument("--no-show", action="store_true", help="save the figures without showing them")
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


def main() -> None:
    cli = parse_args()
    src = Path(cli.replay_json)
    record, seed_source = load(src, cli.conditions, cli.bootstrap_seed)
    cfg = record["config"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = src.with_name(f"{src.stem}_replot_{stamp}")

    summary = summarize(record["results"], cfg["conditions"], cfg["replay_seed"])
    print_summary(summary, src, cfg["replay_seed"], seed_source, cfg["conditions"])

    meta = {"Source": str(src), "Description": f"bootstrap seed {cfg['replay_seed']} ({seed_source}); "
            f"conditions: {', '.join(cfg['conditions'])}; git commit: {git_commit()}"}
    kwargs = {"metadata": meta}
    if "metadata" not in inspect.signature(plot_curves).parameters:  # older replay_schedule.py
        kwargs = {}
        print("\nNOTE: your replay_schedule.py is an older version; the PNGs are saved without "
              "metadata, so note the bootstrap seed printed above.")
    plot_curves(record, f"{base}.png", "mean", **kwargs)
    plot_curves(record, f"{base}_iqm.png", "iqm", **kwargs)
    print(f"\nWritten: {base}.png / _iqm.png")
    if not cli.no_show:
        plt.show()


if __name__ == "__main__":
    main()
