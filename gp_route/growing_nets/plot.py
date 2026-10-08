"""Plot results written by growing_nets.run.

Examples (repo root; quote globs, Windows does not expand them):
    python -m growing_nets.plot results
    python -m growing_nets.plot "results/ks_*_mnist10k_*.json" --out results/plots/check200
    python -m growing_nets.plot results --bin 10 --show

Runs with the same configuration but different seeds are averaged (mean line, +/-1 standard
error band). Four panels, one measure each: online accuracy, dead-unit fraction, hidden
units and connections. Saves <out>.png and <out>.pdf and prints a summary table.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Categorical palette in fixed order (validated reference palette, light surface).
# Colours are assigned in the canonical order of the series present, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"

METHOD_RANK = ["ffcnn", "sgn", "agn", "agn2", "aen", "aen2", "aen_random"]
GROWER_RANK = ["random", "spatial", "spatial_shuffled"]
METHOD_NAME = {"ffcnn": "F-FCNN", "sgn": "SGN", "agn": "AGN", "agn2": "Two-layer AGN",
               "aen": "AEN", "aen2": "Two-layer AEN", "aen_random": "AEN (random pruning)"}
GROWER_SUFFIX = {"random": "", "spatial": " + spatial", "spatial_shuffled": " + shuffled spatial"}
LINESTYLE = {"spatial_shuffled": "--"}  # composite mode; everything else solid
GROWER_LEGEND = {"spatial": "spatial", "spatial_shuffled": "shuffled spatial (control)"}


# ------------------------------------------------------------------ loading
def expand(patterns) -> list[Path]:
    files = []
    for p in patterns:
        P = Path(p)
        files += sorted(P.glob("*.json")) if P.is_dir() else [Path(f) for f in sorted(glob.glob(p))]
    return list(dict.fromkeys(files))


def group_key(cfg) -> tuple:
    """(method, grower, dataset, N, K or arch, tag, task_type)."""
    tag = cfg.get("tag")
    task = cfg.get("task_type", "permuted_pixels")  # older runs predate the option
    if cfg["method"] == "ffcnn":
        arch = f"{cfg['ffcnn_layers']}x{cfg['ffcnn_width']}"
        return ("ffcnn", None, cfg["dataset"], cfg["n_per_task"], arch, tag, task)
    return (cfg["method"], cfg["grower"], cfg["dataset"], cfg["n_per_task"], cfg["K"], tag, task)


def sort_key(key) -> tuple:
    method, grower, dataset, n, k, tag, task = key
    return (task, dataset, n, METHOD_RANK.index(method) if method in METHOD_RANK else 99,
            GROWER_RANK.index(grower) if grower in GROWER_RANK else -1, str(k), str(tag))


def load(files) -> tuple[dict[tuple, list[dict]], dict[str, dict]]:
    """Group runs by configuration; for duplicate (config, seed) keep the latest run.
    Also returns genome info (tag -> manifest entry) from any sweep manifest.json."""
    latest: dict[tuple, dict] = {}
    genome_info: dict[str, dict] = {}
    for f in files:
        try:
            run = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"skip {f}: {e}")
            continue
        if f.name == "manifest.json":
            genome_info.update(run.get("genomes", {}))
            continue
        if "records" not in run or not run["records"]:
            print(f"skip {f}: no records")
            continue
        cfg = run["config"]
        k = (group_key(cfg), cfg["seed"])
        if k in latest and latest[k]["started"] >= run["started"]:
            print(f"skip {f}: older duplicate of seed {cfg['seed']}")
            continue
        run["_file"] = f.name
        latest[k] = run
    groups = defaultdict(list)
    for (gk, _), run in latest.items():
        groups[gk].append(run)
    return dict(sorted(groups.items(), key=lambda kv: sort_key(kv[0]))), genome_info


def make_labels(keys) -> dict[tuple, str]:
    vary_data = len({(k[2], k[3]) for k in keys}) > 1
    vary_task = len({k[6] for k in keys}) > 1
    vary_K = len({(k[0], k[1], k[2], k[3], k[5], k[6]) for k in keys if k[0] != "ffcnn"}) < \
        len([k for k in keys if k[0] != "ffcnn"])
    labels = {}
    for k in keys:
        method, grower, dataset, n, kk, tag, task = k
        s = METHOD_NAME.get(method, method)
        s += f" {kk.replace('x', '×')}" if method == "ffcnn" else GROWER_SUFFIX.get(grower, f" + {grower}")
        if tag:
            s += f" ({tag})"
        if vary_K and method != "ffcnn":
            s += f", K={kk}"
        if vary_data:
            s += f" [{dataset} N={n}]"
        if vary_task:
            s += " [label-permuted]" if task == "permuted_labels" else " [pixel-permuted]"
        labels[k] = s
    return labels


# ------------------------------------------------------------------ aggregation
def field_matrix(runs, field) -> np.ndarray:
    """(seeds, tasks) array, truncated to the shortest run; None -> NaN."""
    T = min(len(r["records"]) for r in runs)
    return np.array([[np.nan if rec.get(field) is None else rec[field]
                      for rec in r["records"][:T]] for r in runs], dtype=float)


def binned(arr, b) -> tuple[np.ndarray, np.ndarray]:
    S, T = arr.shape
    nb = T // b
    if nb == 0:
        return np.arange(T), arr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(arr[:, : nb * b].reshape(S, nb, b), axis=2)
    x = np.arange(nb) * b + (b - 1) / 2
    return x, out


def mean_se(arr) -> tuple[np.ndarray, np.ndarray | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(arr, axis=0)
        n = np.sum(~np.isnan(arr), axis=0)
        if arr.shape[0] < 2:
            return m, None
        se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return m, se


# ------------------------------------------------------------------ plotting
def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9, width=0.8)
    ax.grid(axis="y", color=MUTED, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def encoding(groups, labels, genome_info):
    """Colour and line style per series, plus legend handles.

    Plain (no tagged runs): one colour per series.
    Composite (sweep runs, tagged by genome): colour = genome (untagged series such as the
    random-growth baseline get their own colour first), line style = grower
    (solid = spatial, dashed = shuffled control). Keeps <= 8 hues for 5+ genomes x 2 growers.
    """
    keys = list(groups)
    too_many = lambda n: SystemExit(f"{n} colours needed > {len(SERIES)}: plot a subset "
                                    "(no generated extra hues).")
    if not any(k[5] for k in keys):
        if len(keys) > len(SERIES):
            raise too_many(len(keys))
        styles = {k: (c, "-") for k, c in zip(keys, SERIES)}
        handles = [Line2D([], [], color=c, linewidth=1.6, label=labels[k]) for k, (c, _) in styles.items()]
        return styles, handles

    untagged = [k for k in keys if not k[5]]
    tags = sorted({k[5] for k in keys if k[5]}, key=_natural)
    entities = untagged + tags
    if len(entities) > len(SERIES):
        raise too_many(len(entities))
    colour = dict(zip(entities, SERIES))
    styles = {k: (colour[k[5] or k], LINESTYLE.get(k[1], "-")) for k in keys}

    handles = []
    for k in untagged:
        lbl = labels[k] + (" + random growth" if k[1] == "random" else "")
        handles.append(Line2D([], [], color=colour[k], linewidth=1.6, label=lbl))
    for t in tags:
        deg = genome_info.get(t, {}).get("degree", {}).get("in_mean")
        lbl = t + (f" (E[in]≈{deg:.0f})" if deg is not None else "")
        handles.append(Line2D([], [], color=colour[t], linewidth=1.6, label=lbl))
    for gr in [g for g in GROWER_RANK if any(k[5] and k[1] == g for k in keys)]:
        handles.append(Line2D([], [], color=INK2, linewidth=1.6, linestyle=LINESTYLE.get(gr, "-"),
                              label=GROWER_LEGEND.get(gr, gr)))
    return styles, handles


def plot(groups, labels, out: Path, b: int, dormancy: str, log_size: bool, show: bool,
         genome_info=None):
    styles, handles = encoding(groups, labels, genome_info or {})
    panels = [
        ("acc", "Online accuracy", False),
        (f"dormancy_{dormancy}", f"Dead hidden units (fraction, {dormancy}-pruning)", False),
        ("hidden_end", "Hidden units", log_size),
        ("connections_end", "Connections", log_size),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, facecolor=SURFACE)
    for ax, (field, title, log) in zip(axes.flat, panels):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        for key, runs in groups.items():
            color, ls = styles[key]
            x, arr = binned(field_matrix(runs, field), b)
            m, se = mean_se(arr)
            ax.plot(x, m, color=color, linestyle=ls, linewidth=1.6)
            if se is not None:
                ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, linewidth=0)
        if log:
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("Task", color=INK2, fontsize=10)

    seeds = sorted({len(r) for r in groups.values()})
    seed_txt = f"{seeds[0]} seed" + ("s" if seeds != [1] else "") if len(seeds) == 1 \
        else f"{min(seeds)}-{max(seeds)} seeds"
    band_txt = ", band = ±1 SE" if max(seeds) > 1 else ""
    bin_txt = f", averaged over {b} tasks" if b > 1 else ""
    ncol = min(len(handles), 4)
    nrows = -(-len(handles) // ncol)
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
               fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, f"{seed_txt}{band_txt}{bin_txt}", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1 - 0.035 * (nrows + 1)))

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"saved {out.with_suffix('.png')} and .pdf")
    if show:
        plt.show()
    plt.close(fig)


def summary(groups, labels, frac=0.1):
    rows = []
    for key, runs in groups.items():
        acc = field_matrix(runs, "acc")
        T = acc.shape[1]
        w = max(1, int(T * frac))
        secs = field_matrix(runs, "seconds")
        rows.append([labels[key], str(len(runs)), str(T),
                     f"{np.nanmean(acc[:, :w]):.4f}", f"{np.nanmean(acc[:, -w:]):.4f}",
                     f"{np.nanmax(np.nanmean(acc, axis=0)):.4f}",
                     f"{np.nanmean(field_matrix(runs, 'hidden_end')[:, -1]):.0f}",
                     f"{np.nanmean(secs[:, -w:]):.2f}"])
    head = ["series", "seeds", "tasks", "acc first 10%", "acc last 10%", "acc max", "H end", "s/task end"]
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(c.ljust(wd) for c, wd in zip(r, widths)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="result JSON files, glob patterns or directories")
    p.add_argument("--out", default="results/plots/overview", help="output path without extension")
    p.add_argument("--bin", type=int, default=1, help="average every B consecutive tasks")
    p.add_argument("--dormancy", choices=["pre", "post"], default="post",
                   help="dead fraction before or after pruning (identical for non-pruning methods)")
    p.add_argument("--linear-size", action="store_true", help="linear y-axis for size panels")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    files = expand(args.inputs)
    if not files:
        raise SystemExit("no files matched")
    groups, genome_info = load(files)
    if not groups:
        raise SystemExit("no usable runs")
    labels = make_labels(list(groups))
    summary(groups, labels)
    plot(groups, labels, Path(args.out), max(1, args.bin), args.dormancy,
         not args.linear_size, args.show, genome_info)


if __name__ == "__main__":
    main()
