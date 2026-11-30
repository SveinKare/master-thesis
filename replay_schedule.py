"""Replay an evolved lineage's growth schedule on fresh seeds, against fixed baselines.

Takes the results JSON of an evolve.py run and one individual from its final generation
(default: the best). Its lineage defines a schedule: start from --start-arch and apply each
ancestral mutation at the step where it happened during evolution. That schedule is then
trained as one ordinary SAC/PPO run, with no population and no selection, on new seeds. Every
condition below uses the same seeds and the same step budget (--total-steps, default one
lineage: generations * steps-per-gen; with a longer budget, the schedule's final architecture
keeps training after the last mutation):

  schedule (s)       start arch, mutations applied on the evolved schedule
  baseline (b)       SB3's own default network for the algorithm ([64, 64] for PPO, [256, 256]
                     for SAC), fixed: the standard SB3 agent
  final_scratch (fs) the final evolved architecture, randomly initialised and fixed: SB3's own
                     init for plain layers, PyTorch's default nn.Linear init for residual blocks
                     (the naive default; no identity/zero-init trick)

Hyperparameters, activation and normalisation follow the evolution run (SB3 defaults otherwise),
so only the architecture differs between conditions.

Output names: <out-dir>/replay_<algo>_<env>_<conditions>_<timestamp>.json/.txt/.png/_iqm.png, with
the conditions abbreviated as above (e.g. s-b-fs). The name is reserved atomically when the run
starts; if it is already taken (e.g. two jobs started in the same second), _2, _3, ... is appended.

Statistics: mean and IQM (interquartile mean: middle 50% of seeds) of final return and AUC per
condition, plus paired comparisons against schedule, all with 95% bootstrap CIs. Two plots:
<base>.png (mean over seeds) and <base>_iqm.png (IQM over seeds), saved at the end and only shown
with --show.

Works for SAC and PPO runs (the algorithm is read from the evolution run's config). For PPO,
--total-steps and --eval-every must be multiples of the rollout length (n_steps).

schedule vs baseline compares the growth schedule (without selection) with the standard SB3 agent.
schedule vs final_scratch separates growing into an architecture from simply having it.

Seeds: --seeds N gives N random training seeds. They, the evaluation episode seeds and the
bootstrap seeds are derived from a master seed drawn from OS entropy (pass --seed only to
reproduce a stored replay). Within seed i, all conditions share the training seed and the
evaluation episodes. Seeds are fixed before jobs go to workers, and all are stored in the results.

Observation and reward normalisation each follow the evolution run (runs made before normalisation
existed: off; runs with the older single "normalize" flag: that value for both). --norm-obs on|off
and --norm-reward on|off override them for all conditions; the evolution run's settings are kept
as norm_obs_evo / norm_reward_evo.

Optimizer state at mutations follows the evolution run's --adam setting (runs made before that
option existed used "reset"); --adam overrides it. With "reset", the schedule gets optimizer
resets that the fixed baselines never get. Training environments here are not reset at mutation
points, unlike in evolve.py.

Run from the repo root:
  python replay_schedule.py results/evo_Hopper-v5_<timestamp>.json
  python replay_schedule.py <json> --seeds 5 --conditions schedule baseline
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evolve import (SEED_EVAL, SEED_RUN, _default_workers, _fmt, _init_worker, adapter_for, derive_seed,
                    evaluate, git_commit, library_versions, make_eval_env, make_model, norm_flags, random_seed,
                    sync_eval_env)
from morph.sb3_sac import ADAM_MODES, Mutation

COND_ABBREV = {"schedule": "s", "baseline": "b", "final_scratch": "fs"}
CONDITIONS = tuple(COND_ABBREV)
SEED_BOOTSTRAP = 5  # purpose key for derive_seed (evolve.py uses 1-4)


# ----------------------------------------------------------------------------- schedule

def lineage_schedule(record: dict, uid: int) -> list[dict]:
    """Mutation history of individual uid, each entry with the step at which it was applied."""
    steps_per_gen = record["config"]["steps_per_gen"]
    first: dict[int, dict] = {}  # uid -> where it first appeared
    for gi, g in enumerate(record["generations"]):
        for ind in g["individuals"]:
            if ind["uid"] not in first:
                first[ind["uid"]] = {"gen": gi, "parent": ind["parent"], "mutation": ind["mutation"]}
    final = next((i for i in record["generations"][-1]["individuals"] if i["uid"] == uid), None)
    if final is None:
        raise SystemExit(f"uid {uid} is not in the final generation")
    history = [dict(h) for h in final["history"]]

    chain, u = [], uid
    while u is not None:
        chain.append(u)
        u = first[u]["parent"]
    chain.reverse()
    mutated = [first[u] for u in chain if first[u]["mutation"] is not None]
    if len(mutated) != len(history):
        raise SystemExit(f"lineage has {len(mutated)} mutations but history has {len(history)}")
    for h, a in zip(history, mutated):
        m = a["mutation"]
        if (h["net"], h["op"], h["pos"], h["amount"]) != (m["net"], m["op"], m["pos"], m["amount"]):
            raise SystemExit(f"lineage and history disagree: {h} vs {m}")
        step = a["gen"] * steps_per_gen
        if "step" in h and h["step"] != step:
            raise SystemExit(f"recorded step {h['step']} != reconstructed step {step}")
        h["step"] = step
    return history


# ----------------------------------------------------------------------------- worker

def run_condition(job: dict, cfg: dict, schedule: list[dict]) -> dict:
    args = argparse.Namespace(**cfg)
    adapter = adapter_for(args.algo)
    t0 = time.time()
    cond, seed = job["condition"], job["seed"]
    model = make_model(args, seed=seed, baseline_arch=(cond == "baseline"))
    if cond == "final_scratch":
        adapter.replay_history(model, schedule)
        adapter.reinit(model)  # the algorithm's standard initialisation
        model.morph_history = []

    total = args.total_steps
    eval_points = list(range(args.eval_every, total + 1, args.eval_every))
    if not eval_points or eval_points[-1] != total:
        eval_points.append(total)
    pending = sorted(schedule, key=lambda h: h["step"]) if cond == "schedule" else []
    boundaries = sorted(set(eval_points) | {h["step"] for h in pending if 0 < h["step"] < total})

    eval_env = make_eval_env(args, model)
    # mutations at step 0 (none in normal runs: generation 1 has no children)
    while pending and pending[0]["step"] <= 0:
        _apply(adapter, model, pending.pop(0), args.adam)
    curve = []
    for b in boundaries:
        if b > model.num_timesteps:
            model.learn(b - model.num_timesteps, reset_num_timesteps=False)
        if b in eval_points:  # evaluate before mutating, as in evolve.py
            k = eval_points.index(b)
            eval_seed = derive_seed(args.replay_seed, SEED_EVAL, job["seed_index"], k)
            sync_eval_env(eval_env, model)  # current normalisation statistics, if any
            mean, std = evaluate(model, eval_env, seed=eval_seed, n_episodes=args.eval_episodes)
            curve.append({"step": b, "mean": mean, "std": std, "eval_seed": eval_seed})
        while pending and pending[0]["step"] <= model.num_timesteps:
            _apply(adapter, model, pending.pop(0), args.adam)
    eval_env.close()
    model.env.close()

    returns = np.array([c["mean"] for c in curve])
    return {**job, "curve": curve, "final": float(returns[-1]), "auc": float(returns.mean()),
            "seconds": time.time() - t0, **adapter.arch_summary(model)}


def _apply(adapter, model, h: dict, adam: str) -> None:
    adapter.apply_mutation(model, Mutation(h["net"], h["op"], h["pos"], h["amount"]),
                           seed=h["seed"], mode=h["mode"], adam=adam)


# ----------------------------------------------------------------------------- statistics

STATS = ("mean", "iqm")


def _stat_rows(samples: np.ndarray, stat: str) -> np.ndarray:
    """Statistic of each row. IQM: mean of the middle 50% (drops floor(n/4) values at each end,
    as scipy.stats.trim_mean(x, 0.25) and rliable do)."""
    if stat == "mean":
        return samples.mean(axis=1)
    n = samples.shape[1]
    k = int(0.25 * n)
    return np.sort(samples, axis=1)[:, k:n - k].mean(axis=1)


def point(x, stat: str) -> float:
    return float(_stat_rows(np.asarray(x, dtype=float)[None, :], stat)[0])


def bootstrap_ci(x, seed: int, stat: str = "mean", n: int = 10_000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    vals = _stat_rows(x[idx], stat)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_diff_ci(a, b, seed: int, stat: str, n: int = 10_000) -> tuple[float, float]:
    """CI of stat(a) - stat(b), resampling seeds jointly (paired)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    vals = _stat_rows(a[idx], stat) - _stat_rows(b[idx], stat)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize(results: list[dict], conditions: list[str], master: int) -> dict:
    """Per condition: mean and IQM of final return and AUC. Against schedule (paired by seed):
    mean of differences, and difference of IQMs, with bootstrap CIs and P(schedule better)."""
    by = {c: sorted((r for r in results if r["condition"] == c), key=lambda r: r["seed_index"])
          for c in conditions}
    summary = {}
    boot = iter(range(10**6))  # one bootstrap seed per statistic, in a fixed order

    def bseed():
        return derive_seed(master, SEED_BOOTSTRAP, next(boot))

    for stat in STATS:
        for c, rs in by.items():
            for metric in ("final", "auc"):
                x = [r[metric] for r in rs]
                summary[f"{c}/{metric}/{stat}"] = {"stat": stat, "estimate": point(x, stat),
                                                   "ci95": bootstrap_ci(x, bseed(), stat), "n": len(x)}
        if "schedule" not in by:
            continue
        for c in conditions:
            if c == "schedule":
                continue
            for metric in ("final", "auc"):
                pairs = list(zip(by["schedule"], by[c], strict=True))
                assert all(a["seed"] == b["seed"] for a, b in pairs)
                a = [p[0][metric] for p in pairs]
                b = [p[1][metric] for p in pairs]
                if stat == "mean":
                    d = np.subtract(a, b)
                    est, ci = float(d.mean()), bootstrap_ci(d, bseed(), "mean")
                else:
                    est, ci = point(a, stat) - point(b, stat), bootstrap_diff_ci(a, b, bseed(), stat)
                summary[f"schedule-{c}/{metric}/{stat}"] = {
                    "stat": stat, "estimate": est, "ci95": ci,
                    "p_better": float((np.subtract(a, b) > 0).mean()), "n": len(a)}
    return summary


# ----------------------------------------------------------------------------- output

def save(record: dict, base: Path) -> None:
    Path(f"{base}.json").write_text(json.dumps(record, indent=2))
    lines = [f"git commit: {record['git_commit']}",
             f"source:     {record['source']} (uid {record['uid']})",
             f"seed:       {record['config']['replay_seed']} (master)  training seeds: {record['seeds']}",
             f"versions:   {json.dumps(record['versions'])}",
             f"config:     {json.dumps(record['config'])}",
             "schedule:   " + "; ".join(f"{h['net']} {h['op']}@{h['pos']} at step {h['step']}"
                                        for h in record["schedule"]), ""]
    for k, v in record.get("summary", {}).items():
        lo, hi = v["ci95"]
        extra = f"  P(schedule better) {v['p_better']:.2f}" if "p_better" in v else ""
        lines.append(f"{k:36s} {v['stat']:4s} {v['estimate']:9.1f}  95% CI [{lo:9.1f}, {hi:9.1f}]  "
                     f"n={v['n']}{extra}")
    Path(f"{base}.txt").write_text("\n".join(lines) + "\n")


def plot_curves(record: dict, path: str, stat: str, metadata: dict | None = None) -> None:
    """Learning curves across seeds: `stat` (mean or IQM) per evaluation point, 95% bootstrap CI."""
    master = record["config"]["replay_seed"]
    stat_idx = STATS.index(stat)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ci_idx, c in enumerate(record["config"]["conditions"]):
        rs = [r for r in record["results"] if r["condition"] == c]
        if not rs:
            continue
        steps = [p["step"] for p in rs[0]["curve"]]
        y = np.array([[p["mean"] for p in r["curve"]] for r in rs])  # seeds x eval points
        center = _stat_rows(y.T, stat)
        ci = np.array([bootstrap_ci(y[:, j], derive_seed(master, SEED_BOOTSTRAP, 10**6, stat_idx, ci_idx, j), stat)
                       for j in range(y.shape[1])])
        ax.plot(steps, center, marker="o", markersize=3, label=f"{c} (n={len(rs)})")
        ax.fill_between(steps, ci[:, 0], ci[:, 1], alpha=0.2)
    for h in record["schedule"]:
        ax.axvline(h["step"], color="grey", alpha=0.25, linewidth=0.8)
    label = "mean" if stat == "mean" else "IQM"
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"{label} over seeds of return\n(each: mean of {record['config']['eval_episodes']} eval episodes)")
    ax.set_title(f"{record['config']['algo'].upper()} on {record['config']['env']}: "
                 f"replayed schedule vs fixed ({label}, 95% bootstrap CI)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=metadata)  # PNG text chunks, e.g. seeds and source


def plot(record: dict, base: Path, show: bool = False) -> None:
    plot_curves(record, f"{base}.png", "mean")
    plot_curves(record, f"{base}_iqm.png", "iqm")
    if show:
        plt.show()  # shows both figures
    plt.close("all")


# ----------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evo_json", help="results JSON written by evolve.py")
    p.add_argument("--uid", type=int, default=None, help="individual (default: best in final generation)")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--seeds", type=int, default=10, help="number of random training seeds")
    p.add_argument("--seed", type=int, default=None,
                   help="master seed; only for reproducing a stored replay (default: random)")
    p.add_argument("--adam", choices=ADAM_MODES, default=None,
                   help="optimizer state at mutations (default: the evolution run's setting)")
    p.add_argument("--norm-obs", choices=("evo", "on", "off"), default="evo",
                   help="observation normalisation for all conditions (default: the evolution run's setting)")
    p.add_argument("--norm-reward", choices=("evo", "on", "off"), default="evo",
                   help="reward normalisation for all conditions (default: the evolution run's setting)")
    p.add_argument("--total-steps", type=int, default=None,
                   help="training steps per run (default: the lineage length, generations * "
                        "steps-per-gen). Longer runs keep the final architecture after the schedule ends")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="default: the larger of the run's buffer size and --total-steps")
    p.add_argument("--eval-every", type=int, default=None, help="default: steps-per-gen of the run")
    p.add_argument("--eval-episodes", type=int, default=None, help="default: same as the run")
    p.add_argument("--out-dir", default="results", help="directory for results (created if missing)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--show", action="store_true", help="show the plots at the end (they are always saved)")
    return p.parse_args()


def reserve_base(base: Path) -> Path:
    """Atomically claim <base>.json (O_EXCL), appending _2, _3, ... if taken, so parallel jobs
    never write to the same files."""
    n = 1
    while True:
        cand = base if n == 1 else Path(f"{base}_{n}")
        try:
            os.close(os.open(f"{cand}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return cand
        except FileExistsError:
            n += 1


def main() -> None:
    cli = parse_args()
    evo = json.loads(Path(cli.evo_json).read_text())
    cfg = dict(evo["config"])
    final_gen = evo["generations"][-1]["individuals"]
    uid = cli.uid if cli.uid is not None else max(final_gen, key=lambda i: i["fitness"])["uid"]
    schedule = lineage_schedule(evo, uid)

    cfg.setdefault("algo", "sac")        # runs made before --algo existed were SAC
    evo_flags = dict(zip(("norm_obs", "norm_reward"), norm_flags(cfg)))  # handles older configs
    cfg.pop("normalize", None)
    for key, choice in (("norm_obs", cli.norm_obs), ("norm_reward", cli.norm_reward)):
        cfg[f"{key}_evo"] = evo_flags[key]
        cfg[key] = evo_flags[key] if choice == "evo" else choice == "on"
        if cfg[key] != evo_flags[key]:
            print(f"NOTE: the evolution run used {key}={evo_flags[key]}; this replay uses "
                  f"{key}={cfg[key]} for all conditions.", flush=True)
    if cfg.get("hyperparams") == "zoo":
        raise SystemExit("this evolution run used RL Zoo hyperparameters, which this version no longer "
                         f"supports; replay it with the code at its recorded git commit ({evo.get('git_commit')})")
    lineage = cfg["generations"] * cfg["steps_per_gen"]
    cfg["total_steps"] = cli.total_steps or lineage
    if cfg["algo"] == "sac":
        cfg["buffer_size"] = cli.buffer_size or max(cfg["buffer_size"], cfg["total_steps"])
    late = [h for h in schedule if h["step"] >= cfg["total_steps"]]
    if late:
        print(f"WARNING: {len(late)} mutation(s) fall at or after --total-steps and will not be applied "
              f"(final_scratch still uses the full final architecture)", flush=True)
    cfg["eval_every"] = cli.eval_every or cfg["steps_per_gen"]
    multiple = adapter_for(cfg["algo"]).step_multiple(argparse.Namespace(**cfg))
    for name in ("total_steps", "eval_every"):
        if cfg[name] % multiple:
            raise SystemExit(f"--{name.replace('_', '-')} must be a multiple of {multiple} for {cfg['algo']}")
    if any(h["step"] % multiple for h in schedule):
        raise SystemExit(f"schedule mutation steps are not multiples of the rollout length {multiple}")
    if cli.eval_episodes:
        cfg["eval_episodes"] = cli.eval_episodes
    cfg["conditions"] = cli.conditions
    cfg["final_scratch_residual_init"] = adapter_for(cfg["algo"]).RESIDUAL_INIT
    cfg["adam"] = cli.adam or cfg.get("adam", "reset")  # runs before --adam existed used reset
    cfg["evo_seed"] = cfg.pop("seed")                    # the evolution run's master seed
    cfg["replay_seed"] = cli.seed if cli.seed is not None else random_seed()
    cfg["n_seeds"] = cli.seeds
    seeds = [derive_seed(cfg["replay_seed"], SEED_RUN, i) for i in range(cli.seeds)]
    jobs = [{"condition": c, "seed_index": i, "seed": s}
            for i, s in enumerate(seeds) for c in cli.conditions]
    workers = cli.workers or min(len(jobs), _default_workers())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(cli.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "-".join(COND_ABBREV[c] for c in cli.conditions)
    base = reserve_base(out / f"replay_{cfg['algo']}_{cfg['env']}_{tag}_{stamp}")
    record = {"git_commit": git_commit(), "started": stamp, "versions": library_versions(),
              "source": cli.evo_json, "uid": uid, "config": cfg, "seeds": seeds,
              "schedule": schedule, "results": []}
    print(f"Replaying {cfg['algo'].upper()} uid {uid} ({len(schedule)} mutations) from {cli.evo_json}: "
          f"{len(cli.conditions)} conditions x {cli.seeds} seeds = {len(jobs)} runs of "
          f"{cfg['total_steps']} steps (lineage {lineage}), adam={cfg['adam']}, norm_obs={cfg['norm_obs']}, norm_reward={cfg['norm_reward']}, "
          f"master seed {cfg['replay_seed']}{' (given)' if cli.seed is not None else ' (random)'}, "
          f"{workers} worker processes", flush=True)
    if cfg["threads"] != 1:
        print("WARNING: threads > 1 can make CPU results non-reproducible", flush=True)

    t_start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(cfg["threads"],),
                             max_tasks_per_child=1) as pool:
        futures = [pool.submit(run_condition, j, cfg, schedule) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            record["results"].append(r)
            elapsed = time.time() - t_start
            print(f"  run {k}/{len(jobs)}  {r['condition']:13s} seed {r['seed_index']}:{r['seed']}  "
                  f"final {r['final']:8.1f}  auc {r['auc']:8.1f}  "
                  f"elapsed {_fmt(elapsed)}  ETA {_fmt(elapsed / k * (len(jobs) - k))}", flush=True)
            save(record, base)

    # fixed order, independent of which run finished first
    order = {c: j for j, c in enumerate(cli.conditions)}
    record["results"].sort(key=lambda r: (r["seed_index"], order[r["condition"]]))
    record["summary"] = summarize(record["results"], cli.conditions, cfg["replay_seed"])
    save(record, base)
    print(Path(f"{base}.txt").read_text())
    print(f"Results: {base}.json / .txt / .png / _iqm.png")
    plot(record, base, show=cli.show)


if __name__ == "__main__":
    main()
