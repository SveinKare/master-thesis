"""Replay an evolved lineage's growth schedule on fresh seeds, against fixed baselines.

Takes the results JSON of an evolve.py run and one individual from its final generation
(default: the best). Its lineage defines a schedule: start from --start-arch and apply each
ancestral mutation at the step where it happened during evolution. That schedule is then
trained as one ordinary SAC run, with no population and no selection, on new seeds. Every
condition below uses the same seeds and the same step budget (one lineage: generations *
steps-per-gen):

  schedule       start arch, mutations applied on the evolved schedule
  fixed_start    start arch, never grows
  fixed_max      the size-cap architecture (--max-arch), fixed
  final_scratch  the final evolved architecture, standard random init, fixed

Within one seed, all conditions share the training seed and the evaluation episode seeds.
schedule vs fixed_max isolates what the growth schedule does without selection.
schedule vs final_scratch separates growing into an architecture from simply having it.
Notes: mutations reset Adam state, which the fixed baselines never get. Training environments
here are not reset at mutation points, unlike in evolve.py.

Run from the repo root:
  python replay_schedule.py results/evo_Hopper-v5_<timestamp>.json
  python replay_schedule.py <json> --seeds 5 --conditions schedule fixed_max
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from evolve import _default_workers, _fmt, _init_worker, evaluate, git_commit, make_model
from morph.sb3_sac import Mutation, _rebuild_optimizers, apply_mutation, arch_summary, replay_history

CONDITIONS = ("schedule", "fixed_start", "fixed_max", "final_scratch")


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

def _reinit(model) -> None:
    """Standard PyTorch init for every Linear layer; critic_target copies critic."""
    for net in (model.actor, model.critic):
        for m in net.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
    model.critic_target.load_state_dict(model.critic.state_dict())
    _rebuild_optimizers(model)


def run_condition(job: dict, cfg: dict, schedule: list[dict]) -> dict:
    args = argparse.Namespace(**cfg)
    t0 = time.time()
    cond, seed = job["condition"], job["seed"]
    net_arch = args.max_arch if cond == "fixed_max" else args.start_arch
    model = make_model(args, seed=seed, net_arch=net_arch)
    if cond == "final_scratch":
        replay_history(model, schedule)
        _reinit(model)
        model.morph_history = []

    total = args.generations * args.steps_per_gen
    eval_points = list(range(args.eval_every, total + 1, args.eval_every))
    if not eval_points or eval_points[-1] != total:
        eval_points.append(total)
    pending = sorted(schedule, key=lambda h: h["step"]) if cond == "schedule" else []
    boundaries = sorted(set(eval_points) | {h["step"] for h in pending if 0 < h["step"] < total})

    eval_env = DummyVecEnv([lambda: Monitor(gym.make(args.env))])
    # mutations at step 0 (none in normal runs: generation 1 has no children)
    while pending and pending[0]["step"] <= 0:
        _apply(model, pending.pop(0))
    curve = []
    for b in boundaries:
        if b > model.num_timesteps:
            model.learn(b - model.num_timesteps, reset_num_timesteps=False)
        if b in eval_points:  # evaluate before mutating, as in evolve.py
            k = eval_points.index(b)
            mean, std = evaluate(model, eval_env, seed=job["eval_seed_base"] + k,
                                 n_episodes=args.eval_episodes)
            curve.append({"step": b, "mean": mean, "std": std})
        while pending and pending[0]["step"] <= model.num_timesteps:
            _apply(model, pending.pop(0))
    eval_env.close()
    model.env.close()

    returns = np.array([c["mean"] for c in curve])
    return {**job, "curve": curve, "final": float(returns[-1]), "auc": float(returns.mean()),
            "seconds": time.time() - t0, **arch_summary(model)}


def _apply(model, h: dict) -> None:
    apply_mutation(model, Mutation(h["net"], h["op"], h["pos"], h["amount"]),
                   seed=h["seed"], mode=h["mode"])


# ----------------------------------------------------------------------------- statistics

def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(results: list[dict], conditions: list[str]) -> dict:
    by = {c: sorted((r for r in results if r["condition"] == c), key=lambda r: r["seed"])
          for c in conditions}
    summary = {}
    for c, rs in by.items():
        for metric in ("final", "auc"):
            x = np.array([r[metric] for r in rs])
            summary[f"{c}/{metric}"] = {"mean": float(x.mean()), "ci95": bootstrap_ci(x), "n": len(x)}
    if "schedule" in by:  # paired differences: same seeds in every condition
        for c in conditions:
            if c == "schedule":
                continue
            for metric in ("final", "auc"):
                d = np.array([a[metric] - b[metric] for a, b in zip(by["schedule"], by[c])])
                summary[f"schedule-{c}/{metric}"] = {"mean": float(d.mean()), "ci95": bootstrap_ci(d),
                                                     "p_better": float((d > 0).mean()), "n": len(d)}
    return summary


# ----------------------------------------------------------------------------- output

def save(record: dict, base: Path) -> None:
    Path(f"{base}.json").write_text(json.dumps(record, indent=2))
    lines = [f"git commit: {record['git_commit']}",
             f"source:     {record['source']} (uid {record['uid']})",
             f"config:     {json.dumps(record['config'])}",
             "schedule:   " + "; ".join(f"{h['net']} {h['op']}@{h['pos']} at step {h['step']}"
                                        for h in record["schedule"]), ""]
    for k, v in record.get("summary", {}).items():
        lo, hi = v["ci95"]
        extra = f"  P(schedule better) {v['p_better']:.2f}" if "p_better" in v else ""
        lines.append(f"{k:32s} mean {v['mean']:9.1f}  95% CI [{lo:9.1f}, {hi:9.1f}]  n={v['n']}{extra}")
    Path(f"{base}.txt").write_text("\n".join(lines) + "\n")


def plot(record: dict, base: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in record["config"]["conditions"]:
        rs = [r for r in record["results"] if r["condition"] == c]
        if not rs:
            continue
        steps = [p["step"] for p in rs[0]["curve"]]
        y = np.array([[p["mean"] for p in r["curve"]] for r in rs])  # seeds x eval points
        mean = y.mean(axis=0)
        ci = np.array([bootstrap_ci(y[:, j]) for j in range(y.shape[1])])
        ax.plot(steps, mean, marker="o", markersize=3, label=f"{c} (n={len(rs)})")
        ax.fill_between(steps, ci[:, 0], ci[:, 1], alpha=0.2)
    for h in record["schedule"]:
        ax.axvline(h["step"], color="grey", alpha=0.25, linewidth=0.8)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"return (mean of {record['config']['eval_episodes']} eval episodes)")
    ax.set_title(f"{record['config']['env']}: replayed schedule vs fixed (mean, 95% bootstrap CI)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{base}.png", dpi=150)
    plt.show()


# ----------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evo_json", help="results JSON written by evolve.py")
    p.add_argument("--uid", type=int, default=None, help="individual (default: best in final generation)")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed-offset", type=int, default=1000, help="must differ from the evolution seeds")
    p.add_argument("--eval-every", type=int, default=None, help="default: steps-per-gen of the run")
    p.add_argument("--eval-episodes", type=int, default=None, help="default: same as the run")
    p.add_argument("--workers", type=int, default=None)
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    evo = json.loads(Path(cli.evo_json).read_text())
    cfg = dict(evo["config"])
    final_gen = evo["generations"][-1]["individuals"]
    uid = cli.uid if cli.uid is not None else max(final_gen, key=lambda i: i["fitness"])["uid"]
    schedule = lineage_schedule(evo, uid)

    cfg["eval_every"] = cli.eval_every or cfg["steps_per_gen"]
    if cli.eval_episodes:
        cfg["eval_episodes"] = cli.eval_episodes
    cfg["conditions"] = cli.conditions
    cfg["seeds"] = cli.seeds
    cfg["seed_offset"] = cli.seed_offset
    jobs = [{"condition": c, "seed": cli.seed_offset + i,
             "eval_seed_base": 10_000_000 + (cli.seed_offset + i) * 1000}
            for i in range(cli.seeds) for c in cli.conditions]
    workers = cli.workers or min(len(jobs), _default_workers())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("results")
    out.mkdir(exist_ok=True)
    base = out / f"replay_{cfg['env']}_{stamp}"
    record = {"git_commit": git_commit(), "started": stamp, "source": cli.evo_json, "uid": uid,
              "config": cfg, "schedule": schedule, "results": []}
    print(f"Replaying uid {uid} ({len(schedule)} mutations) from {cli.evo_json}: "
          f"{len(cli.conditions)} conditions x {cli.seeds} seeds = {len(jobs)} runs, "
          f"{workers} worker processes", flush=True)

    t_start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(cfg["threads"],)) as pool:
        futures = [pool.submit(run_condition, j, cfg, schedule) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            record["results"].append(r)
            elapsed = time.time() - t_start
            print(f"  run {k}/{len(jobs)}  {r['condition']:13s} seed {r['seed']}  "
                  f"final {r['final']:8.1f}  auc {r['auc']:8.1f}  "
                  f"elapsed {_fmt(elapsed)}  ETA {_fmt(elapsed / k * (len(jobs) - k))}", flush=True)
            save(record, base)

    record["summary"] = summarize(record["results"], cli.conditions)
    save(record, base)
    print(Path(f"{base}.txt").read_text())
    print(f"Results: {base}.json / .txt / .png")
    plot(record, base)


if __name__ == "__main__":
    main()
