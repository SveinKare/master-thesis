"""Combine two replay_schedule.py JSON files from the same experiment into one.

Use when a replay is split into batches (e.g. different --conditions and/or --seeds) run with the
same --seed. Checks before combining:
  - same master seed (config.replay_seed), same source run, individual (uid) and schedule
  - same config apart from the conditions and number of seeds run in each batch
  - training seeds agree (with different --seeds counts, the shorter list must be a prefix of
    the longer one, which holds because seeds are derived from the master seed by index)
  - a run present in both files (same condition and seed index) must have identical results
The summary is recomputed when every condition has the same seeds (otherwise it is left out;
plot_replay.py needs that too). Writes <first file's stem>_combined_<timestamp>.json, or -o.

  python combine.py results/replay_A.json results/replay_B.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from replay_schedule import CONDITIONS, summarize

IGNORED_CONFIG_KEYS = {"conditions", "n_seeds"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("-o", "--out", default=None, help="output path (default: next to the first file)")
    cli = p.parse_args()
    pa, pb = Path(cli.a), Path(cli.b)
    a, b = json.loads(pa.read_text()), json.loads(pb.read_text())
    ca, cb = a["config"], b["config"]

    if ca.get("replay_seed") is None or ca.get("replay_seed") != cb.get("replay_seed"):
        raise SystemExit(f"master seeds differ: {ca.get('replay_seed')} vs {cb.get('replay_seed')}")
    for key in ("source", "uid", "schedule"):
        if a[key] != b[key]:
            raise SystemExit(f"'{key}' differs between the files; not the same experiment")
    diff = sorted(k for k in set(ca) | set(cb) if k not in IGNORED_CONFIG_KEYS and ca.get(k) != cb.get(k))
    if diff:
        raise SystemExit("config differs: " + "; ".join(f"{k}: {ca.get(k)!r} vs {cb.get(k)!r}" for k in diff))
    short, long_ = sorted((a["seeds"], b["seeds"]), key=len)
    if long_[:len(short)] != short:
        raise SystemExit("training seeds disagree")

    merged: dict[tuple[str, int], dict] = {}
    for r in a["results"] + b["results"]:
        key = (r["condition"], r["seed_index"])
        if key in merged:
            if (merged[key]["final"], merged[key]["auc"]) != (r["final"], r["auc"]):
                raise SystemExit(f"run {key} is in both files with different results")
            continue
        merged[key] = r

    present = {c for c, _ in merged}
    conditions = [c for c in CONDITIONS if c in present] + sorted(present - set(CONDITIONS))
    order = {c: j for j, c in enumerate(conditions)}
    results = sorted(merged.values(), key=lambda r: (r["seed_index"], order[r["condition"]]))

    cfg = dict(ca)
    cfg["conditions"] = conditions
    cfg["n_seeds"] = len(long_)
    out = {**a, "config": cfg, "seeds": long_, "results": results,
           "combined_from": [str(pa), str(pb)],
           "git_commit": a["git_commit"] if a["git_commit"] == b["git_commit"] else [a["git_commit"], b["git_commit"]]}

    seed_sets = {c: sorted(r["seed_index"] for r in results if r["condition"] == c) for c in conditions}
    if len({tuple(v) for v in seed_sets.values()}) == 1:
        out["summary"] = summarize(results, conditions, cfg["replay_seed"])
    else:
        out.pop("summary", None)
        print(f"NOTE: conditions have different seeds, so no summary was computed: {seed_sets}")

    path = Path(cli.out) if cli.out else pa.with_name(f"{pa.stem}_combined_{datetime.now():%Y%m%d_%H%M%S}.json")
    path.write_text(json.dumps(out, indent=2))
    counts = {c: len(v) for c, v in seed_sets.items()}
    print(f"Combined {len(results)} runs ({counts}) -> {path}")


if __name__ == "__main__":
    main()
