#!/usr/bin/env python
"""
Collect (prompt, env snapshot) pairs from Snake eval runs, for rejection sampling.

Same idea as rl_states.py (Freeway): scoring an action means forking the env, so
a state is only useful if we hold the env object. Rather than rebuild one from the
render, this REPLAYS the logged actions through a freshly seeded env, which
reproduces exactly the states the policy visited (Snake is deterministic given its
seed). Every state is re-checked against the board the agent logged; a run that
diverges stops there instead of emitting a state the agent never saw.

Where the rollouts come from: the existing harness. Run realtimegym.agile_eval in
reactive mode with many --seed_num / --repeat_times (it already runs one process
per episode against a shared vLLM) and point --runs at the log directories it
writes, e.g. snake_E_8192_reactive_4096_20261112_095456/. The directory name
carries the load (E/M/H) and the token budget, and the CSVs are {repeat}_{seed}.csv.

Usage:
  python analysis/rl_snake_states.py --runs 'rtg_results/snake_*_reactive_*' --stats
"""
import argparse
import copy
import csv
import glob
import os
import pickle
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import realtimegym  # noqa: E402

LOAD_VERSION = {"E": "0", "M": "1", "H": "2"}
DIR_RE = re.compile(r"snake_(?P<load>[EMH])_(?P<tp>\d+)_(?P<mode>reactive|planning)_(?P<budget>\d+)_")


def norm(s):
    return "\n".join(l.rstrip() for l in str(s).strip("\n").splitlines())


def run_meta(run_dir):
    m = DIR_RE.search(os.path.basename(run_dir.rstrip("/")))
    if not m:
        return {"load": "M", "budget": 4096, "mode": "reactive"}
    return {"load": m["load"], "budget": int(m["budget"]), "mode": m["mode"]}


def collect_csv(csv_path, meta, verify=True):
    """Replay one game; return (records, diverged_at_step_or_None)."""
    repeat, seed_idx = (int(x) for x in os.path.basename(csv_path)[:-4].split("_"))
    env, real_seed, _ = realtimegym.make(f"Snake-v{LOAD_VERSION[meta['load']]}", seed=seed_idx)
    obs, _ = env.reset()
    out = []
    for i, row in enumerate(csv.DictReader(open(csv_path))):
        logged = norm(row.get("render", ""))
        if verify and logged and norm(obs["state_string"]) != logged:
            return out, i                       # diverged; keep only what matched
        prompt = row.get("model1_prompt") or ""
        action = (row.get("action") or "").strip()
        tok = (row.get("model1_token_num") or "").strip()
        if prompt:
            out.append({"prompt": prompt, "env": env, "load": meta["load"],
                        "budget": meta["budget"], "seed": real_seed, "repeat": repeat,
                        "turn": env.game_turn, "length": len(env.snake),
                        "logged_action": action,
                        "logged_response": row.get("model1_response") or "",
                        "logged_tokens": int(float(tok)) if tok else None,
                        "key": f"{os.path.basename(os.path.dirname(csv_path))}/{repeat}_{seed_idx}/{env.game_turn}"})
        env = copy.deepcopy(env)                # each record keeps its own frozen env
        obs, done, _, _ = env.step(action or "S")
        if done:
            break
    return out, None


def collect_runs(patterns, modes=("reactive",)):
    recs, games, diverged = [], 0, 0
    dirs = sorted({d for p in patterns for d in glob.glob(p) if os.path.isdir(d)})
    for d in dirs:
        meta = run_meta(d)
        if meta["mode"] not in modes:
            continue
        for f in sorted(glob.glob(os.path.join(d, "*_*.csv"))):
            got, bad = collect_csv(f, meta)
            games += 1
            diverged += bad is not None
            recs += got
    return recs, games, diverged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs (globs ok)")
    ap.add_argument("--out", default="", help="optional pickle of the states")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()

    recs, games, diverged = collect_runs(a.runs)
    print(f"games replayed: {games}  diverged: {diverged}  states: {len(recs)}")
    toks = sorted(r["logged_tokens"] for r in recs if r["logged_tokens"])
    if toks:
        print(f"  logged tokens/step: median {toks[len(toks)//2]}  p90 {toks[int(.9*len(toks))]}  max {toks[-1]}")
    print(f"  load mix: {dict(Counter(r['load'] for r in recs))}")
    print(f"  logged action: {dict(Counter(r['logged_action'] for r in recs))}")
    if a.out:
        with open(a.out, "wb") as fh:
            pickle.dump(recs, fh)
        print(f"wrote {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
