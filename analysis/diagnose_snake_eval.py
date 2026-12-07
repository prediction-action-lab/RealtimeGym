#!/usr/bin/env python
"""
Why do Snake eval games end? Replays each eval CSV through a freshly seeded env and reports,
per load:
  agree       share of steps where the model played the 10-step search's move
  avoidable   moves into a wall/obstacle/body while a safe move existed
  how games end: survived / no safe move left / avoidable crash
  check       if the response wrote a "Safe:" list or "X -> (x, y): status" lines, how often
              they match the real board
  dead_ok     if the response flagged moves "dead end" / "ok", how often all flags are right
  plan        if the response wrote "Plan: ...", how often its first move is the move played

  python analysis/diagnose_snake_eval.py rft_results/search/results_search_sft_room [...]
Each argument holds snake_<load>_..._reactive_... run directories (one per load).
"""
import collections
import csv
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import realtimegym  # noqa: E402
from build_search_sft import dead_ends, neighbours  # noqa: E402
from search_player import choose  # noqa: E402

V = {"E": 0, "M": 1, "H": 2}
CELL = re.compile(r"([LRUD]) -> \((\d+), (\d+)\): (\w+)")
SAFE = re.compile(r"Safe: ([^\n]*)")
PLAN = re.compile(r"Plan: ([LRUD ]+)")
DEAD = re.compile(r"([LRUD]) -> \(\d+, \d+\): \w+, (dead end|ok)")


def game(path):
    load = re.search(r"snake_([EMH])_", path).group(1)
    seed = int(os.path.basename(path)[:-4].split("_")[1])
    env, _, _ = realtimegym.make(f"Snake-v{V[load]}", seed=seed)
    env.reset()
    steps = []
    for r in csv.DictReader(open(path)):
        a, resp = r["action"].strip(), r.get("model1_response") or ""
        nb = neighbours(env)
        safe = {m for m, _, s in nb if s in ("free", "food")}
        d = {"agree": a == choose(env, 10, 200, False), "avoidable": bool(safe) and a not in safe,
             "nsafe": len(safe)}
        claimed = None
        if m := SAFE.search(resp):
            claimed = {x.strip() for x in m.group(1).split(",") if x.strip() in ("L", "R", "U", "D")}
        if cs := CELL.findall(resp):
            truth = {m: (c, s) for m, c, s in nb}
            d["cells_ok"] = all(truth.get(mv) == ((int(x), int(y)), st) for mv, x, y, st in cs)
            claimed = {mv for mv, _, _, st in cs if st in ("free", "food")}
        if claimed is not None:
            d["check_ok"] = claimed == safe
        if fl := DEAD.findall(resp):
            truth = dead_ends(env, nb)
            d["dead_ok"] = {m: f == "dead end" for m, f in fl} == truth
            d["took_dead_end"] = bool(truth.get(a)) and not all(truth.values())
        if m := PLAN.search(resp):
            d["plan_first_ok"] = m.group(1).split()[:1] == [a]
        steps.append(d)
        env.step(a)
        if env.terminal:
            break
    last = steps[-1]
    end = ("survived" if env.game_turn >= 100 and env.r >= 0 else
           "no safe move left" if last["nsafe"] == 0 else "avoidable crash")
    return load, steps, end


def main():
    for root in sys.argv[1:]:
        files = sorted(glob.glob(os.path.join(root, "snake_*", "*_*.csv")))
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(game, files))
        print(f"== {root}")
        for load in "EMH":
            got = [(s, e) for l, s, e in res if l == load]
            if not got:
                continue
            st = [d for s, _ in got for d in s]
            n = len(st)
            line = (f"  {load}: steps {n:5d}  agree {sum(d['agree'] for d in st) / n:5.1%}  "
                    f"avoidable {sum(d['avoidable'] for d in st)}  "
                    f"ends {dict(collections.Counter(e for _, e in got))}")
            for k in ("check_ok", "cells_ok", "dead_ok", "plan_first_ok"):
                v = [d[k] for d in st if k in d]
                if v:
                    line += f"  {k} {sum(v) / len(v):5.1%}"
            took = [d["took_dead_end"] for d in st if "took_dead_end" in d]
            if took:
                line += f"  chose a dead end while an ok move existed {sum(took)}"
            print(line)


if __name__ == "__main__":
    main()
