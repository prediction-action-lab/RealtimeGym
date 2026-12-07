#!/usr/bin/env python
"""
Reactive Snake SFT data labelled by the search player (analysis/search_player.py).

Same format as the reactive SFT from build_sft.py (prompt -> "$$\\boxed{A}$$", thinking
off), so the two adapters differ only in WHICH action is the target: the released
traces' action there, the 10-step visible-board search's action here.

States: the label policy plays fresh games, and with probability `eps` per step the
game instead takes a random move that does not die at once. The label is always the
search's move. Without the noise the data holds only states a good player reaches,
and the model never sees how to recover from its own mistakes.

Seeds: the evals use seeds 0-7 (env seeds 1000-1007 / 5000-5007 / 8000-8007), so
games here start at --seed-offset (default 100) and never touch those.

Prompts are built by the harness's own prompts.snake.state_to_description, so they
are byte-identical to what the reactive agent sees at eval time.

  python analysis/build_search_sft.py --games 60 --out sft_snake_search.jsonl
  python analysis/build_search_sft.py --score-dataset      # check the old SFT targets
"""
import argparse
import json
import os
import random
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))
from realtimegym.environments.snake import SnakeEnv  # noqa: E402
from realtimegym.prompts import snake as P  # noqa: E402
from search_player import choose, clone, free_space  # noqa: E402

LOAD_BASE = {"E": 1000, "M": 5000, "H": 8000}   # env seed // 1000 = number of obstacles
TARGET = "$$\n\\boxed{%s}\n$$"


STEP = {"L": (-1, 0), "R": (1, 0), "U": (0, 1), "D": (0, -1)}


def safe_moves(env):
    return [a for a, _, status in neighbours(env) if status in ("free", "food")]


def neighbours(env):
    """[(move, cell, status)] for the <=3 legal moves, status from the env's own step():
    free / food / wall / obstacle / body. The tail cell counts as free when the tail
    moves out of it, exactly as the env decides."""
    hx, hy = env.snake[-1]
    out = []
    for a in env.get_possible_actions():
        cell = (hx + STEP[a][0], hy + STEP[a][1])
        f = clone(env)
        f.step(a)
        if f.r > 0:
            status = "food"
        elif f.r == 0:
            status = "free"
        elif cell[0] in (0, env.B - 1) or cell[1] in (0, env.B - 1):
            status = "wall"
        elif cell in env.obstacle:
            status = "obstacle"
        else:
            status = "body"
        out.append((a, cell, status))
    return out


def room(env, cells):
    """{move: cells reachable from the head after that move}, for the safe moves. The
    search player ranks moves by this, and a small number means a dead end."""
    out = {}
    for a, _, status in cells:
        if status in ("free", "food"):
            f = clone(env)
            f.step(a)
            out[a] = free_space(f)
    return out


def dead_ends(env, cells):
    """{move: True if that safe move leaves less room than the snake needs}, the same
    test the search player uses to call a path unsafe (search_player.choose)."""
    out = {}
    for a, _, status in cells:
        if status in ("free", "food"):
            f = clone(env)
            f.step(a)
            out[a] = free_space(f) < min(len(f.snake), 12)
    return out


PLAN_LEN = 5


def cell_lines(row, extra=lambda a: ""):
    lines = [f"Head {tuple(row['head'])}, moving {row['dir']}."]
    lines += [f"{a} -> {tuple(c)}: {s}{extra(a)}" for a, c, s in row["cells"]]
    return lines


def target(style, row):
    """The assistant turn. Every style ends in the same boxed move (the search's)."""
    answer = TARGET % row["action"]
    if style == "answer":
        return answer
    if style == "safe":                     # ~20 tokens
        safe = [a for a, _, s in row["cells"] if s in ("free", "food")]
        return f"Safe: {', '.join(safe) or 'none'}\n{answer}"
    if style == "cells":                    # ~50 tokens: the coordinate arithmetic spelled out
        lines = [f"Head {tuple(row['head'])}, moving {row['dir']}."]
        lines += [f"{a} -> {tuple(c)}: {s}" for a, c, s in row["cells"]]
        return "\n".join(lines) + f"\nMove: {answer}"
    if style == "room":                     # ~70 tokens: cells + room left after each safe move
        lines = [f"Head {tuple(row['head'])}, moving {row['dir']}."]
        for a, c, s in row["cells"]:
            extra = f", room {row['room'][a]}" if a in row["room"] else ""
            lines.append(f"{a} -> {tuple(c)}: {s}{extra}")
        return "\n".join(lines) + f"\nMove: {answer}"
    if style == "plan":                     # ~15 tokens: the search's next moves, first one played
        return f"Plan: {' '.join(row['plan'][:PLAN_LEN])}\nMove: {answer}"
    if style == "deadend":                  # ~60 tokens: cells + a yes/no trap flag per safe move
        flag = lambda a: (", dead end" if row["dead"][a] else ", ok") if a in row["dead"] else ""
        return "\n".join(cell_lines(row, flag)) + f"\nMove: {answer}"
    if style == "cellsplan":                # ~60 tokens: cells, then the search's next 5 moves
        return ("\n".join(cell_lines(row)) + f"\nPlan: {' '.join(row['plan'][:PLAN_LEN])}"
                + f"\nMove: {answer}")
    raise ValueError(style)


def play(job):
    """One noisy game; returns a record per visited state."""
    load, seed, eps, horizon, width = job
    env = SnakeEnv()
    env.set_seed(LOAD_BASE[load] + seed)
    env.reset()
    rng = random.Random(f"{load}-{seed}-{eps}")
    rows = []
    while not env.terminal:
        label, path = choose(env, horizon, width, oracle=False, return_path=True)
        prompt = P.state_to_description(env.state_builder(), "reactive")
        cells = neighbours(env)
        rows.append({"prompt": prompt, "action": label, "load": load, "seed": seed,
                     "turn": env.game_turn, "eps": eps, "head": env.snake[-1],
                     "dir": env.dir, "cells": cells, "room": room(env, cells),
                     "dead": dead_ends(env, cells),
                     "plan": "".join(path)})
        moves = [a for a, _, s in cells if s in ("free", "food")]
        act = rng.choice(moves) if moves and rng.random() < eps else label
        env.step(act)
    return rows, env.reward, env.game_turn


def from_dataset_state(s):
    """Rebuild an env from a SALT-NLP/RealtimeGym `state` record (snake is head-first)."""
    env = SnakeEnv()
    env.B, env.seed = 8, 0
    env.snake = [tuple(c) for c in s["snake"]][::-1]
    env.dir = s["direction"]
    env.obstacle = [tuple(c) for c in s["obstacles"]]
    env.food, env.food_attributes = [], [[0] * 8 for _ in range(8)]
    for x, y, life, val in s["food"]:
        env.food.append((x, y))
        env.food_attributes[x][y] = (life, val)
    env.game_turn, env.terminal, env.reward, env.r = s["game_turn"], False, 0, 0
    env.spawn_food = lambda: None              # future spawns are unknown from a record
    return env


def score_dataset(cache, horizon, width):
    """How often do the released reactive traces pick the search's move?"""
    files = sorted(Path(cache).glob("snake_*_reactive.json"))
    jobs = []
    for f in files:
        for s in json.loads(f.read_text()):
            act = (s.get("action") or "").strip()
            if len(act) == 1 and act in "LRUD" and s.get("state") and not s["state"].get("terminal"):
                jobs.append((f.name.split("_")[1], s["state"], act, s.get("original_state", "")))
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_score_one, [(j, horizon, width) for j in jobs], chunksize=32))
    same_prompt = sum(r[2] for r in res)
    print(f"dataset steps scored: {len(res)} from {len(files)} files "
          f"(prompt rebuilt exactly for {same_prompt})")
    for load in ("easy", "medium", "hard"):
        got = [r for r, j in zip(res, jobs) if j[0] == load]
        if got:
            print(f"  {load:6} agree with search {sum(g[0] for g in got) / len(got):5.1%}   "
                  f"moves that die next step {sum(g[1] for g in got) / len(got):5.1%}   n={len(got)}")


def _score_one(job):
    (_, state, act, original), horizon, width = job
    env = from_dataset_state(state)
    label = choose(env, horizon, width, oracle=False)
    f = clone(env)
    f.step(act)
    rebuilt = P.state_to_description(env.state_builder(), "reactive")
    return act == label, f.r < 0, rebuilt.endswith(original.strip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=60, help="games per load per eps level")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.15, 0.3])
    ap.add_argument("--seed-offset", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--width", type=int, default=200)
    ap.add_argument("--target", default="answer", choices=["answer", "safe", "cells", "room", "plan", "deadend", "cellsplan"],
                    help="answer: boxed move only; safe: list the safe moves first; "
                         "cells: each neighbouring cell and what is in it, then the move; "
                         "room: cells plus the free space left after each safe move; "
                         "plan: the search's next 5 moves, then the first one; "
                         "deadend: cells plus a dead end / ok flag per safe move; "
                         "cellsplan: cells, then the 5-move plan")
    ap.add_argument("--out", default="sft_snake_search.jsonl")
    ap.add_argument("--score-dataset", action="store_true")
    ap.add_argument("--cache", default=str(REPO / "rtg_hf_cache"))
    a = ap.parse_args()
    assert a.seed_offset + a.games <= 1000 and a.seed_offset >= 32, "keep clear of eval seeds 0-31"

    if a.score_dataset:
        score_dataset(a.cache, a.horizon, a.width)
        return

    jobs = [(l, a.seed_offset + g, e, a.horizon, a.width)
            for l in LOAD_BASE for e in a.eps for g in range(a.games)]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(play, jobs))

    seen, rows, dup = set(), [], 0
    for game_rows, _, _ in out:
        for r in game_rows:
            if r["prompt"] in seen:
                dup += 1
                continue
            seen.add(r["prompt"])
            r.update(game="snake", mode="reactive", enable_thinking=False, source="search", target=a.target,
                     messages=[{"role": "user", "content": r["prompt"]},
                               {"role": "assistant", "content": target(a.target, r)}])
            rows.append(r)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"wrote {len(rows)} examples -> {a.out}  (dropped {dup} duplicate prompts)")
    for (l, e), grp in sorted(_group(jobs, out).items()):
        print(f"  load {l} eps {e:.2f}: reward {st.mean(g[1] for g in grp):5.2f}  "
              f"turns {st.mean(g[2] for g in grp):5.1f}  games {len(grp)}")
    print(f"  action balance: {dict(Counter(r['action'] for r in rows).most_common())}")
    print(f"  load mix: {dict(Counter(r['load'] for r in rows))}")


def _group(jobs, out):
    g = {}
    for j, o in zip(jobs, out):
        g.setdefault((j[0], j[2]), []).append(o)
    return g


if __name__ == "__main__":
    main()
