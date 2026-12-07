#!/usr/bin/env python
"""
How well can Snake be played with search alone? A headroom reference for the LLM agents.

Each turn: beam search `horizon` steps ahead on clones of the real env, play the
first move of the best path, repeat. Paths are ranked by survival, then food (earlier
is better), then free space around the head, then distance to the nearest food.

Two information levels:
  oracle   clones spawn future food exactly as the real game will (not available to
           an agent: spawns are not shown in the prompt)
  visible  clones never spawn food, so only what is on the board is used

Beam search is not exhaustive, so these are lower bounds on perfect play. Needs no
GPU or model. Seeds 0-7 match the 8 seeds of the LLM evals.

Usage:
  python analysis/search_player.py                  # seeds 0-7
  python analysis/search_player.py --seeds 32
"""
import argparse
import copy
import os
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import realtimegym  # noqa: E402

LOADS = {"E": 0, "M": 1, "H": 2}


def clone(env):
    """Cheap copy of everything step() mutates (coords and obstacle are read-only)."""
    f = copy.copy(env)
    f.snake = list(env.snake)
    f.food = list(env.food)
    f.food_attributes = [list(row) for row in env.food_attributes]
    return f


def free_space(env):
    """Cells reachable from the head, ignoring that the body moves out of the way."""
    blocked = set(env.snake) | set(env.obstacle)
    stack, seen = [env.snake[-1]], set()
    while stack:
        x, y = stack.pop()
        for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if c not in seen and c not in blocked and 0 < c[0] < env.B - 1 and 0 < c[1] < env.B - 1:
                seen.add(c)
                stack.append(c)
    return len(seen)


def food_distance(env):
    """Manhattan distance to the nearest food that is still there when we could arrive."""
    x, y = env.snake[-1]
    d = [abs(fx - x) + abs(fy - y) for fx, fy in env.food]
    reachable = [k for k, (fx, fy) in zip(d, env.food) if k <= env.food_attributes[fx][fy][0]]
    return min(reachable, default=2 * env.B)


def choose(env, horizon, width, oracle, return_path=False):
    """First move of the best beam path; with return_path, (first move, whole path)."""
    root = clone(env)
    if not oracle:
        root.spawn_food = lambda: None      # instance attribute, carried over by clone()
    # (rank, env, first action, discounted food, moves so far)
    beam, fallback, path = [((), root, None, 0.0, ())], env.dir, (env.dir,)
    for depth in range(horizon):
        children = {}
        for _, node, first, eaten, moves in beam:
            if node.terminal:               # turn limit reached: keep as it is
                children[(first, tuple(node.snake), "end")] = (
                    (eaten, node.B ** 2, 0), node, first, eaten, moves)
                continue
            for a in node.get_possible_actions():
                f = clone(node)
                f.step(a)
                if f.r < 0:
                    continue
                e = eaten + f.r * 0.97 ** depth
                space = free_space(f)
                # a head boxed into less room than the body needs is likely a trap
                safe = space >= min(len(f.snake), 12)
                rank = (safe, e, min(space, 12), -food_distance(f))
                key = (tuple(f.snake), f.dir, tuple(sorted(f.food)))
                item = (rank, f, first or a, e, moves + (a,))
                if key not in children or rank > children[key][0]:
                    children[key] = item
        if not children:                    # every path dies: keep the longest-lived one
            break
        beam = sorted(children.values(), key=lambda c: c[0], reverse=True)[:width]
        fallback, path = beam[0][2], beam[0][4]
    return (fallback, path) if return_path else fallback


def play(job):
    load, seed, horizon, width, oracle = job
    env, _, _ = realtimegym.make(f"Snake-v{LOADS[load]}", seed=seed)
    env.reset()
    while not env.terminal:
        env.step(choose(env, horizon, width, oracle))
    return load, seed, horizon, oracle, env.reward, env.game_turn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    ap.add_argument("--width", type=int, default=200, help="beam width")
    a = ap.parse_args()

    jobs = [(l, s, h, a.width, o) for o in (False, True) for h in a.horizons
            for l in LOADS for s in range(a.seeds)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(play, jobs))

    print(f"seeds 0-{a.seeds - 1}, beam width {a.width}; cells are reward +-95%ci (mean turns)")
    print(f"{'info':8} {'horizon':>7}  " + "".join(f"{l:^22}" for l in LOADS))
    for oracle in (False, True):
        for h in a.horizons:
            cells = []
            for l in LOADS:
                got = [(r, t) for L, _, H, O, r, t in res if (L, H, O) == (l, h, oracle)]
                r = [g[0] for g in got]
                ci = 1.96 * st.stdev(r) / len(r) ** 0.5 if len(r) > 1 else 0.0
                cells.append(f"{st.mean(r):6.2f} +-{ci:4.2f} ({st.mean(g[1] for g in got):3.0f})")
            print(f"{'oracle' if oracle else 'visible':8} {h:7d}  " + "".join(f"{c:^22}" for c in cells))


if __name__ == "__main__":
    main()
