#!/usr/bin/env python
"""
Per-decision value of a Snake action, by forking the env and searching ahead.

Why per-decision: an episode is 100 steps and the score is one terminal number,
so judging a single response by the episode it landed in is mostly noise. Forking
the env gives an exact answer to "was THIS action good?" with no extra generation.

Q(action) is the exact best outcome reachable from that action within HORIZON
steps (exhaustive over the <=3 non-reversing moves per step, 3^H leaves):

    dies this step                        -> DIED    (-3)
    survives, but every continuation dies
      within the horizon                  -> DOOMED  (-2) + small food tie-break
    otherwise                             -> food reward collected along the best
                                             surviving path (0, 1, 2, ...)

Tiered, not additive, for the same reason as the Freeway reward: any survivable
action must beat any doomed one, which must beat any death, and food only
decides among the survivable. HORIZON 5 matches the prompt's own "think 5+ turns
ahead". Snake's food has a 10-turn life span and one point each, so a 5-step
search sees almost every reachable meal.

Length is deliberately NOT folded into this number. rft_sample_snake.py picks
quality first (Q within a tolerance of the best sample) and only then the
shortest, so a short wrong answer can never outrank a longer right one.
"""
import copy
import re

BOXED = re.compile(r"\\boxed\{\s*([LRUD])\s*\}")
ACTIONS = "LRUD"
DIED = -3.0
DOOMED = -2.0
INVALID = -4.0          # no parseable action: worse than any legal one, even dying
HORIZON = 5


def parse_action(text):
    """Last \\boxed{...} wins, as in the harness (base.py extract_boxed uses rfind)."""
    m = BOXED.findall(text or "")
    return m[-1] if m else None


def lookahead(env, k):
    """-> (alive, value) over all length-k action sequences from `env`.

    alive: some sequence never dies. value: best food reward along an alive
    sequence, or, if none is alive, the best over all sequences. Death shows up
    as env.r < 0 (the env's own -1), the turn-100 cutoff is not a death.
    """
    if k <= 0:
        return True, 0.0
    best_alive, best_any = None, None
    for a in env.get_possible_actions():
        f = copy.deepcopy(env)
        f.step(a)
        if f.r < 0:
            alive, v = False, float(f.r)
        elif f.terminal:
            alive, v = True, float(f.r)
        else:
            alive, sub = lookahead(f, k - 1)
            v = f.r + sub
        if alive and (best_alive is None or v > best_alive):
            best_alive = v
        if best_any is None or v > best_any:
            best_any = v
    return (True, best_alive) if best_alive is not None else (False, best_any)


def q_value(env, action, horizon=HORIZON):
    """Q of one action, `env` untouched. Returns (q, info)."""
    if action not in ACTIONS:
        return INVALID, {"valid": False, "died": False, "doomed": False}
    f = copy.deepcopy(env)
    f.step(action)                      # a reversal is silently turned into "keep going"
    if f.r < 0:
        return DIED, {"valid": True, "died": True, "doomed": False}
    if f.terminal:
        return float(f.r), {"valid": True, "died": False, "doomed": False}
    alive, sub = lookahead(f, horizon - 1)
    v = f.r + sub
    if not alive:
        return DOOMED + 0.01 * v, {"valid": True, "died": False, "doomed": True}
    return float(v), {"valid": True, "died": False, "doomed": False}


def q_table(env, horizon=HORIZON):
    """Q for all four letters. Computed once per state and shared by every sample."""
    return {a: q_value(env, a, horizon)[0] for a in ACTIONS}


def score(env, completion, table=None, horizon=HORIZON):
    """Q of the action a completion commits to (INVALID if none)."""
    a = parse_action(completion)
    if a is None:
        return INVALID, {"action": None, "valid": False}
    t = table if table is not None else q_table(env, horizon)
    return t[a], {"action": a, "valid": True}


if __name__ == "__main__":
    import sys
    import time
    sys.path.insert(0, "src")
    import realtimegym

    env, seed, _ = realtimegym.make("Snake-v1", seed=0)
    env.reset()
    t0 = time.time()
    tab = q_table(env)
    print(f"seed {seed}, dir {env.dir}, snake {env.snake}, food {env.food}")
    print(f"  Q: {tab}   ({(time.time()-t0)*1000:.0f} ms for 4 actions, horizon {HORIZON})")
    print(f"  no boxed: {score(env, 'I think left?', tab)}")
    print(f"  two boxed, last wins: {score(env, chr(92)+'boxed{U} then '+chr(92)+'boxed{D}', tab)}")
    print(f"  env untouched: turn={env.game_turn} snake={env.snake}")
