#!/usr/bin/env python
"""
Token-budget RL on Snake: the prompt says "You have N tokens.", and the model is
rewarded for a good move that stays within N.

Two metrics, per (load, budget):
  score      the game's terminal reward (food eaten, -1 on death)
  adherence  share of steps where the response finished, with a \\boxed{} move, in <= N tokens

Real-time rule: a response that goes over N is too late, so the env plays the default
action (S = keep going) instead of the response's move, as the harness does when time
runs out. A response that fits but has no \\boxed{} move also plays S. So the score
already pays for non-adherence, and adherence is reported alongside it.

Token counts: generation is capped at 1.25N, and never past the model's context
(--context, Qwen3-8B: 40960, minus the prompt). That is enough to see a response go
over N without paying for runaway thinking. finish_reason "length" counts as over;
otherwise the content (thinking included) is counted with the model's tokenizer.

Subcommands (vLLM serving the policy at --url as --model):
  eval     play games on --seeds at each budget in --budgets, one sample per step
           -> <out>/steps.jsonl (one row per step) and <out>/games.jsonl (one per game)
  collect  on-policy RL data: play training games (seeds >= 100); at each step pick a
           budget, draw --group samples, reward each one, play sample 0
           -> <out>/collect.jsonl (all samples with their rewards)
  select   reward-filtered SFT data from collect.jsonl: per step, the best-reward sample,
           kept only if it fits its budget and beats the group mean
  report   score and adherence table from one or more eval dirs

Reward of one sample (the "judge" is the env, via a 5-step lookahead Q):
  played = its move if it fits and has a boxed move, else S
  r      = Q(played) - lam * [over budget] * (0.5 + 0.5 * min(1, (tokens - N) / (0.25 N)))
           - fmt * [fits but no boxed move]
Q tiers (rl_snake_reward.py): food along the best surviving path >= 0 > doomed (-2)
> dies now (-3).

  python analysis/budget_rl.py eval --model Qwen/Qwen3-8B --out bud_eval/raw
  python analysis/budget_rl.py collect --model snake-budget --out bud_r1 --games 40
  python analysis/budget_rl.py select bud_r1/collect.jsonl --out bud_r1/sft.jsonl
  python analysis/budget_rl.py report bud_eval/raw bud_eval/rl
"""
import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from realtimegym.environments.snake import SnakeEnv  # noqa: E402
from realtimegym.prompts import snake as P  # noqa: E402
from rl_snake_reward import q_table  # noqa: E402

LOAD_BASE = {"E": 1000, "M": 5000, "H": 8000}      # same env seeds as the harness (seed i -> base + i)
BOXED = re.compile(r"\\boxed\{\s*([LRUDS])\s*\}")
_TOK = None


def ntokens(text):
    if _TOK is None:
        return math.ceil(len(text) / 3.4)
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


def load_tokenizer(name):
    global _TOK
    if not name:
        return
    try:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    except Exception as e:  # laptop without transformers: rough count, said out loud
        print(f"  (tokenizer unavailable, using chars/3.4: {repr(e)[:80]})", flush=True)


# No agent framing: the game's rules and state, the budget, and the answer format only.
# The rules and state text are the harness's own (prompts/snake.yaml); the reactive
# agent's role text ("decide the immediate one action", "guidance from a previous
# thinking model") is left out so the model brings its own way of working.
_RULES = P.FAST_AGENT_PROMPT[P.FAST_AGENT_PROMPT.index("## Core Rules"):
                             P.FAST_AGENT_PROMPT.index("## Answer Format")]
INTRO = ("You are playing Snake on a 2D grid. Maximize your score by eating positive food "
         "and avoiding collisions.\n\n")
ANSWER = ("\n\nGive your move for this turn as \\boxed{L}, \\boxed{R}, \\boxed{U} or "
          "\\boxed{D}.")


def prompt_for(env, budget):
    state = P.state_to_description(env.state_builder(), mode="reactive")[len(P.FAST_AGENT_PROMPT):]
    return INTRO + _RULES + "## Current State\n" + state + f"\n\nYou have {budget} tokens." + ANSWER


OVER = 0.25          # generation cap = (1 + OVER) * budget


def cap_for(a, budget, prompt):
    room = a.context - ntokens(prompt) - 64          # chat-template tokens + slack
    assert room > budget, f"budget {budget} does not fit in context {a.context}"
    return min(int((1 + OVER) * budget), room)


def generate(a, prompt, n, budget, temperature, top_p):
    cap = cap_for(a, budget, prompt)
    body = json.dumps({
        "model": a.model, "messages": [{"role": "user", "content": prompt}],
        "n": n, "max_tokens": cap, "temperature": temperature, "top_p": top_p,
        "chat_template_kwargs": {"enable_thinking": a.thinking},
    }).encode()
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer dummy"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=4 * 3600) as r:
                out = json.loads(r.read())
            break
        except (urllib.error.URLError, OSError) as e:
            if attempt == 4:
                raise
            print(f"  request failed ({repr(e)[:60]}), retrying", flush=True)
            time.sleep(5 * (attempt + 1))
    res = []
    for c in out["choices"]:
        text = c["message"].get("content") or ""
        cut = c.get("finish_reason") == "length"
        tok = cap + 1 if cut else ntokens(text)
        m = BOXED.findall(text.split("</think>")[-1]) if not cut else []
        move = m[-1] if m else None
        res.append({"text": text, "tokens": tok, "cut": cut, "move": move,
                    "fits": not cut and tok <= budget})
    return res


def played_move(s, env):
    """What the env actually does with this response under the real-time rule."""
    return s["move"] if s["fits"] and s["move"] in ("L", "R", "U", "D") else env.dir


def reward(s, budget, q, env, lam, fmt):
    r = q[played_move(s, env)]
    if not s["fits"]:
        r -= lam * (0.5 + 0.5 * min(1.0, (s["tokens"] - budget) / (OVER * budget)))
    elif s["move"] is None:
        r -= fmt
    return r


def new_env(load, seed):
    env = SnakeEnv()
    env.set_seed(LOAD_BASE[load] + seed)
    env.reset()
    return env


# --------------------------------------------------------------------------- eval
def eval_game(job):
    a, load, seed, rep, budget = job
    env = new_env(load, seed)
    steps = []
    while not env.terminal:
        s = generate(a, prompt_for(env, budget), 1, budget, a.temperature, a.top_p)[0]
        mv = played_move(s, env)
        steps.append({"load": load, "seed": seed, "rep": rep, "budget": budget,
                      "turn": env.game_turn, "tokens": s["tokens"], "fits": s["fits"],
                      "move": s["move"], "played": mv,
                      **({"text": s["text"]} if a.keep_text else {})})
        env.step(mv)
    return steps, {"load": load, "seed": seed, "rep": rep, "budget": budget,
                   "score": env.reward, "turns": env.game_turn,
                   "adherence": sum(x["fits"] and x["move"] is not None for x in steps) / len(steps),
                   "median_tokens": statistics.median(x["tokens"] for x in steps)}


def cmd_eval(a):
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a, l, s, r, b) for b in a.budgets for l in a.loads
            for s in range(a.seeds) for r in range(a.repeats)]
    t0 = time.time()
    with open(os.path.join(a.out, "steps.jsonl"), "w") as fs, \
            open(os.path.join(a.out, "games.jsonl"), "w") as fg, \
            cf.ThreadPoolExecutor(a.concurrency) as ex:
        for i, (steps, g) in enumerate(ex.map(eval_game, jobs), 1):
            fs.writelines(json.dumps(x) + "\n" for x in steps)
            fg.write(json.dumps(g) + "\n")
            fs.flush(); fg.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)} games  {(time.time() - t0) / 60:.1f} min", flush=True)
    report([a.out])


# ------------------------------------------------------------------------ collect
def post(a, path, body):
    req = urllib.request.Request(a.url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer dummy"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=4 * 3600) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            if attempt == 4:
                raise
            print(f"  request failed ({repr(e)[:60]}), retrying", flush=True)
            time.sleep(5 * (attempt + 1))


CLOSE = "\n</think>\n\n"


def boxed_answer(a, prompt, thinking, budget, kind):
    """Close `thinking`, open \\boxed{ and take the model's most likely move letter there
    (~5 tokens, so the answer always fits). Returns a sample, or None if no move letter
    is among the top logprobs."""
    head = thinking.rstrip() + CLOSE + "\\boxed{"
    templ = _TOK.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=a.thinking)
    out = post(a, "/completions", {"model": a.model, "prompt": templ + head, "max_tokens": 1,
                                   "temperature": 0, "logprobs": 20})
    top = (out["choices"][0].get("logprobs") or {}).get("top_logprobs") or [{}]
    moves = {}
    for t, lp in (top[0] or {}).items():               # "L" or a merged "L}" token
        m = t.strip().rstrip("}")
        if m in ("L", "R", "U", "D") and lp > moves.get(m, -1e9):
            moves[m] = lp
    if not moves:
        return None
    move = max(moves, key=moves.get)
    text = head + move + "}"
    tok = ntokens(text)
    return {"text": text, "tokens": tok, "cut": False, "move": move,
            "fits": tok <= budget, "forced": True, "kind": kind}


def thinking_of(text):
    """The thinking part of a response, without the <think> tags."""
    t = text.split("</think>")[0]
    return t.split("<think>", 1)[-1].strip()


def forced(a, prompt, s, budget):
    """Budget forcing (hard cut), training data only: keep the first force_frac * N tokens
    of an over-budget sample's thinking, then \\boxed{most likely move}. Never used at
    eval: eval and inference are the raw model."""
    ids = _TOK(s["text"], add_special_tokens=False)["input_ids"][: int(a.force_frac * budget)]
    head = _TOK.decode(ids)
    if "</think>" in head:                              # thinking already over: cut the answer only
        head = head[: head.index("</think>")]
    return boxed_answer(a, prompt, head, budget, "cut")


REWRITE = (
    "{prompt}\n\n"
    "---\n"
    "Below is your own reasoning about this turn. It is too long: you only have {budget} "
    "tokens. Rewrite it as reasoning of at most {target} tokens, in the same first-person "
    "thinking style. Keep the checks that decide the move (collisions, the tail, food "
    "timing), drop repetition and dead ends, and end by stating the move you choose. "
    "Write only the rewritten reasoning, with no \\boxed{{}} answer.\n\n"
    "<reasoning>\n{thinking}\n</reasoning>")


def rewrite(a, prompt, s, budget):
    """Compressed sample, training data only: the model rewrites its own over-budget
    thinking to about rewrite_frac * N tokens (hard cap force_frac * N), then
    \\boxed{most likely move}. Unlike the hard cut, the reasoning ends in a decision and its
    length follows N, so the training data shows one way of thinking at many lengths."""
    target = int(a.rewrite_frac * budget)
    cap = int(a.force_frac * budget) - ntokens("<think>\n")
    src = thinking_of(s["text"])
    frame = REWRITE.format(prompt=prompt, budget=budget, target=target, thinking="")
    room = a.context - ntokens(frame) - cap - 256       # very long sources: keep the start
    ids = _TOK(src, add_special_tokens=False)["input_ids"]
    if len(ids) > room:
        src = _TOK.decode(ids[:room])
    out = post(a, "/chat/completions", {
        "model": a.model, "max_tokens": cap, "temperature": 0.7, "top_p": 0.8,
        "messages": [{"role": "user", "content": REWRITE.format(
            prompt=prompt, budget=budget, target=target, thinking=src)}],
        "chat_template_kwargs": {"enable_thinking": False}})
    text = out["choices"][0]["message"].get("content") or ""
    text = text.split("</think>")[-1].strip()           # empty think block in no-think mode
    text = BOXED.sub("", text).replace("<reasoning>", "").replace("</reasoning>", "").strip()
    if not text:
        return None
    return boxed_answer(a, prompt, "<think>\n" + text, budget, "rewrite")


def collect_game(job):
    a, load, seed = job
    rng = random.Random(f"{load}-{seed}")
    env = new_env(load, seed)
    rows = []
    while not env.terminal:
        budget = rng.choice(a.budgets)
        prompt = prompt_for(env, budget)
        samples = generate(a, prompt, a.group, budget, a.temperature, a.top_p)
        if _TOK is not None:
            over = [s for s in samples if not s["fits"]]
            extra = [forced(a, prompt, s, budget) for s in over[: a.force]]
            extra += [rewrite(a, prompt, s, budget) for s in over[: a.rewrite]]
            samples += [x for x in extra if x]
        q = q_table(env, a.horizon)
        q["S"] = q[env.dir]
        for s in samples:
            s["reward"] = reward(s, budget, q, env, a.lam, a.fmt)
        rows.append({"prompt": prompt, "budget": budget, "load": load, "seed": seed,
                     "turn": env.game_turn, "q": q, "samples": samples})
        env.step(played_move(samples[0], env))           # on-policy: the first sample is played
    return rows, {"load": load, "seed": seed, "score": env.reward, "turns": env.game_turn}


def cmd_collect(a):
    assert a.seed_offset >= 32, "training seeds must stay clear of the eval seeds 0-31"
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a, l, a.seed_offset + g) for l in a.loads for g in range(a.games)]
    st = collections.Counter()
    t0 = time.time()
    with open(os.path.join(a.out, "collect.jsonl"), "w") as f, \
            cf.ThreadPoolExecutor(a.concurrency) as ex:
        for i, (rows, g) in enumerate(ex.map(collect_game, jobs), 1):
            f.writelines(json.dumps(r) + "\n" for r in rows)
            f.flush()
            for r in rows:
                st["steps"] += 1
                st["samples"] += len(r["samples"])
                st["fit"] += sum(s["fits"] for s in r["samples"] if not s.get("forced"))
                for s in r["samples"]:
                    if s.get("forced"):
                        k = s.get("kind", "cut")
                        st[k] += 1
                        st[k + "_ok"] += s["fits"] and bool(s["move"])
                        st[k + "_tok"] += s["tokens"] / r["budget"]
            st["score"] += g["score"]
            if i % 10 == 0:
                print(f"  {i}/{len(jobs)} games  {st['steps']} steps  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    own = st["samples"] - st["cut"] - st["rewrite"]
    print(f"collected {st['steps']} steps from {len(jobs)} games; own samples within budget "
          f"{st['fit'] / max(1, own):.1%}; mean score {st['score'] / len(jobs):.2f}")
    for k in ("cut", "rewrite"):
        print(f"  {k} samples {st[k]} ({st[k + '_ok']} fit with a move; "
              f"mean length {st[k + '_tok'] / max(1, st[k]):.0%} of N)")


# ------------------------------------------------------------------------- select
def cmd_select(a):
    rng = random.Random(0)
    st = collections.Counter()
    by_budget = collections.Counter()
    with open(a.out, "w") as out:
        for line in open(a.collect):
            r = json.loads(line)
            st["steps"] += 1
            rs = [s["reward"] for s in r["samples"]]
            top, mean = max(rs), statistics.mean(rs)
            if top - mean < a.min_adv:
                st["no signal (all samples equal)"] += 1
                continue
            best = [s for s in r["samples"] if s["reward"] == top and s["fits"] and s["move"]]
            if not best:
                st["best sample over budget"] += 1
                continue
            s = rng.choice(best)                    # random among ties: no push toward shortest
            if r["q"][s["move"]] <= -2 and max(r["q"].values()) > -2:
                st["best sample still dies (a safe move existed)"] += 1   # don't teach a losing move
                continue
            st["kept"] += 1
            kind = s.get("kind", "cut") if s.get("forced") else "own"
            st[f"kept ({kind})"] += 1
            by_budget[(r["budget"], kind)] += 1
            out.write(json.dumps({
                "messages": [{"role": "user", "content": r["prompt"]},
                             {"role": "assistant", "content": s["text"]}],
                "action": s["move"], "budget": r["budget"], "tokens": s["tokens"],
                "reward": top, "advantage": top - mean, "load": r["load"],
                "forced": bool(s.get("forced")), "kind": kind}) + "\n")
    print(f"select: {dict(st)}")
    print("  kept per budget (own / cut / rewrite):")
    for b in sorted({b for b, _ in by_budget}):
        print(f"    {b:6d}: {by_budget[(b, 'own')]} / {by_budget[(b, 'cut')]} / "
              f"{by_budget[(b, 'rewrite')]}")
    print(f"  -> {a.out}")


# ------------------------------------------------------------------------- report
def report(dirs):
    print(f"{'run':28} {'load':4} {'budget':>6} {'games':>5} {'score':>13} "
          f"{'adherence':>9} {'med tok':>7} {'turns':>5}")
    for d in dirs:
        games = [json.loads(l) for l in open(os.path.join(d, "games.jsonl"))]
        steps = collections.defaultdict(list)
        for l in open(os.path.join(d, "steps.jsonl")):
            x = json.loads(l)
            steps[(x["load"], x["budget"])].append(x)
        groups = collections.defaultdict(list)
        for g in games:
            groups[(g["load"], g["budget"])].append(g)
        for (load, b) in sorted(groups, key=lambda k: ("EMH".index(k[0]), k[1])):
            gs, ss = groups[(load, b)], steps[(load, b)]
            sc = [g["score"] for g in gs]
            se = statistics.stdev(sc) / math.sqrt(len(sc)) if len(sc) > 1 else 0.0
            adh = sum(x["fits"] and x["move"] is not None for x in ss) / max(1, len(ss))
            print(f"{os.path.basename(d.rstrip('/')):28} {load:4} {b:6d} {len(gs):5d} "
                  f"{statistics.mean(sc):6.2f} ±{se:5.2f} {adh:9.1%} "
                  f"{statistics.median(x['tokens'] for x in ss):7.0f} "
                  f"{statistics.mean(g['turns'] for g in gs):5.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, temperature, top_p):
        p.add_argument("--url", default="http://127.0.0.1:8000/v1")
        p.add_argument("--model", default="Qwen/Qwen3-8B")
        p.add_argument("--out", required=True)
        p.add_argument("--loads", nargs="+", default=["E", "M", "H"])
        p.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384, 32768])
        p.add_argument("--context", type=int, default=40960, help="served max-model-len")
        p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                       help="Qwen3 enable_thinking (default on: thinking + answer both count "
                            "against the budget)")
        p.add_argument("--temperature", type=float, default=temperature)
        p.add_argument("--top-p", type=float, default=top_p)
        p.add_argument("--concurrency", type=int, default=64)
        p.add_argument("--tokenizer", default="Qwen/Qwen3-8B")

    p = sub.add_parser("eval")
    common(p, 0.6, 0.95)                             # Qwen3's recommended thinking-mode sampling
    p.add_argument("--seeds", type=int, default=8, help="eval seeds 0..N-1")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--keep-text", action="store_true")

    p = sub.add_parser("collect")
    common(p, 1.0, 0.95)
    p.add_argument("--games", type=int, default=20, help="per load")
    p.add_argument("--seed-offset", type=int, default=100)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--lam", type=float, default=1.0, help="over-budget penalty")
    p.add_argument("--fmt", type=float, default=1.0, help="no-boxed-move penalty")
    p.add_argument("--force", type=int, default=2,
                   help="per step, add a budget-forced version of up to this many over-budget "
                        "samples (training data only; 0 = off)")
    p.add_argument("--force-frac", type=float, default=0.9,
                   help="forced samples keep this share of N for thinking, then \\boxed{move} "
                        "(also the hard cap on rewritten thinking)")
    p.add_argument("--rewrite", type=int, default=2,
                   help="per step, add a compressed version of up to this many over-budget "
                        "samples: the model rewrites its own thinking to fit (training data "
                        "only; 0 = off)")
    p.add_argument("--rewrite-frac", type=float, default=0.75,
                   help="rewritten thinking is asked to be about this share of N")

    p = sub.add_parser("select")
    p.add_argument("collect")
    p.add_argument("--out", required=True)
    p.add_argument("--min-adv", type=float, default=0.05)

    p = sub.add_parser("report")
    p.add_argument("dirs", nargs="+")

    a = ap.parse_args()
    if a.cmd in ("eval", "collect"):
        load_tokenizer(a.tokenizer)
    {"eval": cmd_eval, "collect": cmd_collect,
     "select": cmd_select, "report": lambda a: report(a.dirs)}[a.cmd](a)


if __name__ == "__main__":
    main()
