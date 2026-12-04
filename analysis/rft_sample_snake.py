#!/usr/bin/env python
"""
Rejection sampling for Snake, aimed at TOKEN EFFICIENCY of the reactive agent.

For each on-policy state, sample G responses from the model, score the action each
one commits to by forking the env (rl_snake_reward.q_table), and keep ONE response
as an SFT example. Selection is lexicographic -- quality first, then length:

    1. candidates = samples whose Q is within --q-tol of the best sample's Q
    2. winner     = the SHORTEST candidate

so a short wrong answer can never beat a longer right one, and when several
samples are equally good the cheapest wins. A state is kept only if it teaches
something, i.e. one of
    quality  : the best sample is better than what the model actually did, or
    cheaper  : same quality as what it did, using >= --min-saving fewer tokens
Training on states where every sample ties and is already as short as the model's
own answer only reinforces the status quo.

A completion with no \\boxed{} scores INVALID. (The harness would force a 1-token
answer after truncation; treating it as invalid instead pushes the model to finish
inside its budget, which is the point.)

Built for one time-limited GPU: states are sharded (--shard i/N), output is appended
per state and a restart skips what is already written, so an evicted job loses
almost nothing. Samples for a state share one request (n=G) so the prompt prefix is
computed once, and --concurrency keeps vLLM's batch full.

Usage (vLLM already serving the model, e.g. the reactive adapter):
  python analysis/rft_sample_snake.py --url http://127.0.0.1:8000/v1 --model snake-reactive \\
      --runs 'rtg_results/snake_*_reactive_*' --states 2000 --shard 0/4 --out rft_snake_0.jsonl
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import sys
import time
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import rft_sample as rs                                    # noqa: E402  generate(), ntokens()
from rl_snake_reward import q_table, parse_action, INVALID  # noqa: E402
from rl_snake_states import collect_runs                   # noqa: E402


def choose(samples, q, q_tol):
    """samples: [(text, tokens)]. -> (index, q_of_winner, all_q)."""
    qs = [q[a] if (a := parse_action(t)) else INVALID for t, _ in samples]
    top = max(qs)
    cands = [i for i, v in enumerate(qs) if v >= top - q_tol]
    i = min(cands, key=lambda j: samples[j][1])
    return i, qs[i], qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="snake-reactive")
    ap.add_argument("--runs", nargs="+", required=True, help="eval log dirs (globs ok)")
    ap.add_argument("--out", default="rft_snake.jsonl")
    ap.add_argument("--group", type=int, default=8, help="samples per state")
    ap.add_argument("--states", type=int, default=2000, help="states to sample (before sharding)")
    ap.add_argument("--shard", default="0/1", help="i/N: take every N-th state, offset i")
    ap.add_argument("--contested-frac", type=float, default=0.5,
                    help="share of states where some action is clearly worse than another "
                         "(where quality can improve); the rest are easy states, where the "
                         "gain is shorter answers")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="generation cap = the reactive budget; longer is truncated -> invalid")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--thinking", action="store_true",
                    help="enable_thinking=true (default false, matching the reactive config)")
    ap.add_argument("--q-tol", type=float, default=0.0,
                    help="samples within this Q of the best count as equally good")
    ap.add_argument("--min-saving", type=float, default=0.25,
                    help="for equal-quality states, require this fraction fewer tokens")
    ap.add_argument("--keep-ties", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B",
                    help="for per-sample token counts; '' falls back to chars/3.4")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.tokenizer:
        try:
            from transformers import AutoTokenizer
            rs._TOK = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        except Exception as e:
            print(f"  (tokenizer unavailable, chars/3.4 fallback: {repr(e)[:70]})", flush=True)

    si, sn = (int(x) for x in a.shard.split("/"))
    rng = random.Random(a.seed)

    # --- states: the pool is identical on every shard (sorted dirs + seeded
    # shuffle), each shard then takes its slice BEFORE the expensive Q search, so
    # N shards cost 1/N of the CPU each ------------------------------------------
    recs, games, diverged = collect_runs(a.runs)
    rng.shuffle(recs)
    recs = recs[: a.states * 3]                    # pool to stratify from
    recs.sort(key=lambda r: r["key"])
    recs = recs[si::sn]
    quota = max(1, a.states // sn)
    print(f"replayed {games} games ({diverged} diverged); shard {si}/{sn} pool {len(recs)} states", flush=True)
    for r in recs:                                 # CPU-only, ~45 ms per state
        r["q"] = q_table(r["env"], a.horizon)
        r["contested"] = max(r["q"].values()) - min(r["q"].values()) >= 1.0
    hard = [r for r in recs if r["contested"]]
    easy = [r for r in recs if not r["contested"]]
    n_hard = min(len(hard), int(quota * a.contested_frac))
    recs = hard[:n_hard] + easy[: quota - n_hard]
    print(f"  sampling {len(recs)} states ({n_hard} contested)  group={a.group}  "
          f"max_tokens={a.max_tokens}", flush=True)

    # --- resume: skip what this shard already wrote ----------------------------
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["key"])
            except (ValueError, KeyError):
                pass
        print(f"  resuming: {len(done)} states already written", flush=True)
    todo = [r for r in recs if r["key"] not in done]

    def work(r):
        try:
            outs = rs.generate(a.url, a.model, r["prompt"], a.group, a.max_tokens,
                               a.temperature, thinking=a.thinking)
        except (urllib.error.URLError, OSError, KeyError) as e:
            return r, None, repr(e)[:90]
        return r, [(c, rs.ntokens(c)) for c, _ in outs], None

    t0 = time.time()
    st = collections.Counter()
    saved_tok = []
    out = open(a.out, "a")
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for n, (r, samples, err) in enumerate(ex.map(work, todo), 1):
            if err:
                st["gen_error"] += 1
                if st["gen_error"] <= 3:
                    print(f"  gen error: {err}", flush=True)
                continue
            q = r["q"]
            i, qw, qs = choose(samples, q, a.q_tol)
            base_a = r["logged_action"]
            base_q = q.get(base_a, INVALID)
            base_t = r["logged_tokens"] or 0
            tw = samples[i][1]
            st["states"] += 1
            st["invalid_samples"] += sum(v == INVALID for v in qs)
            st["total_samples"] += len(qs)
            better = qw > base_q + 1e-9
            cheaper = (abs(qw - base_q) <= a.q_tol + 1e-9 and base_t
                       and tw <= (1 - a.min_saving) * base_t)
            if better:
                st["quality"] += 1
            elif cheaper:
                st["cheaper"] += 1
            elif not a.keep_ties:
                st["skipped"] += 1
                continue
            if qw <= INVALID:                       # nothing parseable: never train on it
                st["all_invalid"] += 1
                continue
            saved_tok.append((tw, base_t))
            out.write(json.dumps({
                "messages": [{"role": "user", "content": r["prompt"]},
                             {"role": "assistant", "content": samples[i][0]}],
                "key": r["key"], "action": parse_action(samples[i][0]),
                "q": qw, "base_q": base_q, "best_possible_q": max(q.values()),
                "tokens": tw, "base_tokens": base_t, "contested": r["contested"],
                "load": r["load"], "seed": r["seed"], "turn": r["turn"],
                "budget": r["budget"], "kind": "quality" if better else "cheaper"}) + "\n")
            out.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}  kept={st['quality']+st['cheaper']}  "
                      f"{(time.time()-t0)/60:.1f} min", flush=True)
    out.close()

    s = max(1, st["states"])
    kept = st["quality"] + st["cheaper"]
    print(f"\nshard {si}/{sn} done: {kept} kept of {st['states']} states ({(time.time()-t0)/60:.1f} min) -> {a.out}")
    print(f"  quality gains (best sample beats the model)  {st['quality']} ({100*st['quality']/s:.1f}%)")
    print(f"  cheaper at equal quality                    {st['cheaper']} ({100*st['cheaper']/s:.1f}%)")
    print(f"  skipped (nothing to learn)                  {st['skipped']}")
    print(f"  invalid samples (no boxed / truncated)      {st['invalid_samples']}/{st['total_samples']}")
    print(f"  generation errors                           {st['gen_error']}")
    if saved_tok:
        k = sorted(t for t, _ in saved_tok)
        b = sorted(t for _, t in saved_tok if t)
        print(f"  tokens: kept median {k[len(k)//2]}" + (f"  vs model median {b[len(b)//2]}" if b else ""))


if __name__ == "__main__":
    main()
