#!/usr/bin/env python3
"""Summarize the budget / agile experiments (chtc/job_exp.sh).

  python analysis/summarize_exp.py rft_results/exp/budget [rft_results/exp/agile ...]

Each root holds <variant>/snake_<load>_<tp>_<mode>_<ibudget>_<timestamp>/<repeat>_<seed>.csv.
Per run: episodes, final reward (mean, 95% CI), turns, tokens/step of the reactive thread
(model1), share of steps that played the default action S, and invalid/no-boxed answers.
Writes summary.csv next to the first root, and exp_reward_vs_tokens.png if matplotlib exists.
"""
import csv, glob, math, os, re, statistics as st, sys

DIR = re.compile(r"snake_(?P<load>[EMH])_(?P<tp>\d+)_(?P<mode>\w+?)_(?P<ib>\d+)_\d{8}_\d{6}$")

def summarize(d):
    m = DIR.search(os.path.basename(d))
    if not m: return None
    rew, turns, tok, steps, dflt, nobox = [], [], [], 0, 0, 0
    for f in glob.glob(os.path.join(d, "*_*.csv")):
        rows = list(csv.DictReader(open(f)))
        if not rows: continue
        rew.append(float(rows[-1]["reward"] or 0)); turns.append(len(rows))
        for r in rows:
            steps += 1; dflt += (r.get("action") or "").strip() in ("S", "")
            t = (r.get("model1_token_num") or "").strip()
            if t: tok.append(float(t))
            resp = r.get("model1_response") or ""
            if resp: nobox += "boxed" not in resp
    n = len(rew)
    if not n: return None
    ci = 1.96 * st.stdev(rew) / math.sqrt(n) if n > 1 else 0.0
    return dict(variant=os.path.basename(os.path.dirname(d)), load=m["load"], mode=m["mode"], tp=int(m["tp"]),
                ibudget=int(m["ib"]), n=n, reward=st.mean(rew), ci95=ci, turns=st.mean(turns),
                tok_per_step=st.mean(tok) if tok else float("nan"),
                default_S=dflt / steps if steps else float("nan"), no_boxed=nobox / steps if steps else float("nan"))

def main():
    roots = sys.argv[1:] or ["."]
    rows = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*", "snake_*"))):
            if os.path.isdir(d):
                s = summarize(d)
                if s: rows.append(s)
    rows.sort(key=lambda r: (r["mode"], r["variant"], r["load"], r["tp"], r["ibudget"]))
    print(f'{"variant":10s} {"mode":8s} L {"tp":>6s} {"ib":>5s} {"n":>3s} {"reward":>7s} {"±ci":>5s} {"turns":>6s} {"tok/step":>8s} {"S%":>5s} {"nobox%":>6s}')
    for r in rows:
        print(f'{r["variant"]:10s} {r["mode"]:8s} {r["load"]} {r["tp"]:6d} {r["ibudget"]:5d} {r["n"]:3d} {r["reward"]:7.2f} {r["ci95"]:5.2f} '
              f'{r["turns"]:6.1f} {r["tok_per_step"]:8.0f} {100*r["default_S"]:5.1f} {100*r["no_boxed"]:6.1f}')
    out = os.path.join(roots[0], "summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])) if rows else None
        if w: w.writeheader(); w.writerows(rows)
    print("wrote", out)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    reactive = [r for r in rows if r["mode"] == "reactive"]
    if not reactive: return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, load in zip(axes, "EMH"):
        for v in sorted({r["variant"] for r in reactive}):
            pts = sorted((r["tok_per_step"], r["reward"], r["ci95"], r["ibudget"]) for r in reactive if r["variant"] == v and r["load"] == load)
            if pts:
                ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3, label=v)
                for p in pts: ax.annotate(str(p[3]), (p[0], p[1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"load {load}"); ax.set_xscale("log"); ax.set_xlabel("tokens per step (log); labels = internal budget")
        ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("terminal score"); axes[0].legend(frameon=False)
    fig.tight_layout(); p = os.path.join(roots[0], "exp_reward_vs_tokens.png"); fig.savefig(p, dpi=160); print("wrote", p)

if __name__ == "__main__":
    main()
