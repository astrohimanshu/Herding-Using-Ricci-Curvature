"""Rung 3 main runs (run inside envs/llm): N = 66 LLM agents on the Rung 1 ER graph choose
their own stance each day from a feed of K = 10 posts written by accounts they follow.
Each agent-day uses the 'high' disposition level with probability p(t), else the 'low' one.

Ramp:    p(t) = p* (0.6 + 0.8 t/T) clipped to [0, 1];   control: p(t) = p* (0.1 + 0.8 t/T).
p*, low, high come from results/phase2_rung3/schedule.json (written by the notebook/plan step).

Writes results/phase2_rung3/runs/<cond>_seed{s}.npz + comments parquet + .done (resumable per day)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci.phase2 import llm_agents as la  # noqa: E402
from herding_ricci.phase2.llm_backend import ChatGenerator  # noqa: E402

OUT = ROOT / "results" / "phase2_rung3" / "runs"
K = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--cond", choices=["ramp", "ctrl"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--batch", type=int, default=66)
    ap.add_argument("--max-retries", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sched = json.loads((ROOT / "results" / "phase2_rung3" / "schedule.json").read_text())
    p_star, low, high = sched["p_star"], sched["low"], sched["high"]
    A = np.load(ROOT / "results" / "phase2_rung1" / "sweeps" / "er_graph.npy")
    N = A.shape[0]
    t = np.arange(a.T)
    p_t = np.clip(p_star * ((0.6 if a.cond == "ramp" else 0.1) + 0.8 * t / a.T), 0, 1)
    rng = np.random.default_rng([a.seed, 909, a.cond == "ramp"])
    archetype = rng.integers(0, len(la.ARCHETYPES), N)
    bank = pd.read_parquet(ROOT / "results" / "phase2_rung2" / "bank_main.parquet")
    bank = bank[bank["style"] == "plain"]
    tag = f"{a.cond}_seed{a.seed}"
    ckpt = OUT / f"{tag}_partial.npz"
    if ckpt.exists():
        d = np.load(ckpt, allow_pickle=True)
        stances = d["stances"]; comments = list(d["comments"]); levels = d["levels"]; fails = d["fails"]; t_start = int(d["t_done"])
        print(f"[main] resuming {tag} at day {t_start}")
    else:
        stances = np.zeros((a.T, N), np.int8); levels = np.zeros((a.T, N), np.int8); fails = np.zeros(a.T, int)
        comments = []; t_start = 0
    # day -1 comments: random plain bank comments with random stances (a neutral starting crowd)
    init_idx = rng.integers(0, len(bank), N)
    prev_comments = bank.iloc[init_idx]["text"].tolist()
    prev_stances = bank.iloc[init_idx]["stance"].to_numpy()
    if t_start > 0:
        prev_comments = [c["comment"] for c in comments[-N:]]
    gen = ChatGenerator(a.model)
    followees = [np.nonzero(A[i])[0] for i in range(N)]
    t0 = time.time()
    for day in range(t_start, a.T):
        use_high = rng.random(N) < p_t[day]
        lev = np.where(use_high, high, low)
        chats = []
        for i in range(N):
            f = followees[i]
            pick = rng.choice(f, K, replace=len(f) < K)
            posts = [prev_comments[j] for j in pick]
            chats.append([{"role": "system", "content": la.system_prompt(int(archetype[i]), lev[i])},
                          {"role": "user", "content": la.user_prompt(posts, day % 30)}])
        st = [None] * N; cm = [None] * N
        pending = list(range(N))
        for attempt in range(a.max_retries):
            outs = gen.generate([chats[i] for i in pending], max_new_tokens=120, temperature=0.9,
                                batch_size=a.batch, seed=7000 + day * 10 + attempt)
            still = []
            for i, o in zip(pending, outs):
                s, c = la.parse_response(o)
                if s is None:
                    still.append(i)
                else:
                    st[i], cm[i] = s, c
            pending = still
            if not pending:
                break
        for i in pending:                      # unparseable after retries: keep yesterday's stance, empty comment
            st[i] = int(prev_stances[i]); cm[i] = ""
        fails[day] = len(pending)
        stances[day] = st; levels[day] = [0 if l == low else 1 for l in lev]
        for i in range(N):
            comments.append(dict(day=day, agent=i, level=lev[i], stance=st[i], comment=cm[i]))
        prev_comments = [c if c else "(no comment today)" for c in cm]
        prev_stances = np.array(st)
        if day % 5 == 4 or day == a.T - 1:
            np.savez_compressed(ckpt, stances=stances, levels=levels, fails=fails, t_done=day + 1,
                                comments=np.array(comments, dtype=object))
            M = stances[:day + 1].mean(1)
            print(f"[main] {tag} day {day+1}/{a.T} p={p_t[day]:.3f} M={M[-1]:+.3f} |M|5d={np.abs(M[-5:]).mean():.3f} "
                  f"fails={fails[:day+1].sum()} {time.time()-t0:.0f}s {gen.throughput()['gen_tok_per_s']:.0f} tok/s", flush=True)
    np.savez_compressed(OUT / f"{tag}.npz", stances=stances, levels=levels, fails=fails, p_t=p_t, archetype=archetype,
                        A=A, T=a.T, p_star=p_star)
    pd.DataFrame(comments).to_parquet(OUT / f"{tag}_comments.parquet", index=False)
    json.dump(dict(vars(a), p_star=p_star, low=low, high=high, revision=gen.revision, throughput=gen.throughput(),
                   parse_fail_total=int(fails.sum()), seconds=time.time() - t0),
              open(OUT / f"{tag}_config.json", "w"), indent=2)
    (OUT / f"{tag}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[main] {tag} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
