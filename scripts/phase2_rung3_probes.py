"""Rung 3 calibration probes (run inside envs/llm): measure P(stance | feed mean m) for
8 archetypes x 4 disposition levels x 9 feed compositions x n samples, plus a composition
check (m = 0 with 2 vs 6 neutral posts). Feeds are plain-style comments from the main bank.

Writes results/phase2_rung3/probes.parquet, probe_fit.json (+ probes.done)."""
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
from herding_ricci.phase2 import social_sim as ss  # noqa: E402
from herding_ricci.phase2.llm_backend import ChatGenerator  # noqa: E402

OUT = ROOT / "results" / "phase2_rung3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-retries", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bank = pd.read_parquet(ROOT / "results" / "phase2_rung2" / "bank_main.parquet")
    bank = bank[bank["style"] == "plain"]
    texts = {s: bank[bank["stance"] == s]["text"].to_numpy() for s in (-1, 0, 1)}
    rng = np.random.default_rng(303)

    jobs = []
    for arch in range(len(la.ARCHETYPES)):
        for level in la.LEVELS:
            for n_plus in range(9):
                for smp in range(a.samples):
                    posts, m = la.probe_feed(n_plus, 2, texts, rng)
                    jobs.append(dict(archetype=arch, level=level, n_plus=n_plus, n_neutral=2, m=m, sample=smp,
                                     event=int(rng.integers(30)), posts=posts, check="main"))
            # composition check: m = 0 with 6 neutral posts (2 for, 2 against)
            for smp in range(a.samples):
                posts, m = la.probe_feed(2, 6, texts, rng)
                jobs.append(dict(archetype=arch, level=level, n_plus=2, n_neutral=6, m=m, sample=smp,
                                 event=int(rng.integers(30)), posts=posts, check="neutral6"))
    print(f"[probes] {len(jobs)} calls", flush=True)
    gen = ChatGenerator(a.model)
    t0 = time.time()
    pending = list(range(len(jobs)))
    stance = [None] * len(jobs)
    comment = [None] * len(jobs)
    raw = [None] * len(jobs)
    attempts = np.zeros(len(jobs), int)
    for attempt in range(a.max_retries):
        if not pending:
            break
        chats = [[{"role": "system", "content": la.system_prompt(jobs[i]["archetype"], jobs[i]["level"])},
                  {"role": "user", "content": la.user_prompt(jobs[i]["posts"], jobs[i]["event"])}] for i in pending]
        outs = gen.generate(chats, max_new_tokens=120, temperature=0.9, batch_size=a.batch, seed=500 + attempt)
        still = []
        for i, o in zip(pending, outs):
            attempts[i] += 1
            raw[i] = o
            s, c = la.parse_response(o)
            if s is None:
                still.append(i)
            else:
                stance[i], comment[i] = s, c
        print(f"[probes] attempt {attempt+1}: {len(pending)-len(still)} parsed, {len(still)} failed  "
              f"{time.time()-t0:.0f}s  {gen.throughput()['gen_tok_per_s']:.0f} gen tok/s", flush=True)
        pending = still
    df = pd.DataFrame([{k: v for k, v in j.items() if k != "posts"} for j in jobs])
    df["stance"] = stance
    df["comment"] = comment
    df["raw"] = raw
    df["attempts"] = attempts
    df["parse_failed"] = df["stance"].isna()
    df.to_parquet(OUT / "probes.parquet", index=False)
    fail_rate = float(df["parse_failed"].mean())

    # ---- fit per level (pooled over archetypes; symmetric leans average out) ----
    fits = {}
    ok = df[~df.parse_failed & (df.check == "main")]
    for level in la.LEVELS:
        g = ok[ok.level == level]
        f = la.fit_logit(g["m"].to_numpy(), g["stance"].to_numpy(float))
        f.update(la.bootstrap_fit(g["m"].to_numpy(), g["stance"].to_numpy(float), n_boot=200, seed=1))
        f["rho"] = f["J"] / ss.jc_mean_field(f["delta"])
        f["J_c_mf_at_delta"] = ss.jc_mean_field(f["delta"])
        cells = []
        for m, gg in g.groupby("m"):
            counts = [int((gg.stance == k).sum()) for k in (-1, 0, 1)]
            cells.append(dict(m=float(m), n=len(gg), P_minus=counts[0] / len(gg), P_0=counts[1] / len(gg),
                              P_plus=counts[2] / len(gg), **la.cell_closed_form(counts)))
        f["cells"] = cells
        fits[level] = f
        print(f"[fit] {level}: h={f['h']:.3f} J={f['J']:.3f} Delta={f['delta']:.3f} rho=J/Jc_mf={f['rho']:.3f}", flush=True)
    # per-archetype h (lean check)
    arch_fits = {}
    for arch, g in ok.groupby("archetype"):
        f = la.fit_logit(g["m"].to_numpy(), g["stance"].to_numpy(float))
        arch_fits[int(arch)] = f
    rep = dict(model=a.model, revision=gen.revision, n_calls=len(jobs), parse_fail_rate=fail_rate,
               throughput=gen.throughput(), fits=fits, archetype_fits=arch_fits,
               seconds=time.time() - t0)
    (OUT / "probe_fit.json").write_text(json.dumps(rep, indent=2, default=float))
    (OUT / "probes.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[probes] done in {time.time()-t0:.0f}s, parse failure rate {fail_rate:.3%}")


if __name__ == "__main__":
    main()
