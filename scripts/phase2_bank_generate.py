"""Generate the Rung 2 comment banks with the LLM (run inside envs/llm).

main bank : style(3) x stance(3) x event(30) x variants(30) = 8,100 comments, main persona pool
calib bank: same grid x 10 variants = 2,700 comments, disjoint persona pool and seeds

Writes results/phase2_rung2/bank_{main,calib}.parquet (+ .done) and a config JSON.
Resumable per style chunk."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci.phase2 import text_channel as tc  # noqa: E402
from herding_ricci.phase2.llm_backend import ChatGenerator  # noqa: E402

OUT = ROOT / "results" / "phase2_rung2"


def build_jobs(kind, variants, seed):
    rng = np.random.default_rng([seed, hash(kind) % 1000])
    pool = tc.persona_pool(kind, 40, seed)
    jobs = []
    for style in tc.STYLES:
        for stance in (-1, 0, 1):
            for e in range(len(tc.EVENTS)):
                for v in range(variants):
                    jobs.append(dict(bank=kind, style=style, stance=stance, event=e, variant=v,
                                     persona=pool[rng.integers(len(pool))]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--main-variants", type=int, default=30)
    ap.add_argument("--calib-variants", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.9)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gen = ChatGenerator(a.model)
    cfg = vars(a) | dict(revision=gen.revision, n_events=len(tc.EVENTS))
    (OUT / "bank_config.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.time()
    for kind, variants, seed in [("main", a.main_variants, 11), ("calib", a.calib_variants, 23)]:
        final = OUT / f"bank_{kind}.parquet"
        if final.exists():
            continue
        jobs = build_jobs(kind, variants, seed)
        parts = []
        for style in tc.STYLES:
            part = OUT / f"bank_{kind}_{style}.parquet"
            if part.exists():
                parts.append(pd.read_parquet(part))
                continue
            sub = [j for j in jobs if j["style"] == style]
            chats = [tc.build_prompt(j["style"], j["stance"], j["event"], j["persona"]) for j in sub]
            texts = gen.generate(chats, max_new_tokens=110, temperature=a.temperature,
                                 batch_size=a.batch, seed=seed * 1000 + tc.STYLES.index(style))
            df = pd.DataFrame(sub)
            df["text"] = [t.strip().strip('"') for t in texts]
            df["n_chars"] = df["text"].str.len()
            df.to_parquet(part, index=False)
            parts.append(df)
            print(f"[bank] {kind}/{style} {len(df)} comments  {time.time()-t0:.0f}s  "
                  f"{gen.throughput()['gen_tok_per_s']:.0f} gen tok/s", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(final, index=False)
        (OUT / f"bank_{kind}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "throughput_bank.json").write_text(json.dumps(gen.throughput(), indent=2))
    print("[bank] all done", json.dumps(gen.throughput()))


if __name__ == "__main__":
    main()
