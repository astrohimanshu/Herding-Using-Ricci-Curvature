"""Rung 2 fidelity check (run inside envs/llm): live, feed-conditioned comment generation for
every agent-day of one Rung 1 seed (ramp + control, first T days), instead of the bank lookup.
The stance is still the true Rung 1 stance; only the wording is generated live and may refer to
what the agent's followees wrote the day before. Comments are then read back with the same
mpnet + LR reader. Writes results/phase2_rung2/fidelity/<cond>_seed{s}.{parquet,npz} (+ .done)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci.phase2 import text_channel as tc  # noqa: E402
from herding_ricci.phase2.llm_backend import ChatGenerator  # noqa: E402

R1 = ROOT / "results" / "phase2_rung1" / "delta0.5"
OUT = ROOT / "results" / "phase2_rung2" / "fidelity"


def live_prompt(style, stance, event_idx, persona, feed):
    msgs = tc.build_prompt(style, stance, event_idx, persona)
    feed_txt = "\n".join(f"- {f}" for f in feed)
    msgs[1]["content"] = (f"Recent comments from accounts you follow:\n{feed_txt}\n\n" + msgs[1]["content"] +
                          " You may react to what your followees wrote, but keep your own position.")
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--difficulty", default="D1")
    ap.add_argument("--batch", type=int, default=33)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(R1 / f"seed{a.seed:03d}.npz")
    A = np.load(ROOT / "results" / "phase2_rung1" / "sweeps" / "er_graph.npy")
    N = A.shape[0]
    rng = np.random.default_rng([a.seed, 202, {"D0": 0, "D1": 1, "D2": 2}[a.difficulty]])
    styles = tc.assign_styles(N, a.difficulty, rng)             # same styles as the bank rendering of this seed
    pool = tc.persona_pool("main", 40, 11)
    personas = [pool[rng.integers(len(pool))] for _ in range(N)]
    followees = [np.nonzero(A[i])[0] for i in range(N)]
    gen = ChatGenerator(a.model)
    cal = pd.read_parquet(ROOT / "results" / "phase2_rung2" / "bank_calib.parquet")
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(enc.encode(cal["text"].tolist(), batch_size=128, normalize_embeddings=True), cal["stance"].to_numpy())
    t0 = time.time()
    for cond in ("ramp", "ctrl"):
        tag = f"{cond}_seed{a.seed}"
        if (OUT / f"{tag}.done").exists():
            continue
        st = d[f"stances_{cond}"][:a.T]
        prev = ["(no comments yet)"] * N
        rows = []
        part = OUT / f"{tag}_partial.parquet"
        t_start = 0
        if part.exists():                                   # resume after a crash
            pdf = pd.read_parquet(part); rows = pdf.to_dict("records"); t_start = int(pdf["day"].max()) + 1
            prev = [pdf[(pdf.day == t_start - 1) & (pdf.agent == i)]["text"].iloc[0] for i in range(N)]
            print(f"[fidelity] resuming {tag} at day {t_start}", flush=True)
        for t in range(t_start, a.T):
            chats = []
            for i in range(N):
                pick = rng.choice(followees[i], min(3, len(followees[i])), replace=False)
                chats.append(live_prompt(styles[i], int(st[t, i]), t % 30, personas[i], [prev[j] for j in pick]))
            texts = gen.generate(chats, max_new_tokens=110, temperature=0.9, batch_size=a.batch, seed=9000 + t)
            texts = [x.strip().strip('"') for x in texts]
            prev = texts
            for i in range(N):
                rows.append(dict(day=t, agent=i, style=styles[i], stance=int(st[t, i]), text=texts[i]))
            if t % 10 == 9:
                pd.DataFrame(rows).to_parquet(part, index=False)
                print(f"[fidelity] {tag} day {t+1}/{a.T} {time.time()-t0:.0f}s {gen.throughput()['gen_tok_per_s']:.0f} tok/s", flush=True)
        df = pd.DataFrame(rows)
        df["read_stance"] = clf.predict(enc.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True)).astype(int)
        df.to_parquet(OUT / f"{tag}.parquet", index=False)
        shat = np.zeros((a.T, N), np.int8)
        shat[df["day"].to_numpy(), df["agent"].to_numpy()] = df["read_stance"].to_numpy()
        np.savez_compressed(OUT / f"{tag}.npz", shat=shat, stances=st, styles=styles)
        (OUT / f"{tag}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"[fidelity] {tag} done: live read-back accuracy {np.mean(shat == st):.3f}", flush=True)
    json.dump(dict(vars(a), revision=gen.revision, throughput=gen.throughput(), seconds=time.time() - t0), open(OUT / "config.json", "w"), indent=2)
    (OUT / "fidelity.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
