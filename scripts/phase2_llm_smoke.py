"""Smoke test + throughput measurement for the LLM stack. Run inside envs/llm:
   cd envs/llm && uv run python ../../scripts/phase2_llm_smoke.py --model Qwen/Qwen2.5-7B-Instruct
Writes results/phase2_rung2/llm_smoke_<model>.json"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci.phase2.llm_backend import ChatGenerator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--n", type=int, default=96)
    a = ap.parse_args()
    out = ROOT / "results" / "phase2_rung2"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = ChatGenerator(a.model)
    load_s = time.time() - t0
    mem = torch.cuda.memory_allocated() / 2**30
    chats = [[{"role": "system", "content": "You are a resident of the fictional city of Verlane posting on a local forum."},
              {"role": "user", "content": f"In at most 280 characters, write a comment (variant {i}) reacting to today's news that the council published a study on a congestion charge. Do not mention that you were asked."}]
             for i in range(a.n)]
    texts = g.generate(chats, max_new_tokens=90, batch_size=a.batch, seed=0)
    st = g.throughput()
    peak = torch.cuda.max_memory_allocated() / 2**30
    rep = dict(model=a.model, revision=g.revision, load_seconds=load_s, weights_gib=mem,
               peak_gib=peak, batch=a.batch, n_prompts=a.n, torch=torch.__version__, **st,
               sample=texts[:3])
    (out / f"llm_smoke_{a.model.split('/')[-1]}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "sample"}, indent=1))
    for t in texts[:3]:
        print("---", t[:300])


if __name__ == "__main__":
    main()
