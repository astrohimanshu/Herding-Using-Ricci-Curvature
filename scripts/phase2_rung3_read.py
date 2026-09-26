"""Read the Rung 3 agents' comments back with the Rung 2 classifier (run inside envs/llm).
Re-fits the same mpnet + logistic-regression reader on the calibration bank (deterministic)
and writes results/phase2_rung3/runs/<tag>_read.npz with shat (T, N)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results" / "phase2_rung2"
R3 = ROOT / "results" / "phase2_rung3" / "runs"


def main():
    cal = pd.read_parquet(R2 / "bank_calib.parquet")
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(enc.encode(cal["text"].tolist(), batch_size=128, normalize_embeddings=True), cal["stance"].to_numpy())
    for f in sorted(glob.glob(str(R3 / "*.done"))):
        tag = Path(f).stem
        if (R3 / f"{tag}_read.npz").exists():
            continue
        cm = pd.read_parquet(R3 / f"{tag}_comments.parquet")
        texts = cm["comment"].fillna("").replace("", "(no comment today)").tolist()
        pred = clf.predict(enc.encode(texts, batch_size=128, normalize_embeddings=True)).astype(np.int8)
        T, N = int(cm["day"].max()) + 1, int(cm["agent"].max()) + 1
        shat = np.zeros((T, N), np.int8)
        shat[cm["day"].to_numpy(), cm["agent"].to_numpy()] = pred
        np.savez_compressed(R3 / f"{tag}_read.npz", shat=shat)
        print(f"[read] {tag}: accuracy vs declared stance {np.mean(pred == cm['stance'].to_numpy()):.3f}")


if __name__ == "__main__":
    main()
