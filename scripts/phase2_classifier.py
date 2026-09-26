"""Read the comment banks back with a classifier from a different model family (run in envs/llm).

Primary: sentence-transformers/all-mpnet-base-v2 embeddings + multinomial logistic regression
trained on the calibration bank only; every main-bank comment is classified once.

Writes results/phase2_rung2/bank_main_read.parquet, confusion_by_style.csv,
classifier_report.json (+ classifier.done)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase2_rung2"


def main():
    t0 = time.time()
    main_df = pd.read_parquet(OUT / "bank_main.parquet")
    cal_df = pd.read_parquet(OUT / "bank_calib.parquet")
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    Xc = enc.encode(cal_df["text"].tolist(), batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    Xm = enc.encode(main_df["text"].tolist(), batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    clf = LogisticRegression(max_iter=2000, C=2.0)
    clf.fit(Xc, cal_df["stance"].to_numpy())
    main_df["read_stance"] = clf.predict(Xm).astype(int)
    proba = clf.predict_proba(Xm)
    for k, c in enumerate(clf.classes_):
        main_df[f"p_{int(c)}"] = proba[:, k]
    main_df["correct"] = main_df["read_stance"] == main_df["stance"]
    main_df.to_parquet(OUT / "bank_main_read.parquet", index=False)

    rows = []
    for style, g in main_df.groupby("style"):
        C = confusion_matrix(g["stance"], g["read_stance"], labels=[-1, 0, 1], normalize="true")
        for i, s in enumerate([-1, 0, 1]):
            rows.append(dict(style=style, true_stance=s, read_minus=C[i, 0], read_neutral=C[i, 1],
                             read_plus=C[i, 2], n=int((g["stance"] == s).sum())))
    pd.DataFrame(rows).to_csv(OUT / "confusion_by_style.csv", index=False)
    rep = dict(
        n_main=len(main_df), n_calib=len(cal_df),
        train_accuracy=float(clf.score(Xc, cal_df["stance"])),
        accuracy_overall=float(main_df["correct"].mean()),
        accuracy_by_style={s: float(g["correct"].mean()) for s, g in main_df.groupby("style")},
        accuracy_by_stance={int(s): float(g["correct"].mean()) for s, g in main_df.groupby("stance")},
        mean_chars_by_style={s: float(g["n_chars"].mean()) for s, g in main_df.groupby("style")},
        seconds=time.time() - t0, embedder="sentence-transformers/all-mpnet-base-v2",
        classifier="LogisticRegression(C=2.0, multinomial)")
    (OUT / "classifier_report.json").write_text(json.dumps(rep, indent=2))
    (OUT / "classifier.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
