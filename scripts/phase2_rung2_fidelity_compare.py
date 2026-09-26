"""Compare the live-generation fidelity run with the bank rendering of the same seed (main env).
Writes results/tables/phase2_rung2/tab11_fidelity-live-vs-bank_<stamp>.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import text_channel as tc  # noqa: E402

F = ROOT / "results" / "phase2_rung2" / "fidelity"
D1 = ROOT / "results" / "phase2_rung2" / "D1"
OUT = ROOT / "results" / "tables" / "phase2_rung2"


def main():
    rows = []
    for cond in ("ramp", "ctrl"):
        f = F / f"{cond}_seed20.npz"
        if not f.exists():
            continue
        d = np.load(f); bank = np.load(D1 / "seed020.npz")
        T = d["shat"].shape[0]
        st, live, bnk = d["stances"], d["shat"], bank[f"shat_{cond}"][:T]
        N = st.shape[1]
        mis_live = (live != st).mean(1); mis_bank = (bnk != st).mean(1)
        ts, S_true = pl.curvature_series(st, tw=20, dt=3); _, S_live = pl.curvature_series(live, tw=20, dt=3); _, S_bank = pl.curvature_series(bnk, tw=20, dt=3)
        df = pd.read_parquet(F / f"{cond}_seed20.parquet")
        acc_style = df.assign(ok=df.read_stance == df.stance).groupby("style").ok.mean().to_dict()
        rows.append(dict(condition=cond, T=T, accuracy_live=float(1 - mis_live.mean()), accuracy_bank=float(1 - mis_bank.mean()),
                         overdispersion_live=tc.overdispersion(mis_live, N), overdispersion_bank=tc.overdispersion(mis_bank, N),
                         mean_chars_live=float(df.text.str.len().mean()),
                         corr_mass_live_vs_true=float(np.corrcoef(S_live["mass"], S_true["mass"])[0, 1]),
                         corr_mass_bank_vs_true=float(np.corrcoef(S_bank["mass"], S_true["mass"])[0, 1]),
                         corr_kall_live_vs_true=float(np.corrcoef(S_live["kall"], S_true["kall"])[0, 1]),
                         corr_kall_bank_vs_true=float(np.corrcoef(S_bank["kall"], S_true["kall"])[0, 1]),
                         nedge_mean_true=float(S_true["nedge"].mean()), nedge_mean_live=float(S_live["nedge"].mean()), nedge_mean_bank=float(S_bank["nedge"].mean()),
                         **{f"accuracy_live_{k}": float(v) for k, v in acc_style.items()}))
    if rows:
        out = pd.DataFrame(rows); stamp = time.strftime("%Y-%m-%d_%H%M")
        OUT.mkdir(parents=True, exist_ok=True); out.to_csv(OUT / f"tab11_fidelity-live-vs-bank_{stamp}.csv", index=False)
        pd.set_option("display.width", 250); print(out.round(3).T.to_string())
    else:
        print("no fidelity runs found")


if __name__ == "__main__":
    main()
