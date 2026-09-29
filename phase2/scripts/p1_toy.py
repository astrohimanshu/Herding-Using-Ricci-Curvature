"""Part 1 toy: five traders, twelve days, the whole pipeline printed by hand-checkable steps.

Design: A, B, C drift into a buying clique from day 6; D sits on the fence and joins the herd on
day 11 (which is what pushes the order parameter over the event line); E is a contrarian who sells
from day 5 on. With five agents, |mean action| stays at 0.4 while the clique of three buys, D holds
and E sells, so the geometric alarm (clique) fires before the event (D's capitulation).
Window Tw = 4 days, threshold w0 = 0.5, alpha = 0.5, CUSUM on kappa-bar-plus with k = 0.1, h = 1.0.
The event is the first day the order parameter V_a = |mean action| exceeds 0.5."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_pipeline import walkthrough, matrix_df, edge_table, actions_df, AGENTS  # noqa: E402

#                day: 1   2   3   4   5   6   7   8   9  10  11  12
ACTIONS = np.array([[-1,  0, +1, -1, +1, +1, +1, +1, +1, +1, +1, +1],   # A  buys from day 5
                    [ 0, -1, -1, +1,  0, +1, +1, +1, +1, +1, +1, +1],   # B  buys from day 6
                    [+1, +1,  0,  0, -1, +1, +1, +1, +1, +1, +1, +1],   # C  buys from day 6
                    [ 0, +1, -1, +1, +1,  0,  0,  0,  0,  0, +1, +1],   # D  waits, joins on day 11
                    [-1, +1, +1,  0, -1, -1, -1, -1, -1, -1, -1, -1]]).T  # E  contrarian, sells from day 5
THETA_EVENT = 0.5


def order_parameter(actions):
    return np.abs(actions.mean(axis=1))


def run():
    out = walkthrough(ACTIONS, tw=4, w0=0.5, alpha=0.5, k=0.1, h=1.0)
    Va = order_parameter(ACTIONS)
    ev = np.nonzero(Va > THETA_EVENT)[0]
    out["Va"] = Va
    out["tau_star"] = int(ev[0]) + 1 if len(ev) else None
    out["lead"] = (out["tau_star"] - out["alarm_day"]) if (out["tau_star"] and out["alarm_day"]) else None
    out["actions"] = ACTIONS
    return out


def summary_table(out):
    rows = []
    for d, kb, S in zip(out["days"], out["kbar_plus"], out["cusum"]):
        sn = out["snaps"][d]
        rows.append({"day": int(d), "edges kept": int((sn["W"] > 0).sum() // 2), "edges in components >= 3": sn["n_edges"],
                     "kappa_bar_plus": round(kb, 4), "CUSUM S_t": round(float(S), 4),
                     "alarm": "ALARM" if S > out["h"] else "", "V_a": round(float(out["Va"][d - 1]), 2),
                     "event": "EVENT" if out["Va"][d - 1] > THETA_EVENT else ""})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = run()
    print(actions_df(ACTIONS).to_string(), "\n")
    for d in (4, 8):
        print(f"--- day {d}: raw agreement w over days {d-3}..{d} ---")
        print(matrix_df(out["snaps"][d]["raw"]).to_string())
        print(f"kept (w > 0.5):")
        print(matrix_df(out["snaps"][d]["W"]).to_string())
        print("walk clouds mu (rows):")
        print(matrix_df(out["snaps"][d]["mus"]).to_string())
        print(edge_table(out["snaps"][d]).to_string(), "\n")
    print(summary_table(out).to_string())
    print(f"\nalarm day {out['alarm_day']}, tau* {out['tau_star']}, lead {out['lead']}")
