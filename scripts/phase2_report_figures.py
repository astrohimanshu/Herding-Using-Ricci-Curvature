"""Page-width re-plots of the Phase 2 (Rungs 1-3) results, drawn from the saved run files only.

No simulation is run here. Inputs are the per-seed archives in results/phase2_rung*/ and the
tables in results/tables/phase2_rung*/ written by the rung notebooks. Outputs follow the usual
convention under the phase tag `phase2_report`:
    results/figures/phase2_report/figNN_short-title_STAMP.png   (dpi 200)
    results/tables/phase2_report/tabNN_short-title_STAMP.csv
The toy example (5 users, 12 days) is evaluated with the same pipeline functions.

Usage: uv run python scripts/phase2_report_figures.py
"""
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import detectors as det, evaluate as ev, ews, social_sim as ss  # noqa: E402
from herding_ricci.phase2 import rung1_analysis as ra  # noqa: E402

PHASE = "phase2_report"
FIG = ROOT / "results" / "figures" / PHASE
TAB = ROOT / "results" / "tables" / PHASE
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)
STAMP = datetime.now().strftime("%Y-%m-%d_%H%M")
R1 = ROOT / "results" / "phase2_rung1"
R3 = ROOT / "results" / "phase2_rung3"
mpl.rcParams.update({"axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                     "axes.titlesize": 13, "figure.titlesize": 13, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 200, "font.family": "DejaVu Sans"})
RED, BLUE, GREY, GREEN, ORANGE, PURPLE = "#c0392b", "#2980b9", "#7f8c8d", "#27ae60", "#e67e22", "#8e44ad"
BOX = dict(fc="white", ec="none", alpha=0.85)
DERIVED = []            # (key, value, source) rows for the report's derived-numbers table


def tab(phase, pat):
    return pd.read_csv(sorted(glob.glob(str(ROOT / "results" / "tables" / phase / pat)))[-1])


def save_fig(fig, n, name):
    p = FIG / f"fig{n:02d}_{name}_{STAMP}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); print("[figure]", p.name)


def save_tab(df, n, name):
    p = TAB / f"tab{n:02d}_{name}_{STAMP}.csv"
    df.to_csv(p, index=False); print("[table ]", p.name, len(df))


def note(key, value, source):
    DERIVED.append(dict(key=key, value=value, source=source))


def vline(ax, x, text, color, y=0.96, ls="--", ha="left"):
    ax.axvline(x, color=color, ls=ls, lw=1.4)
    lo, hi = ax.get_ylim(); x0, x1 = ax.get_xlim(); dx = 0.012 * (x1 - x0)
    ax.text(x + (dx if ha == "left" else -dx), lo + y * (hi - lo), text, color=color, fontsize=9, ha=ha, va="top", bbox=BOX)


# ------------------------------------------------------------------ fig01: the choice rule in one picture
def fig_choice_rule():
    J, delta = 2.0, 0.5
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharey=True)
    for ax, m in zip(axes, (-0.5, 0.0, 0.5)):
        p = ss.stance_probs(J * m, delta)
        ax.bar(["against\n(−1)", "silent\n(0)", "for\n(+1)"], p, color=[RED, GREY, BLUE])
        for k, v in enumerate(p):
            ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
        ax.set_title(f"feed $m_i$ = {m:+.1f}", fontsize=12); ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("probability of\neach stance")
    fig.suptitle(f"One user's choice at feed weight J = {J:.0f}, cost Δ = {delta}, no private lean", y=1.10)
    save_fig(fig, 1, "choice-rule-three-feeds")


# ------------------------------------------------------------------ fig02: tipping curve and hysteresis
def fig_tipping():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    ax = axes[0]
    for delta, col, nm in ((0.5, BLUE, "Δ = 0.5 (gradual)"), (2.0, RED, "Δ = 2.0 (abrupt)")):
        Jc = ss.jc_mean_field(delta); x = np.linspace(0.6, 1.4, 321)
        up, down = [], []
        m = 1e-3
        for r in x:                                   # up-ramp: follow the branch from the mixed state
            m = max(m, 1e-3)
            for _ in range(4000):
                m = ss.mf_map(m, r * Jc, delta)
            up.append(m)
        m = 1.0
        for r in x[::-1]:                             # down-ramp: follow the branch from the aligned state
            m = max(m, 1e-3)
            for _ in range(4000):
                m = ss.mf_map(m, r * Jc, delta)
            down.append(m)
        down = down[::-1]
        ax.plot(x, up, color=col, lw=2.2, label=nm)
        if delta > np.log(4):
            ax.plot(x, down, color=col, lw=2.2, ls="--", label="Δ = 2.0, coming back down")
    ax.axvline(1.0, color="k", ls=":", lw=1.2); ax.text(1.02, 0.03, "$J_c^{MF}$", fontsize=10, bbox=BOX)
    ax.set_xlabel("feed weight $J/J_c^{MF}$ (dimensionless)"); ax.set_ylabel("shared stance $|m|$ (0 to 1)")
    ax.set_title("(a) theory: everyone sees everyone", fontsize=11); ax.set_ylim(-0.03, 1.7); ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    h = tab("phase2_rung1", "tab04_*.csv"); Jc = ss.jc_mean_field(2.0)
    ax.plot(h.J / Jc, h.absM_up, "o-", ms=3, color=RED, lw=1.6, label="feed weight rising")
    ax.plot(h.J / Jc, h.absM_down, "s--", ms=3, color=PURPLE, lw=1.6, label="feed weight falling")
    jstar = tab("phase2_rung1", "tab01_*.csv").set_index("delta").loc[2.0, "J_c_star"]
    ax.set_ylim(-0.03, 1.7)
    vline(ax, jstar / Jc, f"$J_c^*$ = {jstar:.2f}", "k", y=0.3)
    ax.set_xlabel("feed weight $J/J_c^{MF}$ (dimensionless)"); ax.set_ylabel("mean $|M|$ (0 to 1)")
    ax.set_title("(b) simulation, Δ = 2.0, 66 users", fontsize=11); ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Gradual versus abrupt tipping, and the memory of the abrupt crowd", y=1.03)
    plt.tight_layout(); save_fig(fig, 2, "tipping-curve-and-hysteresis")


# ------------------------------------------------------------------ fig03: susceptibility sweep
def fig_sweep():
    t1 = tab("phase2_rung1", "tab01_*.csv").set_index("delta")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, d in zip(axes, (0.5, 2.0)):
        df = pd.read_csv(R1 / "sweeps" / f"chi_er_delta{d}.csv")
        g = df.groupby("J").agg(chi=("chi", "mean"), se=("chi", "sem"))
        ax.errorbar(g.index, g.chi, yerr=g.se, fmt="o-", ms=3.5, color=BLUE, lw=1.5, label="χ (mean ± s.e., 20 seeds)")
        ax.set_ylim(0, g.chi.max() * 1.45)
        vline(ax, t1.loc[d, "J_c_mf"], f"$J_c^{{MF}}$ = {t1.loc[d, 'J_c_mf']:.2f}", GREY, y=0.97, ls=":", ha="right" if d < 1 else "left")
        vline(ax, t1.loc[d, "J_c_star"], f"$J_c^*$ = {t1.loc[d, 'J_c_star']:.2f}", RED, y=0.80, ls="-", ha="left" if d < 1 else "right")
        ax.set_xlabel("feed weight $J$ (held constant)"); ax.set_title(f"Δ = {d}", fontsize=12)
        ax.legend(loc="center right", fontsize=8)
    axes[0].set_ylabel("susceptibility χ (dimensionless)")
    fig.suptitle("Finding the real tipping point on the follower graph", y=1.03)
    plt.tight_layout(); save_fig(fig, 3, "susceptibility-sweep")


# ------------------------------------------------------------------ helpers for the ensembles
def calibrated(runs, signal, detector, agreement):
    cal = np.array([r["seed"] < 50 for r in runs])
    sc = ra.score_runs(runs, signal, agreement)[detector]
    thr = ev.calibrate_threshold([np.nanmax(np.nan_to_num(x["score_ctrl"], nan=-np.inf)) for x, c in zip(sc, cal) if c])
    return sc, thr, cal


def pick_demo_gradual(runs, t_c):
    """Typical detected run: among test seeds whose beta-decline CUSUM alarm falls in [t_c-60, t_c),
    the one whose lead is closest to the median lead (ties: lowest seed)."""
    sc, thr, cal = calibrated(runs, "curv_beta_decline", "cusum", "primary")
    cand = []
    for r, x, c in zip(runs, sc, cal):
        if c:
            continue
        a = det.first_alarm(x["ts"], x["score_ramp"], thr)
        if a is not None and t_c - 60 <= a < t_c:
            cand.append((r["seed"], t_c - a))
    med = float(np.median([l for _, l in cand]))
    seed = min(cand, key=lambda z: (abs(z[1] - med), z[0]))[0]
    return seed, thr, med, len(cand)


def demo_figure(delta, n, name):
    cfg, runs = ra.load_ensemble(R1 / f"delta{delta}")
    t_c, T = cfg["t_c"], cfg["T"]
    if delta < 1:
        seed, thr, med, ncand = pick_demo_gradual(runs, t_c)
        sig, detname, agr = "curv_beta_decline", "cusum", "primary"
        note("demo_gradual_seed", seed, "results/phase2_rung1/delta0.5 + tab08 threshold rule")
        note("demo_gradual_median_lead_detected", med, "test seeds with an alarm in [t_c-60, t_c)")
        note("demo_gradual_n_detected", ncand, "test seeds with an alarm in [t_c-60, t_c)")
    else:
        test = [r for r in runs if r["seed"] >= 50 and r["tau_obs_ramp"] is not None]
        medt = np.median([r["tau_obs_ramp"] for r in test])
        seed = min(test, key=lambda r: (abs(r["tau_obs_ramp"] - medt), r["seed"]))["seed"]
        sig, detname, agr = "ews_var", "zscore", "primary"
        _, thr, _ = calibrated(runs, sig, detname, agr)
        note("demo_abrupt_seed", seed, "results/phase2_rung1/delta2.0, test seed with tau_obs closest to the median")
    r = next(x for x in runs if x["seed"] == seed)
    d = np.load(R1 / f"delta{delta}" / f"seed{seed:03d}.npz")
    sc = det.scores_for(ra.indicator_series(r, "ramp", sig, agr), sd_floor=ra.SIGNALS[sig][4])[detname]
    scc = det.scores_for(ra.indicator_series(r, "ctrl", sig, agr), sd_floor=ra.SIGNALS[sig][4])[detname]
    alarm = det.first_alarm(r["ts"], sc, thr); alarm_c = det.first_alarm(r["ts"], scc, thr)
    tobs = r["tau_obs_ramp"]
    tag = "gradual" if delta < 1 else "abrupt"
    note(f"demo_{tag}_alarm_day", alarm, f"{sig}/{detname} at the calibrated 10% threshold")
    note(f"demo_{tag}_tau_obs", tobs, "per-seed archive")
    note(f"demo_{tag}_lead_tc", None if alarm is None else t_c - alarm, "t_c - alarm")
    note(f"demo_{tag}_lead_tauobs", None if alarm is None else tobs - alarm, "tau_obs - alarm")
    note(f"demo_{tag}_control_alarm", alarm_c, "same detector on the control run of the same seed")
    days = np.arange(T)
    var_r, var_c = ews.rolling_variance(r["M_ramp"], 30), ews.rolling_variance(r["M_ctrl"], 30)
    if delta < 1:
        rows = [("bridge share\n$\\beta^-$", r["ramp_primary"]["beta"], r["ctrl_primary"]["beta"]),
                ("mean curvature\n$\\bar\\kappa$", r["ramp_primary"]["kall"], r["ctrl_primary"]["kall"]),
                ("links in the\nagreement map", r["ramp_primary"]["nedge"], r["ctrl_primary"]["nedge"])]
    else:
        rows = [("links, active\nagreement only", r["ramp_active"]["nedge"], r["ctrl_active"]["nedge"]),
                ("links, standard\nagreement", r["ramp_primary"]["nedge"], r["ctrl_primary"]["nedge"])]
    nrow = 3 + len(rows)
    fig, axes = plt.subplots(nrow, 2, figsize=(7.0, 1.55 * nrow + 0.8), sharex=True)
    cmap = ListedColormap([RED, "#ecf0f1", BLUE])
    for c, cond in enumerate(("ramp", "ctrl")):
        st = d[f"stances_{cond}"]
        ax = axes[0, c]; ax.imshow(st.T, aspect="auto", cmap=cmap, vmin=-1, vmax=1, interpolation="nearest", extent=[0, T, 66, 0]); ax.grid(False)
        ax.set_title("ramp run (tips)" if cond == "ramp" else "control run (never tips)", fontsize=12)
        ax = axes[1, c]; ax.plot(days, r[f"M_{cond}"], color="k", lw=0.9); ax.set_ylim(-1.15, 1.15)
        ax.axhline(0.5, color=GREY, ls=":", lw=1); ax.axhline(-0.5, color=GREY, ls=":", lw=1)
        for k, (lab, yr, yc) in enumerate(rows):
            ax = axes[2 + k, c]; y = yr if cond == "ramp" else yc
            ax.plot(r["ts"], y, "o-", ms=2, lw=1.1, color=BLUE)
            lo, hi = min(np.min(yr), np.min(yc)), max(np.max(yr), np.max(yc)); ax.set_ylim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.3 * (hi - lo + 1e-9))
        ax = axes[nrow - 1, c]; v = var_r if cond == "ramp" else var_c
        ax.plot(days, v, color=ORANGE, lw=1.2); top = np.nanmax(np.r_[var_r, var_c]); ax.set_ylim(0, top * 1.3)
        ax.set_xlabel("day $t$")
    axes[0, 0].set_ylabel("user"); axes[1, 0].set_ylabel("mean stance\n$M(t)$")
    for k, (lab, _, _) in enumerate(rows):
        axes[2 + k, 0].set_ylabel(lab)
    axes[nrow - 1, 0].set_ylabel("variance of $M$\n(30-day)")
    for i in range(1, nrow):
        ax = axes[i, 0]
        ax.axvline(t_c, color=RED, ls="--", lw=1.3); ax.axvline(tobs, color=PURPLE, ls="-.", lw=1.3)
        if alarm is not None:
            ax.axvline(alarm, color=GREEN, ls="-", lw=1.5)
        if alarm_c is not None:
            axes[i, 1].axvline(alarm_c, color=GREEN, ls="-", lw=1.5)
    for c in (0, 1):
        axes[0, c].axvline(t_c, color="k", ls="--", lw=1.0)
    handles = [Line2D([], [], color=RED, ls="--", label=f"answer key $t_c$ = {t_c:.0f}"),
               Line2D([], [], color=PURPLE, ls="-.", label=f"observed flip $\\tau_{{obs}}$ = {tobs}"),
               Line2D([], [], color=GREEN, ls="-", label=("alarm, day " + str(alarm)) if alarm is not None else "alarm: none on this run"),
               Line2D([], [], marker="s", ls="", color=BLUE, label="for"), Line2D([], [], marker="s", ls="", color="#bdc3c7", label="silent"),
               Line2D([], [], marker="s", ls="", color=RED, label="against")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.045))
    what = "bridge-share CUSUM" if delta < 1 else "variance z-score"
    fig.suptitle(f"One {tag} crowd (Δ = {delta}, seed {seed}): ramp and control; alarm = {what}", y=0.995, fontsize=12)
    plt.tight_layout(rect=(0, 0.02, 1, 0.985)); save_fig(fig, n, name)
    return seed, alarm, runs, cfg


# ------------------------------------------------------------------ ROC curves
ROC_ROWS = [("curv_beta_decline", "cusum", "curvature: bridge share falls", RED, "-"),
            ("curv_kall", "cusum", "curvature: mean κ rises", RED, "--"),
            ("graph_nedge", "cusum", "graph: number of links", GREY, "-"),
            ("ews_absM", "cusum", "classic: |M| itself", BLUE, "-"),
            ("ews_var", "zscore", "classic: variance of M", BLUE, "--"),
            ("ews_ac1", "zscore", "classic: autocorrelation", BLUE, ":")]


def roc_points(pos, neg):
    pos = np.nan_to_num(np.asarray(pos, float), nan=-np.inf); neg = np.nan_to_num(np.asarray(neg, float), nan=-np.inf)
    thr = np.r_[np.inf, np.sort(np.unique(np.r_[pos, neg]))[::-1], -np.inf]
    tpr = [(pos >= t).mean() for t in thr]; fpr = [(neg >= t).mean() for t in thr]
    return np.array(fpr), np.array(tpr)


def fig_roc(ens):
    t8 = tab("phase2_rung1", "tab08_*.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 5.0)); checks = []
    for ax, (delta, ref, agr, ttl) in zip(axes, [(0.5, "tc", "primary", "(a) gradual crowd, Δ = 0.5"), (2.0, "tau_obs", "active", "(b) abrupt crowd, Δ = 2.0")]):
        cfg, runs = ens[delta]; t_c, T = cfg["t_c"], cfg["T"]
        for sig, dname, lab, col, ls in ROC_ROWS:
            a = agr if not sig.startswith("ews") else "primary"
            sc = ra.score_runs(runs, sig, a)[dname]
            pos, neg = [], []
            for r, x in zip(runs, sc):
                if r["seed"] < 50:
                    continue
                rf = t_c if ref == "tc" or r["tau_obs_ramp"] is None else r["tau_obs_ramp"]
                pos.append(ev.window_max(x["ts"], x["score_ramp"], rf - 60, rf)); neg.append(ev.window_max(x["ts"], x["score_ctrl"], T - 60, T))
            au = ev.auroc(pos, neg)
            row = t8[(t8.delta == delta) & (t8.positives_ref == ref) & (t8.signal == sig) & (t8.detector == dname)]
            row = row[(row.agreement == a) | row.agreement.isna()] if sig.startswith("ews") else row[row.agreement == a]
            saved = float(row.auroc_hard.iloc[0])
            assert abs(au - saved) < 1e-9, (delta, sig, dname, au, saved)
            checks.append(dict(delta=delta, positives_ref=ref, signal=sig, detector=dname, auroc_replot=au, auroc_tab08=saved))
            f, t = roc_points(pos, neg)
            ax.plot(f, t, color=col, ls=ls, lw=1.8, label=f"{lab} ({au:.2f})")
        ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls=":")
        ax.set_xlabel("false-alarm rate (safe crowds flagged)"); ax.set_title(ttl, fontsize=12)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8, title="alarm (area under the curve)", title_fontsize=8, frameon=False)
    axes[0].set_ylabel("recall (tipping crowds flagged)")
    fig.suptitle("ROC curves on the 50 held-out test crowds per group", y=1.02)
    plt.tight_layout(); save_fig(fig, 6, "roc-curves-gradual-and-abrupt")
    save_tab(pd.DataFrame(checks), 3, "roc-auroc-check-against-tab08")


# ------------------------------------------------------------------ lead distributions
def fig_leads(ens):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.9), sharey=True); rows = []
    specs = [(0.5, "primary", "tc", "(a) gradual: before $t_c$"), (0.5, "primary", "tau", "(b) gradual: before $\\tau_{obs}$"),
             (2.0, "active", "tau", "(c) abrupt: before $\\tau_{obs}$")]
    sigs = [("curv_beta_decline", "cusum", "β⁻", RED), ("curv_kall", "cusum", "κ̄", RED), ("graph_nedge", "cusum", "links", GREY),
            ("ews_absM", "cusum", "|M|", BLUE), ("ews_var", "zscore", "var", BLUE)]
    for ax, (delta, agr, ref, ttl) in zip(axes, specs):
        cfg, runs = ens[delta]; t_c = cfg["t_c"]; data, labels, cols = [], [], []
        for sig, dname, lab, col in sigs:
            a = agr if not sig.startswith("ews") else "primary"
            sc, thr, cal = calibrated(runs, sig, dname, a); leads = []
            for r, x, c in zip(runs, sc, cal):
                if c:
                    continue
                al = det.first_alarm(x["ts"], x["score_ramp"], thr)
                rf = t_c if ref == "tc" else r["tau_obs_ramp"]
                if al is not None and rf is not None and al < rf:
                    leads.append(rf - al)
            rows.append(dict(delta=delta, reference=ref, signal=sig, detector=dname, n_alarms_before_reference=len(leads), n_test=int((~cal).sum()),
                             lead_median=float(np.median(leads)) if leads else np.nan,
                             lead_q1=float(np.percentile(leads, 25)) if leads else np.nan, lead_q3=float(np.percentile(leads, 75)) if leads else np.nan))
            data.append(leads if leads else [np.nan]); labels.append(f"{lab}\n{len(leads)}/50"); cols.append(col)
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=8)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col); patch.set_alpha(0.55)
        ax.axhline(0, color="k", lw=0.8, ls=":"); ax.set_title(ttl, fontsize=11)
    axes[0].set_ylabel("days of warning")
    fig.suptitle("How early the alarms ring (test crowds; label: alarms out of 50)", y=1.02)
    plt.tight_layout(); save_fig(fig, 7, "lead-time-distributions")
    save_tab(pd.DataFrame(rows), 4, "lead-times-at-ten-percent-false-alarms")


# ------------------------------------------------------------------ graph snapshots
def fig_snapshots(seed, alarm, cfg):
    d = np.load(R1 / "delta0.5" / f"seed{seed:03d}.npz"); st = d["stances_ramp"]
    A = np.load(R1 / "sweeps" / "er_graph.npy"); pos = nx.spring_layout(nx.from_numpy_array(A), seed=3)
    days = [60, int(alarm), 240]; names = ["calm", "alarm day", "after the flip"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9)); rows = []
    for ax, t, nm in zip(axes, days, names):
        W = pl.agreement_graph(st[t - 20:t], w0=0.5); edges, kap, _, _ = pl.snapshot_curvature(W)
        G = nx.from_numpy_array(W); kd = {tuple(e): k for e, k in zip(map(tuple, edges), kap)}
        ecol = [BLUE if kd.get(tuple(sorted(e)), 0) > 0.1 else RED if kd.get(tuple(sorted(e)), 0) < -0.1 else "#bdc3c7" for e in G.edges()]
        ncol = [BLUE if s > 0 else RED if s < 0 else "#ecf0f1" for s in st[t - 1]]
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=ecol, width=0.5, alpha=0.7)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=22, node_color=ncol, edgecolors="#555555", linewidths=0.4)
        n = len(kap); bneg = float((kap < -0.1).mean()) if n else 0.0; kall = float(kap.mean()) if n else 0.0
        ax.set_title(f"day {t} ({nm})", fontsize=11); ax.axis("off")
        ax.text(0.5, -0.04, f"{n} links · β⁻ = {bneg:.2f} · κ̄ = {kall:+.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=9)
        rows.append(dict(seed=seed, day=t, moment=nm, n_edges=n, beta_minus=bneg, kappa_mean=kall, mean_stance=float(st[t - 1].mean())))
    handles = [Line2D([], [], color=BLUE, lw=2, label="link inside a clique (κ > 0.1)"), Line2D([], [], color=RED, lw=2, label="bridge link (κ < −0.1)"),
               Line2D([], [], color="#bdc3c7", lw=2, label="neither")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"The who-agrees-with-whom map of one gradual crowd (seed {seed}, ramp run)", y=1.03)
    plt.tight_layout(); save_fig(fig, 8, "agreement-graph-snapshots")
    save_tab(pd.DataFrame(rows), 5, "graph-snapshot-stats")


# ------------------------------------------------------------------ ensemble indicators (gradual)
def fig_ensemble(ens):
    cfg, runs = ens[0.5]; es = ra.ensemble_mean_series(runs, "primary")
    panels = [("curv_kall", "mean curvature $\\bar\\kappa$"), ("curv_beta_decline", "bridge share $\\beta^-$"),
              ("graph_nedge", "links in the map"), ("ews_var", "variance of $M$")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True); axes = axes.ravel()
    for ax, (sig, lab) in zip(axes, panels):
        for cond, col, nm in (("ramp", RED, "ramp crowds"), ("ctrl", BLUE, "control crowds")):
            g = es[(es.condition == cond) & (es.signal == sig)]
            ax.plot(g.snapshot_day, g["mean"], color=col, lw=2, label=nm); ax.fill_between(g.snapshot_day, g.q1, g.q3, color=col, alpha=0.18)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.25 * (hi - lo))
        vline(ax, 150, "$t_c$ = 150", "k", y=0.97); vline(ax, 90, "$t_c$ − 60", GREY, y=0.97, ls=":", ha="right")
        ax.set_ylabel(lab)
    for ax in axes[2:]:
        ax.set_xlabel("day $t$")
    axes[0].legend(loc="center left", fontsize=9)
    fig.suptitle("Gradual crowd, 100 seeds: what moves before the tipping day (line: mean; band: middle half)", y=1.0, fontsize=11)
    plt.tight_layout(); save_fig(fig, 9, "ensemble-indicators-gradual")


# ------------------------------------------------------------------ Rung 2
def fig_rung2():
    t10 = tab("phase2_rung2", "tab10_*.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    true = t10[t10.pipeline == "true"].iloc[0]; lo_t, hi_t = map(float, true.ci.strip("[]").split(","))
    ax = axes[0]; ax.axhspan(lo_t, hi_t, color=RED, alpha=0.10); ax.axhline(true.auroc_hard, color=RED, lw=2, label="true stances")
    series = (("text", ORANGE, "o", "text, as read"), ("debiased", GREEN, "s", "text, corrected"), ("synthetic", GREY, "^", "independent noise"))
    for p, col, mk, nm in series:
        g = t10[t10.pipeline == p].sort_values("accuracy")
        lo = np.array([float(c.strip("[]").split(",")[0]) for c in g.ci]); hi = np.array([float(c.strip("[]").split(",")[1]) for c in g.ci])
        ax.errorbar(g.accuracy, g.auroc_hard, yerr=[g.auroc_hard - lo, hi - g.auroc_hard], fmt=mk + "-", color=col, ms=6, lw=1.6, capsize=3, label=nm)
    ax.axhline(0.5, color="k", ls=":", lw=1); ax.text(0.80, 0.515, "coin flip", fontsize=9)
    ax.set_ylim(0.2, 1.12); ax.set_xlim(0.57, 0.95); ax.set_xlabel("reader accuracy"); ax.set_ylabel("AUROC (test crowds)")
    ax.set_title("(a) ranking quality", fontsize=11); ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    ax = axes[1]; ax.axhline(true.detection_rate_window, color=RED, lw=2)
    for p, col, mk, nm in series:
        g = t10[t10.pipeline == p].sort_values("accuracy")
        ax.plot(g.accuracy, g.detection_rate_window, mk + "-", color=col, ms=6, lw=1.6)
    for D, a in t10[t10.pipeline == "text"][["difficulty", "accuracy"]].values:
        ax.text(a, 0.57, D, ha="center", fontsize=9, bbox=BOX)
    ax.set_ylim(-0.03, 0.62); ax.set_xlim(0.57, 0.95); ax.set_xlabel("reader accuracy"); ax.set_ylabel("share caught before $t_c$")
    ax.set_title("(b) alarms at 10 % false alarms", fontsize=11)
    fig.suptitle("Rung 2: what reading stances from text costs the alarm", y=1.02)
    plt.tight_layout(); save_fig(fig, 10, "rung2-auroc-and-detection-vs-reader-accuracy")

    cm = tab("phase2_rung2", "tab01_*.csv"); acc = tab("phase2_rung2", "tab02_*.csv").set_index("style").accuracy
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    for ax, style in zip(axes, ("plain", "hedged", "sarcastic")):
        C = cm[cm["style"] == style][["read_minus", "read_neutral", "read_plus"]].to_numpy()
        ax.imshow(C, vmin=0, vmax=1, cmap="Blues"); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="white" if C[i, j] > 0.6 else "black", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(["against", "silent", "for"], fontsize=9); ax.set_yticks(range(3))
        ax.set_yticklabels(["against", "silent", "for"] if style == "plain" else ["", "", ""], fontsize=9)
        ax.set_title(f"{style}: {acc[style]:.2f} correct", fontsize=11); ax.set_xlabel("read as")
    axes[0].set_ylabel("true stance")
    fig.suptitle("How the reader misreads each writing style (rows sum to 1)", y=1.04)
    plt.tight_layout(); save_fig(fig, 11, "rung2-confusion-by-style")


# ------------------------------------------------------------------ Rung 3
def fig_rung3():
    c2 = tab("phase2_rung3", "tab02_*.csv"); f1 = tab("phase2_rung3", "tab01_*.csv")
    cols = {"L0": BLUE, "L1": GREY, "L2": ORANGE, "L3": RED}
    names = {"L0": "L0 independent", "L1": "L1 no line", "L2": "L2 mild", "L3": "L3 strong"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7)); mm = np.linspace(-0.85, 0.85, 200); ks = np.array([-1, 0, 1])
    for r in f1.itertuples():
        c = c2[c2.level == r.level]
        axes[0].plot(c.m, c.P_plus - c.P_minus, "o", color=cols[r.level], ms=4)
        axes[0].plot(mm, ss.stance_probs(r.h + r.J * mm, r.delta) @ ks, color=cols[r.level], lw=1.8, label=names[r.level])
        axes[1].plot(c.m, c.delta_cell, "o-", color=cols[r.level], ms=4, lw=1.3); axes[1].axhline(r.delta, color=cols[r.level], ls=":", lw=1)
    axes[0].plot(mm, mm, "k--", lw=1, label="copy the feed"); axes[0].axhline(0, color="k", lw=0.5); axes[0].axvline(0, color="k", lw=0.5)
    axes[0].set_xlabel("feed mean stance $m$"); axes[0].set_ylabel("mean answer $P_+ - P_-$"); axes[0].set_ylim(-1, 1.45)
    axes[0].set_title("(a) response to the feed", fontsize=11); axes[0].legend(loc="upper left", fontsize=7.5, ncol=2)
    axes[1].set_xlabel("feed mean stance $m$"); axes[1].set_ylabel("cost of taking a side, per cell")
    axes[1].set_title("(b) fit check: should be flat", fontsize=11)
    fig.suptitle("Rung 3 calibration: 6,400 probes of the LLM agents (points) and the fitted rule (lines)", y=1.02, fontsize=11)
    plt.tight_layout(); save_fig(fig, 12, "rung3-response-curves-and-fit-check")

    sched = json.loads((R3 / "schedule.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True); seen = set()
    for f in sorted(glob.glob(str(R3 / "runs" / "*.done"))):
        tag = Path(f).stem; d = np.load(R3 / "runs" / f"{tag}.npz"); cond = tag.split("_")[0]; col = RED if cond == "ramp" else BLUE
        M = d["stances"].mean(1); first = cond not in seen; seen.add(cond)
        nm = "ramp runs" if cond == "ramp" else "control runs"
        axes[0].plot(d["p_t"], color=col, lw=2, label=nm if first else None); axes[1].plot(M, color=col, lw=1.0, alpha=0.85, label=nm if first else None)
    axes[0].set_ylim(0, 1.35); axes[0].axhline(1.0, color="k", lw=0.6, ls=":")
    axes[0].text(148, 1.08, f"needed to tip: $p^*$ = {sched['p_star']:.2f} (above 1: impossible)", fontsize=9, ha="right", bbox=BOX)
    axes[0].set_ylabel("share of conformist\nagent-days $p(t)$"); axes[0].legend(loc="lower right", fontsize=9)
    axes[1].axhline(0.5, color=GREY, ls=":", lw=1); axes[1].set_ylim(-1.1, 1.3); axes[1].text(148, 0.38, "flip threshold 0.5", fontsize=9, ha="right", bbox=BOX)
    axes[1].set_ylabel("declared mean\nstance $M(t)$"); axes[1].set_xlabel("day $t$"); axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Rung 3 main runs: every LLM crowd is already 'for' in the first week", y=1.0, fontsize=12)
    plt.tight_layout(); save_fig(fig, 13, "rung3-main-runs")


# ------------------------------------------------------------------ the toy
TOY = np.array([[+1, -1, 0, +1, -1], [0, +1, -1, +1, 0], [-1, 0, +1, -1, +1], [+1, -1, 0, 0, +1], [+1, +1, 0, -1, -1], [+1, +1, +1, -1, -1],
                [+1, +1, +1, -1, 0], [+1, +1, +1, -1, -1], [+1, +1, +1, -1, -1], [+1, +1, +1, -1, -1], [+1, +1, +1, +1, -1], [+1, +1, +1, +1, +1]])
FOLLOWS = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}
H = np.array([0.1, 0.0, -0.1, 0.0, 0.1]); TOY_DELTA = 0.5


def toy_tables():
    names = "ABCDE"; J = lambda day: 0.5 + 2.5 * (day - 1) / 11
    cases = []
    for user, day in ((0, 2), (3, 6), (3, 11), (4, 12)):
        m = float(np.mean([TOY[day - 2, j] for j in FOLLOWS[user]])); Jd = J(day)
        scores = [(H[user] + Jd * m) * k - TOY_DELTA * k * k for k in (-1, 0, 1)]; w = np.exp(scores); p = w / w.sum()
        cases.append(dict(user=names[user], day=day, J=Jd, h=H[user], feed_m=m, score_minus=scores[0], score_zero=scores[1], score_plus=scores[2],
                          weight_minus=w[0], weight_zero=w[1], weight_plus=w[2], weight_sum=w.sum(), P_minus=p[0], P_zero=p[1], P_plus=p[2],
                          sampled=int(TOY[day - 1, user])))
    save_tab(pd.DataFrame(cases), 1, "toy-worked-probabilities")
    M = TOY.mean(1); ts, S = pl.curvature_series(TOY, tw=4, dt=1, w0=0.5)
    kplus = {int(t): v for t, v in zip(ts, S["kplus"])}; nedge = {int(t): v for t, v in zip(ts, S["nedge"])}
    rows, acc = [], 0.0
    for day in range(1, 13):
        var4 = float(np.var(M[day - 4:day])) if day >= 4 else np.nan
        kp = kplus.get(day, np.nan)
        if day >= 4:
            acc = max(0.0, acc + kp - 0.0 - 0.1)
        rows.append(dict(day=day, J=J(day), A=TOY[day - 1, 0], B=TOY[day - 1, 1], C=TOY[day - 1, 2], D=TOY[day - 1, 3], E=TOY[day - 1, 4], M=M[day - 1],
                         variance_window4=var4, edges_in_components_of_3plus=nedge.get(day, np.nan), kappa_plus_mean=kp, cusum_k0p1=acc if day >= 4 else np.nan))
    t = pd.DataFrame(rows); save_tab(t, 2, "toy-day-by-day")
    W = pl.agreement_graph(TOY[4:8], w0=0.5); edges, kap, _, _ = pl.snapshot_curvature(W)
    for (i, j), k in zip(edges, kap):
        note(f"toy_day8_kappa_{names[i]}{names[j]}", round(float(k), 4), "pipeline.snapshot_curvature on the toy window days 5-8")
    note("toy_day8_weight_DE", float(W[3, 4]), "agreement_graph (isolated pair: excluded from curvature statistics, kappa = 1 by Lemma)")
    note("toy_alarm_day", int(t[t.cusum_k0p1 > 1.0].day.min()), "CUSUM with slack 0.1, level 1.0, baseline 0")
    note("toy_tc_day", 1 + (ss.jc_mean_field(TOY_DELTA) - 0.5) * 11 / 2.5, "J(t) = J_c^MF")
    note("toy_tau_obs_day", int(t[t.M.abs() > 0.5].day.min()), "first day |M| > 0.5")


# ------------------------------------------------------------------ example comments, one per style and stance
def comment_examples():
    """First comment (by event, then variant) in each style x stance cell of the main bank that is plain ASCII
    and at most 200 characters, with the classifier's reading. A fixed rule, so nothing is hand-picked."""
    from herding_ricci.phase2 import text_channel as tc
    bank = pd.read_parquet(ROOT / "results" / "phase2_rung2" / "bank_main_read.parquet").sort_values(["style", "stance", "event", "variant"])
    rows = []
    for style in tc.STYLES:
        for stance in (1, 0, -1):
            g = bank[(bank["style"] == style) & (bank["stance"] == stance)]
            ok = g[g["text"].map(lambda t: t.isascii() and len(t) <= 200 and "\n" not in t)]
            r = ok.iloc[0]
            rows.append(dict(style=style, true_stance=int(r.stance), read_stance=int(r.read_stance), read_correctly=bool(r.read_stance == r.stance),
                             event=int(r.event), variant=int(r.variant), event_headline=tc.EVENTS[int(r.event)], text=r.text))
    save_tab(pd.DataFrame(rows), 7, "example-comments-one-per-style-and-stance")



def main():
    toy_tables(); comment_examples(); fig_choice_rule(); fig_tipping(); fig_sweep()
    seed, alarm, runs05, cfg05 = demo_figure(0.5, 4, "demo-gradual-ramp-and-control")
    _, _, runs20, cfg20 = demo_figure(2.0, 5, "demo-abrupt-ramp-and-control")
    ens = {0.5: (cfg05, runs05), 2.0: (cfg20, runs20)}
    fig_roc(ens); fig_leads(ens); fig_snapshots(seed, alarm, cfg05); fig_ensemble(ens); fig_rung2(); fig_rung3()
    save_tab(pd.DataFrame(DERIVED), 6, "derived-numbers")
    (TAB / f"summary_{PHASE}_{STAMP}.txt").write_text(
        "Phase 2 report figures: page-width re-plots of the 2026-09-27 run, no simulation.\n" + f"run stamp: {STAMP}\n" +
        "\n".join(f"  {r['key']:<40} {r['value']}   [{r['source']}]" for r in DERIVED) + "\n")
    print("stamp", STAMP)


if __name__ == "__main__":
    main()
