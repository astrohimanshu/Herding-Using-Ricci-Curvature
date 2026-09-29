"""Part 2 figures and tables (plan §6), drawn from phase2/results/part2/ and the reused comment bank."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, ROOT, C_CURV, C_ALARM, C_TIP, C_BASE, C_CTRL, C_POS, C_NEG, ACTION_COLORS  # noqa: E402
import p2_eval  # noqa: E402
from p1_figures import _draw_curvature_graph, fig05_toy_walkthrough, fig01_pipelines_overview, toy_numbers_table  # noqa: E402,F401
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import social_sim as ss  # noqa: E402
from herding_ricci.phase2 import rung1_analysis as r1  # noqa: E402
from herding_ricci.phase2 import detectors as det  # noqa: E402
from herding_ricci.phase2 import ews  # noqa: E402
from herding_ricci.phase2 import text_channel as tc  # noqa: E402

P2 = RES / "part2"
BANK = ROOT / "results" / "phase2_rung2"
T_C, T = 150, 300
CMAP_STANCE = ListedColormap([ACTION_COLORS["sell"], ACTION_COLORS["hold"], ACTION_COLORS["buy"]])
NICE = {"curv_mass": "m+ positive-curvature mass", "curv_kall": "mean curvature (all edges)",
        "curv_beta_decline": "bridge fraction decline", "curv_kplus": "strict mean kappa+",
        "graph_nedge": "edge count (density)", "ews_var": "rolling variance of M (CSD)",
        "ews_ac1": "lag-1 autocorrelation of M (CSD)", "ews_absM": "7-day |M| (order parameter itself)"}
FAMILY_COLOR = {"GeomHerd": C_CURV, "graph": "#333333", "baseline": C_BASE}
CURV_STYLES = {"curv_mass": "-", "curv_kall": "--", "curv_beta_decline": "-.", "curv_kplus": ":"}


# ------------------------------------------------------------------ data
def load_delta(delta):
    cfg, runs = r1.load_ensemble(P2 / f"delta{delta}")
    ev = pd.read_csv(P2 / f"eval_delta{delta}.csv")
    roc = pd.read_csv(P2 / f"roc_delta{delta}.csv")
    leads = pd.read_csv(P2 / f"leads_delta{delta}.csv")
    tip = pd.read_csv(P2 / f"tipping_delta{delta}.csv").iloc[0]
    return dict(cfg=cfg, runs={r["seed"]: r for r in runs}, eval=ev, roc=roc, leads=leads, tip=tip, delta=delta)


def stances(delta, seed, cond="ramp"):
    return np.load(P2 / f"delta{delta}" / f"seed{seed:03d}.npz")[f"stances_{cond}"]


def demo_seeds():
    return json.loads((P2 / "demo_seeds.json").read_text())


def load_text():
    ev = pd.read_csv(P2 / "eval_text_d0.5.csv")
    acc = pd.read_csv(P2 / "text_accuracy_per_seed.csv")
    return dict(eval=ev, acc=acc)


def bank_df():
    return pd.read_parquet(BANK / "bank_main_read.parquet")


# ------------------------------------------------------------------ fig01 crowd model
def fig01_crowd_model(delta=0.5, J=None, h=0.0):
    J = J or ss.jc_mean_field(delta)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    G = nx.star_graph(6)
    pos = nx.spring_layout(G, seed=3)
    st = [0, 1, 1, -1, 0, 1, 1]
    cols = [ACTION_COLORS["buy"] if s > 0 else (ACTION_COLORS["sell"] if s < 0 else ACTION_COLORS["hold"]) for s in st]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=cols, node_size=700, edgecolors="#333333")
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle="-|>", edgelist=[(j, 0) for j in range(1, 7)], width=1.4)
    nx.draw_networkx_labels(G, pos, {0: "you", **{j: f"{j}" for j in range(1, 7)}}, ax=ax, font_size=11)
    m = np.mean(st[1:])
    ax.set_title(f"one person and the six accounts they follow\nfeed mean $m_i$ = (4 for, 1 against, 1 silent)/6 = {m:+.2f}")
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ACTION_COLORS["buy"], label="for (+1)"),
                       Line2D([], [], marker="o", ls="", color=ACTION_COLORS["hold"], label="silent (0)"),
                       Line2D([], [], marker="o", ls="", color=ACTION_COLORS["sell"], label="against (-1)")],
              loc="lower left", framealpha=0.95)
    ax = axes[1]
    ms = [-0.5, 0.0, 0.5]
    width = 0.25
    for k, (lab, col) in enumerate([("against", ACTION_COLORS["sell"]), ("silent", ACTION_COLORS["hold"]), ("for", ACTION_COLORS["buy"])]):
        vals = [ss.stance_probs(h + J * m, delta)[k] for m in ms]
        ax.bar(np.arange(3) + (k - 1) * width, vals, width, color=col, edgecolor="#333333", label=f"P({lab})")
        for x, v in zip(np.arange(3) + (k - 1) * width, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_xticks(range(3), [f"feed mean m = {m:+.1f}" for m in ms])
    ax.set_ylabel("probability of tomorrow's stance"); ax.set_ylim(0, 0.9)
    ax.set_title(f"$P(s = k) \\propto \\exp(h k + J m k - \\Delta k^2)$ at $\\Delta$ = {delta}, $J$ = {J:.2f}, $h$ = 0")
    ax.legend(loc="upper left", framealpha=0.95)
    fig.suptitle("The crowd model: what you see in your feed tilts what you say tomorrow")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ fig02 tipping curve
def mf_branches(delta, ratios):
    Jmf = ss.jc_mean_field(delta)
    up, dn = [], []
    for r in ratios:
        J = r * Jmf
        m = 0.999
        for _ in range(5000):
            m = ss.mf_map(m, J, delta)
        up.append(abs(m))
        m = 1e-3
        for _ in range(5000):
            m = ss.mf_map(m, J, delta)
        dn.append(abs(m))
    return np.array(up), np.array(dn)


def fig02_tipping_curve():
    ratios = np.linspace(0.5, 1.5, 301)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, delta, name in zip(axes, (0.5, 2.0), ("gradual", "abrupt")):
        up, dn = mf_branches(delta, ratios)
        Jmf = ss.jc_mean_field(delta)
        ax.plot(ratios, dn, color=C_CURV, lw=2.4, label="start from a divided crowd (m near 0), raise J")
        ax.plot(ratios, up, color=C_TIP, lw=2.0, ls="--", label="start from a unanimous crowd (m near 1), lower J")
        ax.axvline(1.0, color=C_BASE, ls=":", lw=1.4)
        ax.text(1.04, 0.12, f"$J_c^{{MF}}$ = 1 + e$^\\Delta$/2 = {Jmf:.3f}", fontsize=11, bbox=dict(boxstyle="round", fc="white", ec=C_BASE))
        ax.set_xlabel("feed weight $J / J_c^{MF}$ (dimensionless)")
        ax.set_title(f"$\\Delta$ = {delta} ({name}): " + ("one smooth curve" if delta < np.log(4) else "a jump and a hysteresis loop"))
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel("majority size $|m|$ (mean stance, 0 = split, 1 = unanimous)")
    axes[0].legend(loc="upper left", framealpha=0.95, fontsize=11)
    fig.suptitle("Mean-field tipping curves: the crowd's majority as the feed weight rises")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ fig03 susceptibility
def fig03_susceptibility():
    jc = json.loads((P2 / "sweeps" / "jc_star.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rows = []
    for ax, delta in zip(axes, (0.5, 2.0)):
        df = pd.read_csv(P2 / "sweeps" / f"chi_er_delta{delta}.csv")
        g = df.groupby("J")["chi"]
        J = g.mean().index.values
        ax.fill_between(J, g.quantile(0.25).values, g.quantile(0.75).values, color=C_CURV, alpha=0.2, label="seed IQR (20 seeds)")
        ax.plot(J, g.mean().values, color=C_CURV, lw=2.2, marker="o", ms=4, label="mean susceptibility $\\chi$")
        js, jmf = jc[str(delta)]["J_c_star"], jc[str(delta)]["J_c_mf"]
        ax.axvline(js, color=C_TIP, ls="--", lw=1.8)
        ax.axvline(jmf, color=C_BASE, ls=":", lw=1.6)
        ymax = g.mean().max()
        ax.text(js, ymax * 1.06, f"$J_c^*$ = {js:.3f}\n(peak on the graph)", color=C_TIP, ha="center", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
        ax.text(jmf, ymax * 0.55, f"$J_c^{{MF}}$ = {jmf:.3f}", color=C_BASE, ha="center", fontsize=11, rotation=90,
                bbox=dict(boxstyle="round", fc="white", ec=C_BASE))
        ax.set_ylim(0, ymax * 1.35)
        ax.set_xlabel("constant feed weight $J$ (dimensionless)")
        ax.set_ylabel("susceptibility $\\chi = N(\\langle M^2\\rangle - \\langle|M|\\rangle^2)$")
        ax.set_title(f"$\\Delta$ = {delta}: $s_G = J_c^*/J_c^{{MF}}$ = {js/jmf:.3f}")
        ax.legend(loc="upper left", framealpha=0.95, fontsize=11)
        rows.append(dict(delta=delta, J_c_mf=jmf, J_c_star=js, s_G=js / jmf))
    fig.suptitle("Locating the real tipping point on the follower graph: the susceptibility peak")
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ demo ramp panels
def _signal_daily(M, key):
    if key == "var":
        return ews.rolling_variance(M, 30)
    return ews.rolling_ac1(M, 30)


def fig_demo_ramp(D, cond="ramp", seed=None, title=None):
    """4 panels: stance raster, M(t), best curvature signal with alarm, baselines."""
    ds = demo_seeds()[str(D["delta"])]
    seed = seed if seed is not None else ds["seed"]
    r = D["runs"][seed]
    sig, dname = ds.get("demo_signal", ds["best_signal"]), ds.get("demo_detector", ds["best_detector"])
    L = D["leads"][(D["leads"].signal == sig) & (D["leads"].detector == dname) & (D["leads"].seed == seed)].iloc[0]
    alarm = L.first_alarm_ramp if cond == "ramp" else L.first_alarm_ctrl
    alarm = None if (alarm is None or (isinstance(alarm, float) and np.isnan(alarm))) else int(alarm)
    tau = r[f"tau_obs_{cond}"]
    M = r[f"M_{cond}"]
    S = r[f"{cond}_primary"]
    col = r1.SIGNALS[sig][1]
    x = S[col]
    fig, axes = plt.subplots(4, 1, figsize=(12, 11.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1, 1, 1]})
    ax = axes[0]
    ax.imshow(stances(D["delta"], seed, cond).T, aspect="auto", cmap=CMAP_STANCE, vmin=-1, vmax=1,
              interpolation="nearest", extent=(0.5, T + 0.5, 65.5, -0.5))
    ax.set_ylabel("person $i$ (0 ... 65)"); ax.grid(False)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=ACTION_COLORS[k], label=l) for k, l in
                       (("buy", "for"), ("hold", "silent"), ("sell", "against"))], loc="upper right", ncol=3, framealpha=0.95)
    ax.set_title(title or f"$\\Delta$ = {D['delta']} {'ramp' if cond == 'ramp' else 'control'} seed {seed}: stances, majority, curvature alarm, baselines")
    ax = axes[1]
    ax.plot(np.arange(1, T + 1), M, color="#8e44ad", lw=1.6, label="mean stance $M(t)$")
    ax.axhline(0.5, color=C_TIP, ls=":", lw=1.2, label="|M| = 0.5 (observed-tip level)"); ax.axhline(-0.5, color=C_TIP, ls=":", lw=1.2)
    ax.set_ylabel("mean stance $M(t)$\n(-1 ... +1)"); ax.set_ylim(-1.1, 1.1); ax.legend(loc="upper left", framealpha=0.95)
    ax = axes[2]
    RAW = {"beta": ("bridge fraction $\\beta^-$ (share of edges with $\\kappa < -0.1$); the detector watches its decline", "$\\beta^-$ (dimensionless)"),
           "kall": ("mean curvature over all edges $\\bar\\kappa_{OR}$", "$\\bar\\kappa_{OR}$ (dimensionless)"),
           "mass": ("positive-curvature mass $m^+$", "$m^+$ (dimensionless)"),
           "kplus": ("strict mean $\\bar\\kappa^+$", "$\\bar\\kappa^+$ (dimensionless)"),
           "nedge": ("edge count", "edges")}
    ax.plot(r["ts"], x, color=C_CURV, lw=2, label=RAW[col][0])
    ax.set_ylabel(RAW[col][1])
    ax.legend(loc="lower left" if (alarm is not None and alarm > T_C) else "upper right", framealpha=0.95, fontsize=11)
    ax = axes[3]
    v = _signal_daily(M, "var"); a = _signal_daily(M, "ac1")
    ax.plot(np.arange(1, T + 1), a, color=C_BASE, lw=1.6, label="lag-1 autocorrelation of M (30-day window)")
    ax.set_ylabel("autocorrelation\n(dimensionless)", color=C_BASE)
    ax2 = ax.twinx(); ax2.plot(np.arange(1, T + 1), v, color="#999999", lw=1.6, ls="--", label="rolling variance of M (30-day window)")
    ax2.set_ylabel("variance\n(dimensionless)", color="#999999"); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.95)
    ax.set_xlabel("day $t$ (after the 200-day burn-in)")
    for a_ in axes:
        if cond == "ramp":
            a_.axvline(T_C, color=C_TIP, ls="--", lw=1.6)
        if tau is not None:
            a_.axvline(tau, color=C_TIP, ls=":", lw=1.6)
        if alarm is not None:
            a_.axvline(alarm, color=C_ALARM, ls="--", lw=1.6)
    ylim = axes[1].get_ylim()
    if cond == "ramp":
        axes[1].text(T_C + 3, 0.85, f"$t_c$ = {T_C}\n(schedule)", color=C_TIP, fontsize=11, bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
    if tau is not None:
        axes[1].text(tau + 3, -0.95, f"$\\tau_{{obs}}$ = {tau}", color=C_TIP, fontsize=11, bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
    if alarm is not None:
        axes[2].text(alarm + (3 if alarm < 60 else -3), np.nanmax(x) * 0.95 if np.nanmax(x) > 0 else 0.1, f"alarm day {alarm}\n({dname} on {sig})", color=C_ALARM,
                     ha="left" if alarm < 60 else "right", va="top", fontsize=11, bbox=dict(boxstyle="round", fc="white", ec=C_ALARM))
        if cond == "ramp" and alarm < T_C:
            axes[2].text((alarm + T_C) / 2, np.nanmin(x) + 0.05 * (np.nanmax(x) - np.nanmin(x) + 1e-9), f"lead = {T_C - alarm} d",
                         ha="center", fontsize=12, weight="bold", bbox=dict(boxstyle="round", fc="white", ec="#333333"))
    else:
        axes[2].text(10, np.nanmax(x) * 0.9 if np.nanmax(x) > 0 else 0.1, "no alarm in this run", color=C_ALARM, fontsize=11,
                     bbox=dict(boxstyle="round", fc="white", ec=C_ALARM))
    fig.tight_layout()
    return fig, dict(seed=seed, alarm=alarm, tau_obs=tau, signal=sig, detector=dname)


# ------------------------------------------------------------------ ROC
def roc_curve(pos, neg):
    pos = np.nan_to_num(np.asarray(pos, float), nan=-np.inf); neg = np.nan_to_num(np.asarray(neg, float), nan=-np.inf)
    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = [(pos >= t).mean() for t in thr]; fpr = [(neg >= t).mean() for t in thr]
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


def fig_roc(D, detector="cusum", pipeline_roc=None, title=None):
    roc = pipeline_roc if pipeline_roc is not None else D["roc"]
    ev = D["eval"]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ref = roc.positives_ref.iloc[0]
    order = ["curv_beta_decline", "curv_kall", "curv_mass", "curv_kplus", "graph_nedge", "ews_var", "ews_ac1", "ews_absM"]
    for sig in order:
        g = roc[(roc.signal == sig) & (roc.detector == detector)]
        if len(g) == 0:
            continue
        fpr, tpr = roc_curve(g.score_pos, g.score_neg_hard)
        row = ev[(ev.signal == sig) & (ev.detector == detector) & (ev.agreement.fillna("n/a").isin(["primary", "n/a"])) & (ev.positives_ref == ref)]
        au = row.auroc_hard.iloc[0] if len(row) else np.nan
        fam = "GeomHerd" if sig.startswith("curv") else ("graph" if sig.startswith("graph") else "baseline")
        ls = {**CURV_STYLES, "graph_nedge": "-", "ews_var": "-", "ews_ac1": "--", "ews_absM": ":"}[sig]
        ax.plot(fpr, tpr, color=FAMILY_COLOR[fam], ls=ls, lw=2.2 if fam == "GeomHerd" else 1.8, label=f"{NICE[sig]}  AUROC {au:.2f}")
    ax.plot([0, 1], [0, 1], color=C_CTRL, lw=1, ls="-")
    ax.set_xlabel("false-positive rate (control runs, last 60 days)"); ax.set_ylabel("true-positive rate (ramp runs, 60 days before the tipping reference)")
    ax.set_title(title or f"ROC, $\\Delta$ = {D['delta']}, {detector} detector, test seeds, reference = {ref}")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ lead distributions
def fig09_lead_distributions(D05, D20, detector="cusum"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    order = ["curv_beta_decline", "curv_kall", "curv_mass", "graph_nedge", "ews_var", "ews_ac1", "ews_absM"]
    for ax, D in zip(axes, (D05, D20)):
        L = D["leads"]
        data, labels, colors, ns = [], [], [], []
        for sig in order:
            g = L[(L.signal == sig) & (L.detector == detector)]
            v = g.lead_tc.dropna().values
            data.append(v if len(v) else np.array([np.nan])); labels.append(NICE[sig].replace(" (", "\n("))
            fam = "GeomHerd" if sig.startswith("curv") else ("graph" if sig.startswith("graph") else "baseline")
            colors.append(FAMILY_COLOR[fam]); ns.append(len(v))
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.35)
        for med in bp["medians"]:
            med.set_color("#111111")
        ax.set_xticks(range(1, len(order) + 1), labels, rotation=35, ha="right", fontsize=10)
        for k, n in enumerate(ns):
            ax.text(k + 1, 62, f"n={n}", ha="center", fontsize=10, color="#333333")
        ax.axhline(0, color=C_TIP, ls="--", lw=1.2)
        ax.set_ylim(-5, 70)
        ax.set_title(f"$\\Delta$ = {D['delta']} ({'gradual' if D['delta'] == 0.5 else 'abrupt'}), {detector}")
    axes[0].set_ylabel("lead before $t_c$ (days)")
    fig.suptitle("How early the alarm comes: lead time before the scheduled tipping day, test seeds (n = runs with an alarm before $t_c$ out of 50)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ text channel
def fig10_text_channel(D05, TX, detector="cusum"):
    ev_true = D05["eval"]; ev_text = TX["eval"]
    sigs = ["curv_beta_decline", "curv_kall", "curv_mass", "graph_nedge"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(sigs)); w = 0.36
    rows = []
    for k, (lab, ev_, col) in enumerate([("true stances", ev_true, C_CURV), ("classifier-read text", ev_text, "#7fb3e6")]):
        au, lo, hi, ld = [], [], [], []
        for s in sigs:
            r = ev_[(ev_.signal == s) & (ev_.detector == detector) & (ev_.agreement == "primary") & (ev_.positives_ref == "tc")].iloc[0]
            au.append(r.auroc_hard); lo.append(r.auroc_hard - r.auroc_hard_lo); hi.append(r.auroc_hard_hi - r.auroc_hard); ld.append(r.lead_tc_median)
            rows.append(dict(pipeline=lab, signal=s, detector=detector, auroc_hard=r.auroc_hard, auroc_lo=r.auroc_hard_lo,
                             auroc_hi=r.auroc_hard_hi, lead_tc_median=r.lead_tc_median, detection_rate_window=r.detection_rate_window,
                             fa_rate_test_controls=r.fa_rate_test_controls))
        axes[0].bar(x + (k - 0.5) * w, au, w, yerr=[lo, hi], capsize=4, color=col, edgecolor="#333333", label=lab)
        axes[1].bar(x + (k - 0.5) * w, ld, w, color=col, edgecolor="#333333", label=lab)
    axes[0].axhline(0.5, color=C_CTRL, ls="--", lw=1.2); axes[0].text(-0.45, 0.515, "chance", fontsize=10, color=C_BASE)
    axes[0].set_ylabel("hard AUROC (test seeds, 95 % bootstrap CI)"); axes[0].set_ylim(0, 1.05)
    axes[1].set_ylabel("median lead before $t_c$ (days)")
    SHORT = {"curv_beta_decline": "bridge fraction\ndecline", "curv_kall": "mean curvature\n(all edges)",
             "curv_mass": "m+ positive-\ncurvature mass", "graph_nedge": "edge count\n(density)"}
    for ax in axes:
        ax.set_xticks(x, [SHORT[s] for s in sigs], fontsize=11)
        ax.legend(loc="upper right", framealpha=0.95)
    axes[0].set_title("detection quality"); axes[1].set_title("how early")
    acc = TX["acc"]
    fig.suptitle(f"Frosted glass: GeomHerd on true stances vs on stances read back from LLM comments "
                 f"($\\Delta$ = 0.5, {detector}; reader accuracy {acc.accuracy_ramp.mean():.2f})")
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ graph snapshots (social)
def fig11_graph_snapshots(D, days=None):
    ds = demo_seeds()[str(D["delta"])]
    r = D["runs"][ds["seed"]]
    L = D["leads"][(D["leads"].signal == ds["best_signal"]) & (D["leads"].detector == ds["best_detector"]) & (D["leads"].seed == ds["seed"])].iloc[0]
    alarm = int(L.first_alarm_ramp) if np.isfinite(L.first_alarm_ramp) else T_C - 30
    tau = r["tau_obs_ramp"] or T_C + 30
    days = days or [60, alarm, min(T, tau + 20)]
    labels = ["calm", "forming (alarm)", "tipped"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    stats = []
    for ax, t, lab in zip(axes, days, labels):
        W = pl.agreement_graph(stances(D["delta"], ds["seed"])[t - 20:t])
        edges, kap = _draw_curvature_graph(ax, W, f"{lab}: day {t}")
        stats.append(dict(snapshot=lab, day=t, n_edges=len(kap), n_positive=int((kap > 0.1).sum()), n_negative=int((kap < -0.1).sum()),
                          mean_kappa=float(kap.mean()) if len(kap) else np.nan))
    h = [Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.95), lw=3, label="positive curvature (clique)"),
         Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.05), lw=3, label="negative curvature (bridge)"),
         Line2D([], [], marker="o", ls="", color="#34495e", label="person")]
    axes[0].legend(handles=h, loc="lower left", framealpha=0.95)
    fig.suptitle(f"Agreement graph of the gradual ramp (seed {ds['seed']}) at three moments, edges coloured by curvature")
    fig.tight_layout()
    return fig, pd.DataFrame(stats)


# ------------------------------------------------------------------ tables
def scorecard(ev, ref, agreement="primary"):
    d = ev[(ev.positives_ref == ref) & (ev.agreement.fillna("n/a").isin([agreement, "n/a"]))]
    rows = []
    for _, r in d.iterrows():
        rows.append({"family": r.family, "signal": NICE.get(r.signal, r.signal), "detector": r.detector,
                     "recall (alarm in 60 d before ref)": round(r.detection_rate_window, 2),
                     "false-alarm rate (test controls)": round(r.fa_rate_test_controls, 2),
                     "AUROC hard [95% CI]": f"{r.auroc_hard:.2f} [{r.auroc_hard_lo:.2f}, {r.auroc_hard_hi:.2f}]",
                     "median lead vs t_c [IQR], d": (f"{r.lead_tc_median:.0f} [{r.lead_tc_q1:.0f}, {r.lead_tc_q3:.0f}]" if np.isfinite(r.lead_tc_median) else "n/a"),
                     "median lead vs tau_obs [IQR], d": (f"{r.lead_tauobs_median:.0f} [{r.lead_tauobs_q1:.0f}, {r.lead_tauobs_q3:.0f}]" if np.isfinite(r.lead_tauobs_median) else "n/a")})
    return pd.DataFrame(rows)


def load_text_runs():
    td = P2 / "text_d0.5"
    out = {}
    for f in sorted(td.glob("seed*.npz")):
        d = np.load(f); out[int(d["seed"])] = {k: d[k] for k in d.files}
    return out


def comment_feed_table(D05, text_runs, bank, days=(20, 100, 140, 160, 200)):
    ds = demo_seeds()["0.5"]; seed = ds["seed"]
    r = D05["runs"][seed]; tr = text_runs[seed]
    st = stances(0.5, seed); styles = tr["agent_styles"]; idx = tr["bank_idx_ramp"]; shat = tr["shat_ramp"]
    late = st[-30:].mean(0)                       # end-of-run mean stance per agent
    early = st[90:140].mean(0)
    for_ids = np.argsort(-late)                   # most 'for' at the end
    against_ids = np.argsort(late)
    switch = np.argsort(-(late - early))          # biggest move toward the majority
    chosen = []
    for i in for_ids:
        if len([c for c in chosen if c[1] == "ends 'for'"]) < 2 and late[i] > 0.6:
            chosen.append((int(i), "ends 'for'"))
    for i in against_ids:
        if late[i] < -0.2 and i not in [c[0] for c in chosen]:
            chosen.append((int(i), "ends 'against'")); break
    if len(chosen) < 3:
        chosen.append((int(against_ids[0]), "most 'against' at the end"))
    for i in switch:
        if i not in [c[0] for c in chosen] and early[i] < 0.1 and late[i] > 0.5:
            chosen.append((int(i), "late switcher")); break
    if len(chosen) < 4:
        chosen.append((int(switch[0]), "late switcher (largest move)"))
    rows = []
    lab = {-1: "against", 0: "silent", 1: "for"}
    for day in days:
        for i, role in chosen:
            b = bank.loc[int(idx[day - 1, i])]
            rows.append({"day": day, "agent": f"person {i} ({role})", "style": styles[i], "true stance": lab[int(st[day - 1, i])],
                         "comment": b["text"], "classifier read": lab[int(shat[day - 1, i])],
                         "event": tc.EVENTS[(day - 1) % 30][:60] + ("..." if len(tc.EVENTS[(day - 1) % 30]) > 60 else "")})
    return pd.DataFrame(rows), chosen, seed


def comment_samples_table(bank, seed=0):
    rng = np.random.default_rng(seed)
    lab = {-1: "against", 0: "silent", 1: "for"}
    rows = []
    for style in tc.STYLES:
        for stance in (1, 0, -1):
            g = bank[(bank["style"] == style) & (bank["stance"] == stance)].sort_values("n_chars").head(300)
            b = g.iloc[rng.integers(len(g))]
            rows.append({"style": style, "true stance": lab[stance], "comment": b["text"], "classifier read": lab[int(b["read_stance"])],
                         "event": tc.EVENTS[int(b["event"])][:55] + "..."})
    return pd.DataFrame(rows)


def confusion_table():
    C = pd.read_csv(BANK / "confusion_by_style.csv")
    rep = json.loads((BANK / "classifier_report.json").read_text())
    lab = {-1: "against", 0: "silent", 1: "for"}
    rows = []
    for _, r in C.iterrows():
        rows.append({"style": r.style, "true stance": lab[int(r.true_stance)], "read as against": round(r.read_minus, 2),
                     "read as silent": round(r.read_neutral, 2), "read as for": round(r.read_plus, 2), "n comments": int(r.n),
                     "accuracy of this style": round(rep["accuracy_by_style"][r.style], 3)})
    return pd.DataFrame(rows), rep
