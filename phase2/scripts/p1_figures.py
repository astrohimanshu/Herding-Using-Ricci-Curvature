"""Part 1 figures and tables (plan §6), drawn from the saved results in phase2/results/part1/.

Every function returns a matplotlib Figure (or a DataFrame); saving is done by the caller
through common.Saver so that the notebook and make_images.py produce identical files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RES, C_CURV, C_ALARM, C_TIP, C_BASE, C_CTRL, C_POS, C_NEG, ACTION_COLORS,  # noqa: E402
                    med_iqr_str)
import cws_sim as cws  # noqa: E402
import p1_run  # noqa: E402
import p1_toy  # noqa: E402
from toy_pipeline import edge_table, actions_df  # noqa: E402
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import detectors as det  # noqa: E402

P1 = RES / "part1"
CMAP_ACTIONS = ListedColormap([ACTION_COLORS["sell"], ACTION_COLORS["hold"], ACTION_COLORS["buy"]])
NICE = {"curv_mass": "m+ positive-curvature mass", "curv_kall": "mean curvature (all edges)",
        "curv_beta_decline": "bridge fraction decline", "curv_kplus": "strict mean kappa+",
        "graph_nedge": "edge count (density)"}
DET = {"zscore": "z-score", "cusum": "CUSUM", "phase1_threshold_0.30": "fixed 0.30 (Phase 1)"}


# ------------------------------------------------------------------ data access
def load_all():
    cls = json.loads((P1 / "classes.json").read_text())
    ev = pd.read_csv(P1 / "eval_detectors.csv")
    per = pd.read_csv(P1 / "eval_per_run.csv")
    cck = pd.read_csv(P1 / "cck_gamma3.csv")
    demo = p1_run.load(f"ramp_c{cls['demo_child']:03d}")
    sub = p1_run.load(f"sub_c{cls['subcritical_demo_child']:03d}")
    return dict(classes=cls, eval=ev, per_run=per, cck=cck, demo=demo, sub=sub)


def demo_alarm(demo, ev, signal="curv_mass", detector="zscore"):
    """First alarm of a calibrated detector on the demo trajectory (threshold from eval_detectors.csv)."""
    row = ev[(ev.signal == signal) & (ev.detector == detector)].iloc[0]
    s = p1_run.score(demo, signal)[detector]
    return det.first_alarm(demo["ts"], s, float(row.threshold)), float(row.threshold), s


def one_panel(panels, k):
    """Keep panel k of a (suffix, fig, caption) list open and close the others (one image per notebook cell)."""
    for i, (_, f, _) in enumerate(panels):
        if i != k:
            plt.close(f)
    return panels[k]


# ------------------------------------------------------------------ fig01 overview
def _box(ax, x, y, w, h, text, fc="#eaf1fb", ec="#1f5fbf", fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, x0, y0, x1, y1, color="#333333"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color))


def fig01_pipelines_overview(part=1):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")
    if part == 1:
        ax.text(0.2, 4.85, "Pipeline B: simulator + answer key (prices, opinions)", fontsize=13, weight="bold", color=C_TIP)
        _box(ax, 0.2, 3.5, 2.6, 1.0, "CWS market\n66 traders, 4 assets\ncoupling ramps up", fc="#fdecea", ec=C_TIP)
        _box(ax, 3.4, 3.5, 2.4, 1.0, "opinion vectors\n$s_i(t)$, prices $P_k(t)$", fc="#fdecea", ec=C_TIP)
        _box(ax, 6.4, 3.5, 2.5, 1.0, "order parameter\n$V_a(t) = |\\mathrm{mean\\ action}|$", fc="#fdecea", ec=C_TIP)
        _box(ax, 9.5, 3.5, 2.3, 1.0, "herding event $\\tau^*$\n(first $V_a > 0.5$)", fc="#fdecea", ec=C_TIP)
        _box(ax, 3.4, 2.15, 2.4, 0.9, "CSAD from returns\n(CCK statistic)", fc="#f4f4f4", ec=C_BASE)
        _arrow(ax, 4.6, 3.5, 4.6, 3.05, C_BASE)
        ax.text(0.2, 1.75, "Pipeline A: GeomHerd (actions only, no prices)", fontsize=13, weight="bold", color=C_CURV)
        _box(ax, 0.2, 0.35, 2.6, 1.0, "actions $a_i(t)$\nbuy / hold / sell")
        _box(ax, 3.4, 0.35, 2.4, 1.0, "agreement graph\n$w_t(i,j)$, 100-step window")
        _box(ax, 6.4, 0.35, 2.5, 1.0, "Ollivier-Ricci curvature\n$\\kappa(i,j)$, exact $W_1$")
        _box(ax, 9.5, 0.35, 2.3, 1.0, "alarm $\\tau_{geom}$\n(CUSUM / z-score)")
        _arrow(ax, 1.5, 3.5, 1.5, 1.35, C_CURV)
        ax.text(1.6, 2.4, "discretise", fontsize=11, color=C_CURV)
        ax.text(6.0, 2.5, "lead = $\\tau^* - \\tau_{geom}$", fontsize=13, weight="bold",
                bbox=dict(boxstyle="round", fc="white", ec="#333333"))
        _arrow(ax, 10.65, 3.5, 10.65, 1.35, "#333333")
    else:
        ax.text(0.2, 4.85, "Pipeline B': crowd model + answer key (no prices anywhere)", fontsize=13, weight="bold", color=C_TIP)
        _box(ax, 0.2, 3.5, 2.6, 1.0, "social crowd\n66 people, follower graph\nfeed weight $J(t)$ ramps up", fc="#fdecea", ec=C_TIP)
        _box(ax, 3.4, 3.5, 2.4, 1.0, "stances $s_i(t)$\nfor / silent / against", fc="#fdecea", ec=C_TIP)
        _box(ax, 6.4, 3.5, 2.5, 1.0, "tipping day $t_c$\nfrom the schedule\n($J$ reaches $J_c^*$)", fc="#fdecea", ec=C_TIP)
        _box(ax, 9.5, 3.5, 2.3, 1.0, "observed tip $\\tau_{obs}$\n(7-day $|M| > 0.5$)", fc="#fdecea", ec=C_TIP)
        _box(ax, 3.4, 2.15, 2.4, 0.9, "LLM writes a comment\nreader guesses the stance", fc="#f4f4f4", ec=C_BASE)
        _arrow(ax, 4.6, 3.5, 4.6, 3.05, C_BASE)
        ax.text(0.2, 1.75, "Pipeline A: GeomHerd (stances only, same code as Part 1)", fontsize=13, weight="bold", color=C_CURV)
        _box(ax, 0.2, 0.35, 2.6, 1.0, "stances (true, or\nread back from text)")
        _box(ax, 3.4, 0.35, 2.4, 1.0, "agreement graph\n$w_t(i,j)$, 20-day window")
        _box(ax, 6.4, 0.35, 2.5, 1.0, "Ollivier-Ricci curvature\n$\\kappa(i,j)$, exact $W_1$")
        _box(ax, 9.5, 0.35, 2.3, 1.0, "alarm\n(CUSUM / z-score)")
        _arrow(ax, 1.5, 3.5, 1.5, 1.35, C_CURV)
        _arrow(ax, 3.4, 2.6, 1.6, 1.35, C_BASE)
        ax.text(6.0, 2.5, "lead = $t_c$ (or $\\tau_{obs}$) $-$ alarm", fontsize=13, weight="bold",
                bbox=dict(boxstyle="round", fc="white", ec="#333333"))
        _arrow(ax, 7.65, 3.5, 7.65, 2.95, "#333333")
    for x in (2.8, 5.8, 8.9):
        _arrow(ax, x, 4.0, x + 0.6, 4.0, C_TIP)
        _arrow(ax, x, 0.85, x + 0.6, 0.85, C_CURV)
    ax.set_title("Two independent pipelines: the answer key never sees the curvature, the alarm never sees the answer key")
    return fig


# ------------------------------------------------------------------ fig02 money trace
def _panel_raster(ax, demo, alarm, tau, title=True):
    ax.imshow(demo["actions"].T, aspect="auto", cmap=CMAP_ACTIONS, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_ylabel("Trader $i$ (0 ... 65)"); ax.grid(False)
    ax.axhline(cws.N_CONTRA - 0.5, color="#f1c40f", lw=1.4, ls=":")
    ax.text(12, cws.N_CONTRA - 2, "traders 0-19: contrarians (hold out, then capitulate)", fontsize=11, va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#f1c40f"))
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=ACTION_COLORS[k], label=k) for k in ("buy", "hold", "sell")]
              + [Line2D([], [], color=C_ALARM, ls="--", label=f"alarm {alarm}"), Line2D([], [], color=C_TIP, ls="--", label=f"event {tau}")],
              loc="upper right", ncol=5, framealpha=0.95, title="action each step")
    ax.axvline(tau, color=C_TIP, ls="--", lw=1.6); ax.axvline(alarm, color=C_ALARM, ls="--", lw=1.6)
    if title:
        ax.set_title(f"Demo market (Phase 1 child {int(demo['child'])}): who buys, holds or sells at every step")


def _panel_prices(ax, demo, alarm, tau, title=True):
    for k in range(cws.N_ASSETS):
        ax.plot(demo["prices"][:, k], lw=1.1, label=f"asset {k}")
    ax.axhline(cws.P0, color=C_BASE, ls="-.", lw=1, label="fundamental value 100")
    ax.axvline(tau, color=C_TIP, ls="--", lw=1.6, label=f"herding event $\\tau^*$ = {tau}")
    ax.axvline(alarm, color=C_ALARM, ls="--", lw=1.6, label=f"curvature alarm = {alarm}")
    ax.set_ylabel("Price $P_k(t)$\n(currency units)"); ax.legend(loc="upper right", ncol=3, framealpha=0.95)
    if title:
        ax.set_title("Prices of the four assets: a bubble builds after the herd forms and deflates again")


def _panel_mass(ax, demo, alarm, tau, title=True):
    ax.plot(demo["ts"], demo["S"]["mass"], color=C_CURV, lw=2, label="positive-curvature mass $m^+(t)$ (GeomHerd signal)")
    ax.axhline(0.30, color=C_BASE, ls=":", lw=1.2, label="Phase 1 fixed threshold 0.30")
    ax.axvline(tau, color=C_TIP, ls="--", lw=1.6, label=f"herding event $\\tau^*$ = {tau}")
    ax.axvline(alarm, color=C_ALARM, ls="--", lw=1.6, label=f"alarm $\\tau_{{geom}}$ = {alarm}")
    ax.set_ylabel("$m^+(t)$\n(dimensionless)"); ax.set_ylim(0, max(0.95, demo["S"]["mass"].max() * 1.8))
    ax.legend(loc="upper right", framealpha=0.95)
    ax.annotate(f"alarm $\\tau_{{geom}}$ = {alarm}\n(z-score rule, calibrated at 10 % FA)", xy=(alarm, 0.05),
                xytext=(alarm - 440, 0.55), fontsize=11, color=C_ALARM, arrowprops=dict(arrowstyle="->", color=C_ALARM),
                bbox=dict(boxstyle="round", fc="white", ec=C_ALARM))
    if title:
        ax.set_title("The GeomHerd signal: positive-curvature mass of the agreement graph, and its alarm")


def _panel_va(ax, demo, alarm, tau, title=True):
    ax.plot(demo["Va"], lw=0.7, color="#8e44ad", alpha=0.3, label="raw $V_a(t)$")
    ax.plot(demo["Va_smooth"], lw=2, color="#8e44ad", label="$V_a(t)$, 20-step causal mean")
    ax.axhline(0.5, color=C_TIP, ls=":", lw=1.2, label="event threshold 0.5")
    ax.axvline(tau, color=C_TIP, ls="--", lw=1.6, label=f"herding event $\\tau^*$ = {tau}")
    ax.axvline(alarm, color=C_ALARM, ls="--", lw=1.6, label=f"curvature alarm = {alarm}")
    ax.set_ylabel("Order parameter $V_a(t)$\n(share acting alike, 0-1)"); ax.set_ylim(0, 1.15)
    ax.set_xlabel("Simulator step $t$ (trading rounds)"); ax.legend(loc="upper left", framealpha=0.95)
    ax.annotate(f"event $\\tau^*$ = {tau}", xy=(tau, 0.5), xytext=(tau + 120, 0.85), fontsize=11, color=C_TIP,
                arrowprops=dict(arrowstyle="->", color=C_TIP), bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
    ax.annotate("", xy=(tau, 0.15), xytext=(alarm, 0.15), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.5))
    ax.text((tau + alarm) / 2, 0.2, f"lead = {tau - alarm} steps", ha="center", fontsize=12, weight="bold",
            bbox=dict(boxstyle="round", fc="white", ec="#333333"))
    if title:
        ax.set_title("The answer key: the order parameter crosses 0.5 after the alarm")


def fig02_money_trace(d):
    """Four stacked panels (the plan's single money figure)."""
    demo, ev = d["demo"], d["eval"]
    tau = demo["tau_star"]
    alarm, thr, score = demo_alarm(demo, ev)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, gridspec_kw={"height_ratios": [1.6, 1, 1, 1]})
    _panel_raster(axes[0], demo, alarm, tau, title=False)
    axes[0].set_title(f"Demo market (Phase 1 child {int(demo['child'])}): actions, price, curvature alarm and the herding event")
    _panel_prices(axes[1], demo, alarm, tau, title=False)
    _panel_mass(axes[2], demo, alarm, tau, title=False)
    _panel_va(axes[3], demo, alarm, tau, title=False)
    fig.tight_layout()
    return fig, dict(alarm=alarm, tau_star=tau, lead=tau - alarm, threshold=thr)


def fig02_panels(d):
    """The same four panels as standalone figures: list of (suffix, fig, caption)."""
    demo, ev = d["demo"], d["eval"]
    tau = demo["tau_star"]
    alarm, _, _ = demo_alarm(demo, ev)
    out = []
    for suffix, fn, h, cap in [
        ("a_action_raster", _panel_raster, 5.0, "Demo market: every trader's action at every step; the buy-side herd crystallises while the contrarians hold out"),
        ("b_prices", _panel_prices, 4.5, "Demo market: asset prices, with the curvature alarm (blue) and the herding event (red)"),
        ("c_curvature_alarm", _panel_mass, 4.5, "Demo market: the positive-curvature mass and the calibrated alarm, 42 steps before the event"),
        ("d_order_parameter", _panel_va, 4.5, "Demo market: the order parameter (answer key) crosses 0.5 after the alarm; the gap is the lead")]:
        fig, ax = plt.subplots(figsize=(12, h))
        fn(ax, demo, alarm, tau, title=True)
        ax.set_xlabel("Simulator step $t$ (trading rounds)")
        fig.tight_layout()
        out.append((suffix, fig, cap))
    return out


# ------------------------------------------------------------------ fig03 graph snapshots
def _draw_curvature_graph(ax, W, title, seed=42, node_labels=False):
    edges, kap, _, _ = pl.snapshot_curvature(W)
    G = nx.from_numpy_array(W)
    pos = nx.spring_layout(G, seed=seed, k=0.35)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=42, node_color="#34495e")
    if len(edges):
        norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        cols = plt.get_cmap("coolwarm_r")(norm(kap))
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[tuple(e) for e in edges], edge_color=cols, width=1.4, alpha=0.9)
    dyads = int((W > 0).sum() // 2) - len(edges)
    ax.set_title(f"{title}\n{len(edges)} edges in components $\\geq$ 3" + (f", {dyads} isolated pairs" if dyads else ""))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return edges, kap


def fig03_graph_snapshots(d, times=None):
    demo, ev = d["demo"], d["eval"]
    alarm, _, _ = demo_alarm(demo, ev)
    tau = demo["tau_star"]
    times = times or [300, alarm, tau + 150]
    labels = ["calm", "forming (alarm)", "herded"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    stats = []
    for ax, t, lab in zip(axes, times, labels):
        W = pl.agreement_graph(demo["actions"][t - pl.TW:t])
        edges, kap = _draw_curvature_graph(ax, W, f"{lab}: $t$ = {t}")
        stats.append(dict(snapshot=lab, t=t, n_edges=len(kap), n_positive=int((kap > 0.1).sum()),
                          n_negative=int((kap < -0.1).sum()), mean_kappa=float(kap.mean()) if len(kap) else np.nan))
    h = [Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.95), lw=3, label="positive curvature (clique)"),
         Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.05), lw=3, label="negative curvature (bridge)"),
         Line2D([], [], marker="o", ls="", color="#34495e", label="trader")]
    axes[0].legend(handles=h, loc="lower left", framealpha=0.95)
    fig.suptitle("Agreement graph of the demo market at three moments, edges coloured by Ollivier-Ricci curvature")
    fig.tight_layout()
    return fig, pd.DataFrame(stats)


def fig03_panels(d, times=None):
    """Each agreement-graph snapshot as its own figure: list of (suffix, fig, caption)."""
    demo, ev = d["demo"], d["eval"]
    alarm, _, _ = demo_alarm(demo, ev)
    tau = demo["tau_star"]
    times = times or [300, alarm, tau + 150]
    labels = ["calm", "forming (alarm)", "herded"]
    suffixes = ["a_graph_calm", "b_graph_alarm", "c_graph_herded"]
    out = []
    for t, lab, suf in zip(times, labels, suffixes):
        fig, ax = plt.subplots(figsize=(6.5, 6.2))
        W = pl.agreement_graph(demo["actions"][t - pl.TW:t])
        _draw_curvature_graph(ax, W, f"Agreement graph, {lab}: $t$ = {t}")
        h = [Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.95), lw=3, label="positive curvature (clique)"),
             Line2D([], [], color=plt.get_cmap("coolwarm_r")(0.05), lw=3, label="negative curvature (bridge)"),
             Line2D([], [], marker="o", ls="", color="#34495e", label="trader")]
        ax.legend(handles=h, loc="lower left", framealpha=0.95, fontsize=10)
        fig.tight_layout()
        out.append((suf, fig, f"Agreement graph of the demo market, {lab} (step {t}), edges coloured by Ollivier-Ricci curvature"))
    return out


# ------------------------------------------------------------------ fig04 CSAD vs curvature
def fig04_csad_vs_curvature(d):
    demo = d["demo"]
    ts = demo["ts"]; tau = demo["tau_star"]
    cs = np.array([demo["csad"][t - pl.DT:t].mean() for t in ts])
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.plot(ts, demo["S"]["mass"], color=C_CURV, lw=2.2, label="positive-curvature mass $m^+(t)$ (from actions)")
    ax.set_ylabel("$m^+(t)$ (dimensionless)", color=C_CURV); ax.tick_params(axis="y", colors=C_CURV)
    ax.set_xlabel("Simulator step $t$ (trading rounds)")
    ax2 = ax.twinx()
    ax2.plot(ts, cs * 100, color=C_TIP, lw=1.8, alpha=0.85, label="CSAD (from prices), 10-step mean")
    ax2.set_ylabel("CSAD (percent, cross-sectional return dispersion)", color=C_TIP); ax2.tick_params(axis="y", colors=C_TIP)
    ax2.grid(False)
    ax.axvline(tau, color=C_TIP, ls="--", lw=1.6)
    ax.annotate(f"herding event $\\tau^*$ = {tau}", xy=(tau, ax.get_ylim()[1] * 0.9), xytext=(tau + 60, ax.get_ylim()[1] * 0.92),
                fontsize=11, color=C_TIP, bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.95)
    ax.set_title("Curvature rises while return dispersion falls: the geometric alarm and CSAD tell the same story")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ fig05 toy walkthrough
def _toy_panel_table(ax, out, labels):
    A = out["actions"] if "actions" in out else out["stances"]
    ax.imshow(A.T, aspect="auto", cmap=CMAP_ACTIONS, vmin=-1, vmax=1, interpolation="nearest")
    for i in range(A.shape[1]):
        for t in range(A.shape[0]):
            ax.text(t, i, labels[int(A[t, i])], ha="center", va="center", fontsize=9)
    ax.set_yticks(range(5), ["A", "B", "C", "D", "E"]); ax.set_xticks(range(12), [str(t) for t in range(1, 13)])
    ax.set_xlabel("day"); ax.set_ylabel("agent"); ax.grid(False)
    ax.axvspan(4 - 0.5, 8 - 0.5 + 1, color=C_CURV, alpha=0.08)
    if out.get("alarm_day"):
        ax.axvline(out["alarm_day"] - 1.5, color=C_ALARM, ls="--", lw=1.6)
    if out.get("tau_star"):
        ax.axvline(out["tau_star"] - 1.5, color=C_TIP, ls="--", lw=1.6)
    ax.set_title(f"action table (shaded: window for day 8; blue dashed: alarm day {out.get('alarm_day')}; red dashed: event day {out.get('tau_star')})", fontsize=11)


def _toy_panel_graph(ax, out):
    sn = out["snaps"][8]
    G = nx.Graph()
    G.add_nodes_from(range(5))
    for (i, j), kv in zip(sn["edges"], sn["kappa"]):
        G.add_edge(i, j, kappa=kv, w=sn["W"][i, j])
    pos = nx.circular_layout(G)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=900, node_color="#eaf1fb", edgecolors="#1f5fbf")
    nx.draw_networkx_labels(G, pos, {i: n for i, n in enumerate("ABCDE")}, ax=ax, font_size=13)
    ecol = [C_POS if G[u][v]["kappa"] > 0.1 else (C_NEG if G[u][v]["kappa"] < -0.1 else C_BASE) for u, v in G.edges]
    nx.draw_networkx_edges(G, pos, ax=ax, width=2.5, edge_color=ecol)
    nx.draw_networkx_edge_labels(G, pos, {(u, v): f"w={G[u][v]['w']:.2f}\n$\\kappa$={G[u][v]['kappa']:.2f}" for u, v in G.edges},
                                 ax=ax, font_size=10, bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.set_title(f"day-8 graph (w > 0.5), $\\bar\\kappa^+$ = {sn['kbar_plus']:.3f}"); ax.axis("off")


def _toy_panel_cusum(ax, out, event_name, series_name):
    ax.bar(out["days"], out["kbar_plus"], color=C_CURV, alpha=0.55, label="$\\bar\\kappa^+$ (mean positive curvature)")
    ax.plot(out["days"], out["cusum"], color=C_ALARM, marker="o", lw=2, label="CUSUM $S_t$ (k = 0.1)")
    ax.axhline(out["h"], color=C_ALARM, ls=":", lw=1.4, label="alarm level h = 1.0")
    ser = out["Va"] if "Va" in out else out["M_smooth"]
    ax.plot(range(1, 13), ser, color=C_TIP, marker="s", lw=1.5, ms=4, label=f"{series_name} (order parameter)")
    ax.axhline(0.5, color=C_TIP, ls=":", lw=1.2, label="event level 0.5")
    if out.get("alarm_day"):
        ax.axvline(out["alarm_day"], color=C_ALARM, ls="--", lw=1.4)
    if out.get("tau_star"):
        ax.axvline(out["tau_star"], color=C_TIP, ls="--", lw=1.4)
    ax.set_xlabel("day"); ax.set_ylabel("value (dimensionless)"); ax.set_xticks(range(1, 13))
    ax.set_ylim(0, max(out["cusum"].max(), 1.0) * 1.35)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
    ax.set_title(f"alarm day {out['alarm_day']}, {event_name} day {out['tau_star']}, lead {out['lead']}")


def fig05_toy_walkthrough(out, title="Five-trader toy: actions, the day-8 agreement graph and its curvatures", labels=None,
                          event_name="event $\\tau^*$", series_name="$V_a$"):
    labels = labels or {-1: "sell", 0: "hold", 1: "buy"}
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.15])
    _toy_panel_table(fig.add_subplot(gs[0]), out, labels)
    _toy_panel_graph(fig.add_subplot(gs[1]), out)
    _toy_panel_cusum(fig.add_subplot(gs[2]), out, event_name, series_name)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig05_panels(out, labels=None, event_name="event $\\tau^*$", series_name="$V_a$", who="trader"):
    """The three toy panels as standalone figures: list of (suffix, fig, caption)."""
    labels = labels or {-1: "sell", 0: "hold", 1: "buy"}
    res = []
    fig, ax = plt.subplots(figsize=(9, 4.5)); _toy_panel_table(ax, out, labels); fig.tight_layout()
    res.append(("a_toy_actions", fig, f"Five-{who} toy: the action table, with the day-8 window shaded and the alarm and event days marked"))
    fig, ax = plt.subplots(figsize=(6, 5.5)); _toy_panel_graph(ax, out); fig.tight_layout()
    res.append(("b_toy_graph", fig, "Five-agent toy: the day-8 agreement graph with the weight and curvature of every edge"))
    fig, ax = plt.subplots(figsize=(8, 4.8)); _toy_panel_cusum(ax, out, event_name, series_name); fig.tight_layout()
    res.append(("c_toy_cusum", fig, "Five-agent toy: mean positive curvature, its CUSUM, the order parameter, and the alarm before the event"))
    return res


def toy_numbers_table(out, summary_fn):
    """Long CSV: per-day summary rows, plus the day-8 w, mu and per-edge kappa rows."""
    days = summary_fn(out)
    days.insert(0, "block", "per-day summary")
    sn = out["snaps"][8]
    names = ["A", "B", "C", "D", "E"]
    w_rows = pd.DataFrame(np.round(sn["W"], 3), columns=names).assign(block="w at day 8 (kept, w > 0.5)", agent=names)
    mu_rows = pd.DataFrame(np.round(sn["mus"], 3), columns=names).assign(block="walk cloud mu at day 8 (row = agent)", agent=names)
    e = edge_table(sn).assign(block="edges at day 8")
    return pd.concat([days, w_rows, mu_rows, e], ignore_index=True, sort=False)


# ------------------------------------------------------------------ tables
def scorecard(ev):
    rows = []
    for _, r in ev.iterrows():
        rows.append({"signal": NICE.get(r.signal, r.signal), "detector": DET.get(r.detector, r.detector),
                     "recall (alarm in 60 snapshots before tau*)": round(r.recall_window, 2),
                     "any alarm before tau*": round(r.alarm_before_event, 2),
                     "false-alarm rate (test controls)": round(r.fa_rate_test_controls, 2),
                     "AUROC hard [95% CI]": f"{r.auroc_hard:.2f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}]",
                     "median lead, steps [IQR]": f"{r.lead_median:.0f} [{r.lead_q1:.0f}, {r.lead_q3:.0f}]" if np.isfinite(r.lead_median) else "n/a",
                     "n leads": int(r.n_leads)})
    return pd.DataFrame(rows)


def cck_table(cck):
    t = cck.copy()
    t["gamma3"] = t.gamma3.round(5); t["HAC_se"] = t.HAC_se.round(5); t["p_value"] = t.p_value.round(4)
    t["significant (p < 0.05)"] = np.where(cck.p_value < 0.05, "yes", "no")
    return t
