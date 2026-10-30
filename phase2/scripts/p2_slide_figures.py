"""Slide-sized redraw of the gradual-crowd demo run from the saved run files (no recomputation).

Same data as p2_fig04_demo_ramp_gradual (the delta = 0.5 demo seed, its demo detector and its leads), drawn as three
panels side by side at 12 x 3.8 in with larger fonts so the figure stays legible at full slide width. Written to
phase2/images_for_ppt/p2_fig04_demo_ramp_gradual_slide.{pdf,png} and listed in CAPTIONS.md."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import IMG, set_style, C_CURV, C_ALARM, C_TIP, ACTION_COLORS  # noqa: E402
import p2_figures as F  # noqa: E402
from herding_ricci.phase2 import rung1_analysis as r1  # noqa: E402

set_style(True)
mpl.rcParams.update({"axes.titlesize": 14, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 10, "font.size": 12})


def save(fig, name, caption, source):
    fig.savefig(IMG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(IMG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    f = IMG / "CAPTIONS.md"
    lines = [l for l in f.read_text().splitlines() if not l.startswith(f"- `{name}`")]
    lines.append(f"- `{name}` — {caption} (source: {source})")
    f.write_text("\n".join(lines) + "\n")
    print("[slide figure]", name)


D = F.load_delta(0.5)
ds = F.demo_seeds()["0.5"]
seed, sig, dname = ds["seed"], ds["demo_signal"], ds["demo_detector"]
r = D["runs"][seed]
L = D["leads"][(D["leads"].signal == sig) & (D["leads"].detector == dname) & (D["leads"].seed == seed)].iloc[0]
alarm, tau, M = int(L.first_alarm_ramp), int(r["tau_obs_ramp"]), r["M_ramp"]
x, ts = r["ramp_primary"][r1.SIGNALS[sig][1]], r["ts"]
T_C, T = F.T_C, F.T

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.15, 1, 1]})
ax = axes[0]
ax.imshow(F.stances(0.5, seed, "ramp").T, aspect="auto", cmap=F.CMAP_STANCE, vmin=-1, vmax=1, interpolation="nearest",
          extent=(0.5, T + 0.5, 65.5, -0.5))
ax.set_ylabel("user $i$ (0 ... 65)"); ax.grid(False); ax.set_title("What every user did, day by day")
ax.legend(handles=[Line2D([], [], marker="s", ls="", color=ACTION_COLORS[k], label=l) for k, l in
                   (("buy", "for"), ("hold", "silent"), ("sell", "against"))],
          loc="lower left", ncol=3, framealpha=0.95, handletextpad=0.3, columnspacing=0.8)
ax = axes[1]
ax.plot(np.arange(1, T + 1), M, color="#8e44ad", lw=1.6, label="mean $M(t)$")
ax.axhline(0.5, color=C_TIP, ls=":", lw=1.2, label="$|M|=0.5$: visible flip"); ax.axhline(-0.5, color=C_TIP, ls=":", lw=1.2)
ax.set_ylim(-1.1, 1.3); ax.set_ylabel("mean stance $M(t)$ ($-1$ ... $+1$)"); ax.set_title("The crowd's mean: the answer key")
ax.legend(loc="lower left", framealpha=0.95, fontsize=9)
ax.text(T_C + 4, 1.25, f"$t_c$ = {T_C}\n(schedule)", color=C_TIP, fontsize=10, va="top", bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
ax.text(tau + 4, -1.0, f"$\\tau_{{obs}}$ = {tau}", color=C_TIP, fontsize=10, va="bottom", bbox=dict(boxstyle="round", fc="white", ec=C_TIP))
ax = axes[2]
ax.plot(ts, x, color=C_CURV, lw=2)
top = max(np.nanmax(x) * 1.4, 0.8)
ax.set_ylim(-0.05, top); ax.set_ylabel("$\\beta^-$ (share of links between groups)"); ax.set_title("The curvature signal and its alarm")
ax.text(alarm + 4, top * 0.95, f"alarm day {alarm}\n(CUSUM on the fall of $\\beta^-$)", color=C_ALARM, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec=C_ALARM))
ax.text((alarm + T_C) / 2, 0.02, f"lead = {T_C - alarm} d", ha="center", fontsize=11, weight="bold", bbox=dict(boxstyle="round", fc="white", ec="#333333"))
for a in axes:
    a.axvline(T_C, color=C_TIP, ls="--", lw=1.6); a.axvline(tau, color=C_TIP, ls=":", lw=1.6); a.axvline(alarm, color=C_ALARM, ls="--", lw=1.6)
    a.set_xlabel("day $t$ (after the 200-day burn-in)")
fig.tight_layout()
save(fig, "p2_fig04_demo_ramp_gradual_slide",
     f"Slide-sized redraw of p2_fig04 (gradual crowd, seed {seed}): stances, the crowd's mean with t_c and tau_obs, and the bridge share with its CUSUM alarm (day {alarm}, lead {T_C - alarm} d)",
     "phase2/results/part2/delta0.5/seed084.npz, leads_delta0.5.csv, demo_seeds.json")
print(dict(seed=seed, alarm=alarm, tau_obs=tau, lead=T_C - alarm))
