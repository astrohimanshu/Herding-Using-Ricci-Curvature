"""Slide-sized re-draws of four Part 1 panels from the saved run files (no recomputation).

Same data and drawing code as p1_figures (demo run npz + eval_detectors.csv + the toy), drawn at
8 x 4.2 in with larger fonts so that they stay legible at half-slide width. Written to
phase2/images_for_ppt/<name>_slide.{pdf,png} and listed in CAPTIONS.md."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import IMG, set_style  # noqa: E402
import p1_figures as F  # noqa: E402
import p1_toy  # noqa: E402

set_style(True)
mpl.rcParams.update({"axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "legend.fontsize": 13, "font.size": 15})


def bump(ax, dpt):
    for t in ax.texts:
        t.set_fontsize(t.get_fontsize() + dpt)
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_fontsize(13)


def save(fig, name, caption, source):
    fig.savefig(IMG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(IMG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    line = f"- `{name}` — {caption} (source: {source})"
    f = IMG / "CAPTIONS.md"
    lines = f.read_text().splitlines()
    lines = [l for l in lines if not l.startswith(f"- `{name}`")]
    lines.append(line)
    f.write_text("\n".join(lines) + "\n")
    print("[slide figure]", name)


d = F.load_all()
demo, ev = d["demo"], d["eval"]
tau = demo["tau_star"]
alarm, _, _ = F.demo_alarm(demo, ev)
SRC = "phase2/results/part1/runs/ramp_c004.npz, eval_detectors.csv"

fig, ax = plt.subplots(figsize=(8, 4.2)); F._panel_mass(ax, demo, alarm, tau, title=True)
ax.set_title("GeomHerd signal $m^+(t)$ and its alarm"); ax.set_xlabel("Simulator step $t$ (trading rounds)"); bump(ax, 1)
# at half-slide width the full-length legend reaches the annotation box and hides it
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["$m^+(t)$, the GeomHerd signal", "Phase 1 fixed threshold 0.30", f"herding event $\\tau^*$ = {tau}",
                    f"alarm $\\tau_{{geom}}$ = {alarm}"], loc="upper right", fontsize=12, framealpha=0.95)
ax.texts[0].set_text(f"alarm $\\tau_{{geom}}$ = {alarm}\n(z-score rule, 10 % FA)"); ax.texts[0].set_position((alarm - 440, 0.6))
ax.set_ylim(0, 1.0); fig.tight_layout()
save(fig, "p1_fig02c_curvature_alarm_slide", "Slide-sized redraw of p1_fig02c: the positive-curvature mass and the calibrated alarm on the demo market", SRC)

fig, ax = plt.subplots(figsize=(8, 4.2)); F._panel_va(ax, demo, alarm, tau, title=True)
ax.set_title("Answer key: order parameter $V_a(t)$ crosses 0.5 after the alarm"); bump(ax, 1)
# the lead label sits on the rising curve at this width: beside the double arrow, right of the event line, instead
lead = ax.texts[2]; lead.set_position((tau + 30, 0.15)); lead.set_ha("left"); lead.set_va("center"); lead.set_fontsize(12)
fig.tight_layout()
save(fig, "p1_fig02d_order_parameter_slide", "Slide-sized redraw of p1_fig02d: the order parameter, the herding event and the lead on the demo market", SRC)

fig = F.fig04_csad_vs_curvature(d); fig.set_size_inches(8, 3.8)
ax, ax2 = fig.axes[0], fig.axes[1]; ax.set_title("More curvature, less return dispersion (demo market)")
for a in fig.axes:
    bump(a, 1)
# at slide size the long right-hand label overran the axes and the legend covered the event marker
ax2.set_ylabel("CSAD (percent)", color=F.C_TIP); ax.set_ylim(0, 1.0); ax2.set_ylim(0.1, 1.3)
h1, _ = ax.get_legend_handles_labels(); h2, _ = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, ["$m^+(t)$ (from actions)", "CSAD (from prices), 10-step mean"], loc="upper right", fontsize=12, framealpha=0.95)
ev = ax.texts[0]; ev.xy = (tau, 0.82); ev.set_position((tau - 390, 0.82))
fig.tight_layout()
save(fig, "p1_fig04_csad_vs_curvature_slide", "Slide-sized redraw of p1_fig04: positive-curvature mass (actions) against CSAD (prices) on the demo market", "phase2/results/part1/runs/ramp_c004.npz")

toy = p1_toy.run()
fig, ax = plt.subplots(figsize=(8, 4.0)); F._toy_panel_table(ax, toy, {-1: "sell", 0: "hold", 1: "buy"})
bump(ax, 4); ax.set_title("five traders, twelve days (shaded: window for day 8)", fontsize=15); fig.tight_layout()
save(fig, "p1_fig05a_toy_actions_slide", "Slide-sized redraw of p1_fig05a: the five-trader action table with the day-8 window, alarm day and event day", "p1_tab01_toy_numbers.csv")

fig, ax = plt.subplots(figsize=(5, 4.6)); F._toy_panel_graph(ax, toy)
bump(ax, 4); ax.set_title("day-8 agreement graph ($w > 0.5$), $\\bar\\kappa^+$ = %.2f" % toy["snaps"][8]["kbar_plus"], fontsize=15); fig.tight_layout()
save(fig, "p1_fig05b_toy_graph_slide", "Slide-sized redraw of p1_fig05b: the toy's day-8 graph with the weight and curvature of every edge", "p1_tab01_toy_numbers.csv")
