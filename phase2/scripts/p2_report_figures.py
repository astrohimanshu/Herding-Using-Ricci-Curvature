"""Page-width versions of the two demo-run figures for the short report, from the saved run files (no recomputation).

Same four panels as p2_fig04_demo_ramp_gradual and p2_fig05_demo_ramp_abrupt (p2_figures.fig_demo_ramp, same demo
seeds); only the legend and the alarm label of the curvature panel are reworded and moved so that nothing covers the
alarm annotation. Written to phase2/images_for_ppt/<name>_page.{pdf,png} and listed in CAPTIONS.md."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import IMG, set_style  # noqa: E402
import p2_figures as F  # noqa: E402

set_style(True)


def save(fig, name, caption, source):
    fig.savefig(IMG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(IMG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    f = IMG / "CAPTIONS.md"
    lines = [l for l in f.read_text().splitlines() if not l.startswith(f"- `{name}`")]
    lines.append(f"- `{name}` — {caption} (source: {source})")
    f.write_text("\n".join(lines) + "\n")
    print("[report figure]", name)


LEGEND = {0.5: "bridge share $\\beta^-$ (links between groups); the alarm watches its fall",
          2.0: "clique mass $m^+$ (the Phase I alarm series)"}
ALARM = {0.5: "alarm day {a}\n(CUSUM on the fall of $\\beta^-$)", 2.0: "alarm day {a}\n(CUSUM on the clique mass)"}
for delta, name, src in ((0.5, "p2_fig04_demo_ramp_gradual_page", "phase2/results/part2/delta0.5/seed084.npz, leads_delta0.5.csv"),
                         (2.0, "p2_fig05_demo_ramp_abrupt_page", "phase2/results/part2/delta2.0/seed072.npz, leads_delta2.0.csv")):
    D = F.load_delta(delta)
    fig, info = F.fig_demo_ramp(D)
    ax = fig.axes[2]
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h, [LEGEND[delta]], loc="center right", framealpha=0.95, fontsize=11)
    ax.texts[0].set_text(ALARM[delta].format(a=info["alarm"]))
    save(fig, name, f"Page-width version of {name[:-5]} (seed {info['seed']}, alarm day {info['alarm']}, tau_obs {info['tau_obs']}): "
                    "the same four panels, with the legend and the alarm label of the curvature panel moved clear of each other", src)
    print(info)
