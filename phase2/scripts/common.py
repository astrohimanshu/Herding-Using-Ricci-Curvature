"""Shared helpers for the phase2/ scripts and notebooks: paths, plotting style, save helpers."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE2 = Path(__file__).resolve().parents[1]
ROOT = PHASE2.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RES = PHASE2 / "results"
IMG = PHASE2 / "images_for_ppt"

# colour convention (plan §5): curvature blue, alarm blue dashed, tipping red dashed,
# baselines grey, controls light grey
C_CURV = "#1f5fbf"
C_ALARM = "#1f5fbf"
C_TIP = "#c0392b"
C_BASE = "#6f6f6f"
C_CTRL = "#b8b8b8"
C_POS = "#1f5fbf"      # positive curvature edges
C_NEG = "#c0392b"      # negative curvature edges
ACTION_COLORS = {"sell": "#c0392b", "hold": "#d5d8dc", "buy": "#2980b9"}
STANCE_COLORS = {"against": "#c0392b", "silent": "#d5d8dc", "for": "#2980b9"}


def set_style(slide=True):
    """Slide-ready fonts (>= 14 pt at 8 x 4.5 in) or the notebook 12/10/10/13 convention."""
    if slide:
        mpl.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.grid": True,
                             "grid.alpha": 0.3, "axes.titlesize": 16, "axes.labelsize": 14,
                             "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
                             "figure.titlesize": 16, "font.size": 14})
    else:
        mpl.rcParams.update({"figure.dpi": 90, "savefig.dpi": 200, "axes.grid": True,
                             "grid.alpha": 0.3, "axes.titlesize": 13, "axes.labelsize": 12,
                             "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                             "figure.titlesize": 13})


class Saver:
    """Writes stamped copies under results/{figures,tables}/<phase>/ (CLAUDE.md convention) and,
    when a ppt name is given, the fixed-name PNG + PDF (+ CSV) under phase2/images_for_ppt/."""

    def __init__(self, phase, stamp=None):
        self.phase = phase
        self.stamp = stamp or datetime.now().strftime("%Y-%m-%d_%H%M")
        self.fig_dir = ROOT / "results" / "figures" / phase
        self.tab_dir = ROOT / "results" / "tables" / phase
        for d in (self.fig_dir, self.tab_dir, IMG):
            d.mkdir(parents=True, exist_ok=True)
        self.summary = []
        self.captions = {}
        self.n_fig = 0
        self.n_tab = 0

    def fig(self, fig, short_title, ppt_name=None, caption=None, source=None):
        self.n_fig += 1
        p = self.fig_dir / f"fig{self.n_fig:02d}_{short_title}_{self.stamp}.png"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        out = [str(p.relative_to(ROOT))]
        if ppt_name:
            fig.savefig(IMG / f"{ppt_name}.png", dpi=200, bbox_inches="tight")
            fig.savefig(IMG / f"{ppt_name}.pdf", bbox_inches="tight")
            out.append(f"images_for_ppt/{ppt_name}.png/.pdf")
            if caption:
                self.captions[ppt_name] = (caption, source or "")
        print("[figure]", "  ->  ".join(out))
        return p

    def table(self, df, short_title, ppt_name=None, caption=None, source=None, index=False,
              render=True, col_width=None, fontsize=11, max_rows=None, wrap=30):
        self.n_tab += 1
        p = self.tab_dir / f"tab{self.n_tab:02d}_{short_title}_{self.stamp}.csv"
        df.to_csv(p, index=index)
        out = [f"{p.relative_to(ROOT)} ({len(df)} rows)"]
        if ppt_name:
            df.to_csv(IMG / f"{ppt_name}.csv", index=index)
            if render:
                fig = render_table(df if max_rows is None else df.head(max_rows), index=index,
                                   col_width=col_width, fontsize=fontsize, wrap=wrap)
                fig.savefig(IMG / f"{ppt_name}.png", dpi=200, bbox_inches="tight")
                fig.savefig(IMG / f"{ppt_name}.pdf", bbox_inches="tight")
                plt.close(fig)
            out.append(f"images_for_ppt/{ppt_name}.csv/.png")
            if caption:
                self.captions[ppt_name] = (caption, source or "")
        print("[table ]", "  ->  ".join(out))
        return p

    def note(self, label, value):
        self.summary.append((label, value))
        return value

    def digest(self, title, lines_before=()):
        p = self.tab_dir / f"summary_{self.phase}_{self.stamp}.txt"
        w = max(len(k) for k, _ in self.summary) if self.summary else 10
        txt = [title, f"run stamp : {self.stamp}"] + list(lines_before) + ["", "headline numbers"]
        txt += [f"  {k:<{w}}  {v}" for k, v in self.summary]
        p.write_text("\n".join(txt) + "\n")
        print("[digest]", p.relative_to(ROOT))
        return p

    def write_captions(self, header):
        """Merge this run's captions into images_for_ppt/CAPTIONS.md (one line per image)."""
        f = IMG / "CAPTIONS.md"
        existing = {}
        if f.exists():
            for line in f.read_text().splitlines():
                if line.startswith("- `"):
                    key = line.split("`")[1]
                    existing[key] = line
        for k, (cap, src) in self.captions.items():
            existing[k] = f"- `{k}` — {cap} (source: {src})"
        body = ["# Captions for images_for_ppt/", "",
                "One plain-language sentence per image and the CSV it was drawn from.", ""]
        for k in sorted(existing):
            body.append(existing[k])
        f.write_text("\n".join(body) + "\n")
        print("[captions]", f.relative_to(ROOT), len(existing), "entries")


def render_table(df, index=False, col_width=None, fontsize=11, wrap=30):
    """Render a DataFrame as a matplotlib table figure (for dropping onto a slide).
    Cells and headers are word-wrapped at `wrap` characters; sizes follow the content."""
    import textwrap
    d = df.copy()
    if index:
        d = d.reset_index()
    fmt = lambda v: (f"{v:.3g}" if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else str(v)))
    cells = [[textwrap.fill(fmt(v), wrap) for v in row] for row in d.values.tolist()]
    heads = [textwrap.fill(str(c), max(12, wrap // 2)) for c in d.columns]
    ncol = len(heads)
    widths = np.array([max([max(len(l) for l in heads[j].split("\n"))] + [max(len(l) for l in r[j].split("\n")) for r in cells])
                       for j in range(ncol)], float) + 2
    nlines = [max(h.count("\n") + 1 for h in heads)] + [max(c.count("\n") + 1 for c in r) for r in cells]
    char_w = 0.0115 * fontsize            # inches per character
    line_h = 0.021 * fontsize             # inches per text line
    fig_w = widths.sum() * char_w + 0.6
    fig_h = sum(n * line_h + 0.12 for n in nlines) + 0.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    tbl = ax.table(cellText=cells, colLabels=heads, loc="center", cellLoc="left", colWidths=(widths / widths.sum()).tolist(),
                   bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tot = sum(nlines)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_height(nlines[r] / tot)
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#e8eef7")
            cell.set_text_props(weight="bold", va="center")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f7")
    return fig


def load_json(p):
    return json.loads(Path(p).read_text())


def med_iqr_str(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "n/a"
    return f"{np.median(v):.0f} [{np.percentile(v, 25):.0f}, {np.percentile(v, 75):.0f}]"
