"""Plot of the g/Lambda limits, in the common style of the three channels (one plot per category, no category label:
the directory plots/limits/<cat>/ says which category it is)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from tttg.config import LIMIT_PLOT_DIR
from tttg.plotting.style import (EXPECTED_COLOR, FIGSIZE, LIMIT_CHANNEL_COLOR, LIMIT_CHANNEL_TEXT, MASS_XLABEL,
                                 THEORY_COLOR, apply_paper_style, energy_label, save_figure)

apply_paper_style()


def plot_g_limit(g_lim, out_dir=LIMIT_PLOT_DIR, cat=None, stem="g_limit", formats=("pdf",)):
    """Expected 95% CL limit on g_g/Lambda of ONE category: black line, shaded + hatched excluded region above it.

    g_lim    {mass: limit in TeV^-1} (NaN masses are skipped)
    cat      category name, only used for the folder: <out_dir>/<cat>/<stem>.<format> (no folder without it)
    Returns the figure."""
    x = np.array(list(g_lim.keys()), float)
    y = np.array(list(g_lim.values()), float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x, y, "o-", color=EXPECTED_COLOR, lw=2, ms=6, mew=1.5, zorder=3, label="Expected 95% CL")
    ax.fill_between(x, y, y.max() * 10, facecolor=THEORY_COLOR, edgecolor=THEORY_COLOR, alpha=0.25, hatch="///",
                    lw=0, zorder=1, label="Excluded at 95% CL")

    ax.set_xlabel(MASS_XLABEL, fontsize=14)
    ax.set_ylabel(r"$g_{g}/\Lambda$ [TeV$^{-1}$]", fontsize=14)
    ax.set_xlim(x.min() - 100, x.max() + 100)
    ax.set_ylim(0, y.max() * 2)
    energy_label(ax, 0.9, 0.9)
    ax.text(0.9, 0.8, LIMIT_CHANNEL_TEXT, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=LIMIT_CHANNEL_COLOR, ha="right", va="top")
    leg = ax.legend(title="95% CL upper limits", fontsize=12, title_fontproperties={"weight": "bold", "size": 12},
                    framealpha=0.0, loc="upper left", bbox_to_anchor=(0.03, 0.95))
    leg.set_alignment("left")
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.minorticks_on()
    fig.tight_layout()

    folder = Path(out_dir) / cat if cat else Path(out_dir)
    for path in save_figure(fig, folder, stem, formats):
        print(f"[g_limits] saved {path}")
    return fig
