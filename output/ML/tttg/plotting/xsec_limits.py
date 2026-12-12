"""Plot the expected cross-section limits (fb) with the theory curve, in the common style of the three channels.

One plot per category, saved as plots/limits/<cat>/xsec_limit.pdf. The theory curve carries its uncertainty band
(muR, muF, ISR, FSR, PDF in quadrature, see limits.io.signal_theory_rel_unc). The plot carries no category label (the directory
says which category it is); the channel is written in red ("tttg, ttt -> 1l channel").

Command line examples (from the project root):
    python -m tttg.plotting.xsec_limits                              # all categories, with bands
    python -m tttg.plotting.xsec_limits --cats sEFT                  # only S_T < Lambda (the one shown in the paper)
    python -m tttg.plotting.xsec_limits --cats sEFT --no-bands       # no +-1 / +-2 sigma bands
    python -m tttg.plotting.xsec_limits --cats sEFT --no-theory-band # theory curve without its uncertainty band
    python -m tttg.plotting.xsec_limits --cats sEFT --auto-ylim      # data-driven y range instead of the fixed 1 ... 1e4
    python -m tttg.plotting.xsec_limits --limits results/limits_combine.json   # plot the Combine results instead
    python -m tttg.plotting.xsec_limits --formats pdf png --ymin 1 --ymax 1e4
    python -m tttg.plotting.xsec_limits --show                       # also open the figures

From a notebook:
    plot_xsec_limits(limits, xsecs, cats=["sEFT"], bands=False)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from tttg.config import CATS, LIMITS_JSON, LIMIT_PLOT_DIR, MASSES
from tttg.limits.io import load_limits, load_signal_xsecs, signal_theory_rel_unc, xsec_limits
from tttg.plotting.style import (BAND1_COLOR, BAND2_COLOR, EXPECTED_COLOR, FIGSIZE, FS_LABEL, FS_TEXT,
                                 LIMIT_CHANNEL_COLOR, LIMIT_CHANNEL_TEXT, MASS_XLABEL, THEORY_COLOR,
                                 apply_paper_style, energy_label, save_figure)

apply_paper_style()

BAND_NAMES = ("minus2", "minus1", "median", "plus1", "plus2")
YLIM = (1e0, 1e4)          # same range as in the other channels, so that the plots can be compared directly


def _check_cats(cats):
    cats = list(CATS) if cats is None else list(cats)
    unknown = [c for c in cats if c not in CATS]
    if unknown:
        raise ValueError(f"unknown categories {unknown}; choose from {CATS}")
    if not cats:
        raise ValueError("no categories selected")
    return cats


def auto_ylim(values, lo_pad=1.0, legend_frac=0.45):
    """Data-driven log y range: a decade below the lowest point, room above the highest one for the legend."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v) & (v > 0)]
    lo = 10 ** np.floor(np.log10(v.min()))
    span = np.log10(v.max()) - np.log10(lo)
    return lo, 10 ** (np.log10(lo) + span / (1 - legend_frac))


def _draw(ax, cat, bands_data, theory, bands, ylim, theory_rel=None):
    """Draw one category on one axes."""
    masses = np.array(MASSES, dtype=float)
    median = bands_data["median"][cat]
    ok = np.isfinite(median)
    if bands:                                         # a band needs all of its edges
        for b in BAND_NAMES:
            ok &= np.isfinite(bands_data[b][cat])
    if not ok.any():
        print(f"[xsec_limits] {cat}: no valid limits, skipped")
        return False
    x = masses[ok]

    ax.plot(x, median[ok], "o-", color=EXPECTED_COLOR, lw=2, ms=5, zorder=3, mew=1.2, label="Median expected")
    if bands:                                          # wider band first so that the narrower one stays visible
        ax.fill_between(x, bands_data["minus1"][cat][ok], bands_data["plus1"][cat][ok], color=BAND1_COLOR,
                        alpha=0.8, lw=0, zorder=2, label=r"Expected $\pm1\sigma$")
        ax.fill_between(x, bands_data["minus2"][cat][ok], bands_data["plus2"][cat][ok], color=BAND2_COLOR,
                        alpha=0.75, lw=0, zorder=1, label=r"Expected $\pm2\sigma$")
    if theory is not None:
        band_ok = theory_rel is not None and np.all(np.isfinite(theory_rel))
        ax.plot(masses, theory, "-o", color=THEORY_COLOR, lw=2, ms=5, mew=1.2, markerfacecolor="white",
                markeredgecolor=THEORY_COLOR, zorder=3,
                label=r"Theory ($c_{g}/\Lambda = 0.1\,\mathrm{TeV}^{-1}$)")
        if band_ok:                                     # theory uncertainty: sigma * (1 +- relative uncertainty)
            ax.fill_between(masses, theory * (1 - theory_rel), theory * (1 + theory_rel), color=THEORY_COLOR,
                            alpha=0.3, lw=0, zorder=2, label="_theory_band")   # shares the legend entry of the curve

    ax.set_xlabel(MASS_XLABEL)
    ax.set_ylabel(r"$\sigma(pp \to tttg)$ [fb]")
    energy_label(ax, 0.9, 0.9)
    ax.text(0.9, 0.8, LIMIT_CHANNEL_TEXT, transform=ax.transAxes, fontsize=FS_TEXT, fontweight="bold",
            color=LIMIT_CHANNEL_COLOR, ha="right", va="top")

    ax.set_yscale("log")
    ax.set_xlim(MASSES[0] - 100, MASSES[-1] + 100)
    ax.set_ylim(*ylim)
    handles, labels = ax.get_legend_handles_labels()
    if theory is not None and theory_rel is not None and np.all(np.isfinite(theory_rel)):
        band = ax.collections[[c.get_label() for c in ax.collections].index("_theory_band")]
        k = [l.startswith("Theory") for l in labels].index(True)
        handles[k] = (band, handles[k])                       # one legend entry: band behind the curve
    leg = ax.legend(handles, labels, title="95% CL upper limits", title_fontproperties={"weight": "bold"},
                    framealpha=0.0, loc="upper left", bbox_to_anchor=(0.03, 0.95))
    leg.set_alignment("left")
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.set_axisbelow(False)
    ax.minorticks_on()

    shown = np.concatenate([median[ok]] + ([theory] if theory is not None else [])
                           + ([theory * (1 + theory_rel)] if theory is not None and theory_rel is not None else []))
    if shown.min() < ylim[0] or shown.max() > ylim[1]:
        print(f"[xsec_limits] {cat}: WARNING some points are outside the y range {ylim}; use --ymin / --ymax")
    return True


def plot_xsec_limits(limits, xsecs, cats=None, bands=True, theory=True, out_dir=LIMIT_PLOT_DIR, tag="",
                     formats=("pdf",), ylim=YLIM, theory_band=True, auto=False):
    """Plot the expected cross-section limits, one figure per category.

    cats      categories to plot (default: all in config.CATS)
    bands     draw the +-1 / +-2 sigma expected bands
    theory    draw the theory cross section at g/Lambda = 0.1 TeV^-1
    out_dir   folder; the plots go to <out_dir>/<cat>/xsec_limit[_nobands]<tag>.<format>
    tag       text appended to the default file names, e.g. "_combine"
    formats   file formats to write (default: pdf only)
    ylim      (ymin, ymax) of the log axis
    theory_band  draw the theory uncertainty band around the theory curve (needs the coffea file)
    auto      data-driven y range instead of `ylim` (default off: the fixed range is the one of the other channels)

    Returns the list of figures.
    """
    cats = _check_cats(cats)
    names = BAND_NAMES if bands else ("median",)
    bands_data = {b: xsec_limits(limits, xsecs, b, cats=cats) for b in names}
    theory_vals = np.array([xsecs[m] for m in MASSES]) if theory else None
    suffix = ("" if bands else "_nobands") + tag

    figs = []
    for cat in cats:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        theory_rel = None
        if theory_band and theory_vals is not None:
            rel = signal_theory_rel_unc(cat)
            theory_rel = np.array([rel[m] for m in MASSES])
        this_ylim = ylim
        if auto:
            ok = [np.asarray(bands_data[b][cat], float) for b in bands_data]
            rel = 0 if theory_rel is None else theory_rel
            extra = [] if theory_vals is None else [theory_vals * (1 + rel), theory_vals * (1 - rel)]
            this_ylim = auto_ylim(np.concatenate(ok + extra))
        if not _draw(ax, cat, bands_data, theory_vals, bands, this_ylim, theory_rel):
            plt.close(fig)
            continue
        fig.tight_layout()
        for path in save_figure(fig, Path(out_dir) / cat, f"xsec_limit{suffix}", formats):
            print(f"[xsec_limits] saved {path}")
        figs.append(fig)
    return figs


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=None,
                   help="categories to plot (default: all), one plot each")
    p.add_argument("--no-bands", action="store_true", help="do not draw the uncertainty bands")
    p.add_argument("--no-theory", action="store_true", help="do not draw the theory curve")
    p.add_argument("--no-theory-band", action="store_true", help="do not draw the theory uncertainty band")
    p.add_argument("--auto-ylim", action="store_true",
                   help="data-driven y range instead of the fixed --ymin/--ymax (default: fixed, as in the other channels)")
    p.add_argument("--limits", type=Path, default=LIMITS_JSON,
                   help="limits json to plot, e.g. results/limits_combine.json (default: config.LIMITS_JSON)")
    p.add_argument("--formats", nargs="+", default=["pdf"], help="file formats (default: pdf)")
    p.add_argument("--ymin", type=float, default=YLIM[0], help=f"lower y limit (default {YLIM[0]:g})")
    p.add_argument("--ymax", type=float, default=YLIM[1], help=f"upper y limit (default {YLIM[1]:g})")
    p.add_argument("--show", action="store_true", help="open the figures after saving")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tag = "" if args.limits == LIMITS_JSON else f"_{args.limits.stem}"
    plot_xsec_limits(load_limits(args.limits), load_signal_xsecs(), cats=args.cats,
                     bands=not args.no_bands, theory=not args.no_theory, tag=tag,
                     formats=args.formats, ylim=(args.ymin, args.ymax),
                     theory_band=not args.no_theory_band, auto=args.auto_ylim)
    if args.show:
        plt.show()
