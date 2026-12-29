"""NN-output plots: stacked backgrounds + signal, in the common style of the three channels.

* Backgrounds are the groups of config.BACKGROUNDS (same grouping, colours and stacking order as in the limit and in the
  other channels), stacked WITHOUT borders; the signal is a black outline with thin diagonal hatching.
* The plot carries no category label (the plots go to plots/nn_histograms/<cat>/); the channel name is written ABOVE the
  axes on the left and "sqrt(s) = 14 TeV, 3 ab^-1" above the axes on the right (also for normalised plots).
* The y range is automatic from the data. In the normalised stack with a log axis the range is fixed to 1e-3 ... 1e2
  (the same in the other channels), unless --auto-ylim is given.
* Without --normalize the y axis is the (luminosity-weighted) number of events per NN bin.
* --normalize, three modes (--norm-mode), the same as in tttg/plotting/variables.py:
    stack       total background = 1 (composition kept), signal = 1 (sums of the bins)            (default, as in
                the shared script: every background component divided by the sum of all components before stacking)
    process     every process = 1, drawn as its own line (pure shape comparison)
    stack-each  every background group normalised to its own unit area (content / sum(content * width)) and then
                stacked, signal likewise: exactly the normalisation of the original script of this module

Command line examples (from the project root):
    python -m tttg.histograms.plotter --cats sEFT --masses 500 1500 3000
    python -m tttg.histograms.plotter --cats sEFT --normalize                       # total background = 1, signal = 1
    python -m tttg.histograms.plotter --cats sEFT --normalize --norm-mode process   # one line per process
    python -m tttg.histograms.plotter --cats sEFT --normalize --norm-mode stack-each
    python -m tttg.histograms.plotter --cats sEFT --signal-scale 100 --formats pdf png
    python -m tttg.histograms.plotter --cats sEFT --normalize --no-logy             # linear y axis
    python -m tttg.histograms.plotter --cats sEFT --normalize --auto-ylim           # data-driven y range, not the fixed one
"""
import argparse
import math
import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from tttg.config import BACKGROUNDS, CATS, MASSES, NN_HIST_PLOT_DIR
from tttg.plotting.style import (BG_ALPHA, FIGSIZE, NN_XLABEL, SIG_COLOR, apply_paper_style, bkg_color, draw_signal,
                                 legend_rows, paper_axes, save_figure, scale_text, signal_handle, top_labels)

apply_paper_style()

NORM_MODES = ("stack", "process", "stack-each")


# =====================================================================================================
# what is drawn (after scaling / normalisation)
# =====================================================================================================
@dataclass
class NNSpec:
    edges: np.ndarray
    ylabel: str
    stacked: bool
    signal: np.ndarray
    signal_label: str
    backgrounds: list = field(default_factory=list)      # (label, values, colour), in stacking order


def signal_label(name, scale=1.0):
    m = re.fullmatch(r"Signal_(\d+)", name)
    base = rf"Signal ($m_T$ = {m.group(1)} GeV)" if m else name.replace("_", " ")
    return base if scale == 1 else f"{base} {scale_text(scale)}"


def build_spec(hist_info, signal, normalize=False, norm_mode="stack", signal_scale=1.0):
    """NNSpec from a HistInfo (ExtractHistData, normalize=False, MC_BCs=config.BACKGROUNDS).

    The bins are NOT divided by their width in any mode: the NN bins of the limit are equal, and a merged-bin
    histogram is shown as the limit sees it. Only "stack-each" divides by the widths (unit AREA), as the original script.
    """
    if norm_mode not in NORM_MODES:
        raise ValueError(f"unknown norm_mode {norm_mode!r}, choose from {NORM_MODES}")
    edges = np.asarray(hist_info.bins, dtype=float)
    widths = np.diff(edges)
    sig = np.asarray(hist_info.signals[signal], dtype=float)
    groups = [(g, np.asarray(v, dtype=float)) for g, v in hist_info.backgrounds.items()]
    by_area = normalize and norm_mode == "stack-each"

    def unit(v):                                          # normalisation factor of one histogram
        t = (v * widths).sum() if by_area else v.sum()
        return 1.0 / t if t > 0 else 1.0

    if not normalize:
        scale = float(signal_scale)
        bk = [(g, v) for g, v in groups]
        sg = sig * scale
    else:
        scale = 1.0
        tot = sum(v.sum() for _, v in groups)
        if norm_mode == "stack":
            f_tot = 1.0 / tot if tot > 0 else 1.0
            bk = [(g, v * f_tot) for g, v in groups]
        else:
            bk = [(g, v * unit(v)) for g, v in groups]
        sg = sig * unit(sig)

    return NNSpec(edges=edges, ylabel="Normalized distribution" if normalize else "Events",
                  stacked=not (normalize and norm_mode == "process"), signal=sg,
                  signal_label=signal_label(signal, scale),
                  backgrounds=[(g, v, bkg_color(g, i)) for i, (g, v) in enumerate(bk)])


# =====================================================================================================
# drawing
# =====================================================================================================
def _ylim(spec, logy, ymin, ymax, legend_rows):
    """y range: the legend (upper right) must not hide the data (the channel label is above the axes)."""
    if spec.stacked:
        tot = sum(v for _, v, _ in spec.backgrounds) if spec.backgrounds else np.zeros_like(spec.signal)
        parts = [tot, spec.signal]
    else:
        parts = [v for _, v, _ in spec.backgrounds] + [spec.signal]
    top = max(float(p.max()) for p in parts)
    frac = min(0.6, 0.075 * legend_rows + 0.04)           # share of the axes height taken by the legend (small font)
    if not logy:
        return (ymin if ymin is not None else 0.0), (ymax if ymax is not None else top / (1 - frac))
    pos = np.concatenate([p[p > 0] for p in parts])
    floor = ymin if ymin is not None else 10 ** math.floor(math.log10(max(pos.min(), top * 1e-7)))
    hi = ymax if ymax is not None else 10 ** ((math.log10(top) - frac * math.log10(floor)) / (1 - frac))
    return floor, hi


def draw(spec, logy=True, ymin=None, ymax=None):
    edges = spec.edges
    fig, ax = plt.subplots(figsize=FIGSIZE)

    ncol = 2
    lo, hi = _ylim(spec, logy, ymin, ymax, legend_rows(len(spec.backgrounds) + 1, 0, ncol))
    handles, labels = [], []
    if spec.stacked:
        cum = np.zeros(len(edges) - 1)
        for label, v, color in spec.backgrounds:        # no borders around / between the stacked backgrounds
            handles.append(ax.stairs(cum + v, edges, baseline=cum, fill=True, facecolor=color, alpha=BG_ALPHA,
                                     edgecolor="none", linewidth=0))
            labels.append(label)
            cum = cum + v
        # legend order = order of config.BACKGROUNDS (bottom of the stack first), as in the reference figure
        draw_signal(ax, spec.signal, edges, baseline=lo if logy else 0.0)   # black outline, thin diagonal hatching
        s_handle = signal_handle()
    else:                                                  # one unit-area line per process
        for label, v, color in spec.backgrounds:
            handles.append(ax.stairs(v, edges, color=color, linewidth=1.5))
            labels.append(label)
        s_handle = ax.stairs(spec.signal, edges, color=SIG_COLOR, linewidth=1.5, linestyle="--")

    if logy:
        ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(NN_XLABEL)
    ax.set_ylabel(spec.ylabel)
    ax.set_title("")

    # channel name above the axes on the left, "sqrt(s) = 14 TeV, 3 ab^-1" above the axes on the right
    top_labels(ax)
    # ONE legend: the signal first ("Signal (m_T = 500 GeV)"), then the backgrounds in the order of config.BACKGROUNDS
    leg = ax.legend([s_handle] + handles, [spec.signal_label] + labels, loc="upper right",
                    bbox_to_anchor=(0.995, 0.985), ncol=ncol, frameon=False, columnspacing=0.8, handlelength=1.2,
                    handletextpad=0.4, labelspacing=0.2)
    leg.set_alignment("left")
    paper_axes(ax)
    fig.tight_layout()
    return fig


def file_stem(signal, normalize, norm_mode, tag=""):
    stem = signal
    if normalize:
        stem += "_normalized" + ("" if norm_mode == "stack" else f"_{norm_mode.replace('-', '')}")
    return stem + tag


# =====================================================================================================
# command line
# =====================================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=CATS)
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=MASSES)
    p.add_argument("--normalize", action="store_true", help="normalise (see --norm-mode); default: events per bin")
    p.add_argument("--norm-mode", choices=NORM_MODES, default="stack",
                   help="stack: total background = 1, composition kept, signal = 1 (default); process: every "
                        "process = 1 as separate lines; stack-each: every background normalised to unit area on its "
                        "own and then stacked, like the original script")
    p.add_argument("--signal-scale", type=float, default=1.0,
                   help="signal multiplication factor (ignored with --normalize)")
    p.add_argument("--logy", action=argparse.BooleanOptionalAction, default=True,
                   help="logarithmic y axis (default on; --no-logy for a linear axis)")
    p.add_argument("--ymin", type=float, default=None, help="lower y limit (default: automatic)")
    p.add_argument("--ymax", type=float, default=None, help="upper y limit (default: automatic)")
    p.add_argument("--auto-ylim", action="store_true",
                   help="data-driven y range also for the normalised stack with a log axis, instead of the fixed "
                        "1e-3 ... 1e2 range that the other channels use (default: fixed range, as before)")
    p.add_argument("--formats", nargs="+", default=["pdf"], help="file formats (default: pdf)")
    p.add_argument("--tag", default="", help="text appended to the file names")
    args = p.parse_args()

    # imported here: they need torch / coffea, the drawing code above does not
    from tttg.data.features import PrepareFeaturesForTraning
    from tttg.histograms.extractor import ExtractHistData
    from tttg.histograms.nn_histograms import get_histograms

    dataset = PrepareFeaturesForTraning()
    for cat in args.cats:
        for m in args.masses:
            name = f"Signal_{m}"
            hists = get_histograms(m, dataset.get_folds_with_sample(signal=name, cat=cat), cat)
            hd = ExtractHistData(hists, normalize=False).extract_hist_info(
                MC_BCs=BACKGROUNDS, signals=[name], syst=False)
            spec = build_spec(hd, name, args.normalize, args.norm_mode, args.signal_scale)
            ymin, ymax = args.ymin, args.ymax
            if args.normalize and args.norm_mode == "stack" and args.logy and not args.auto_ylim:   # fixed range of the other channels
                ymin = 1e-3 if ymin is None else ymin
                ymax = 1e2 if ymax is None else ymax
            fig = draw(spec, logy=args.logy, ymin=ymin, ymax=ymax)
            stem = file_stem(name, args.normalize, args.norm_mode, args.tag)
            for path in save_figure(fig, NN_HIST_PLOT_DIR / cat, stem, args.formats, dpi=300):
                print(f"[{cat}] {name} -> {path}")
            plt.close(fig)


if __name__ == "__main__":
    main()
