"""Publication-style plots of the input variables: stacked backgrounds + signal(s).

Reads output["hists"][cat][variable][sample] of the coffea file. Those histograms are already weighted
(xsec * luminosity / N_gen), so no weight is applied here.

* Backgrounds are grouped and labelled exactly like config.BACKGROUNDS (LaTeX labels, same sample lists).
* Backgrounds have no systematics: the hatched band is the MC statistical uncertainty (sqrt(sum w^2)).
* Signals carry the theory systematics (muR, muF, ISR, FSR, PDF). The band around each signal line is
  MC-stat (+) theory systematics in quadrature.
* --signal-scale multiplies the signal(s) so that they are visible; the factor is written in the legend.
* --exclude-syst fsr [isr pdf muR muF]: leave these signal systematics out of the signal band.
* y axis: plain (weighted) events per bin, no division by the bin width ("Normalized events" with --normalize).
* x-axis labels come from config.VARIABLE_LABELS only (LaTeX), never from the histogram axis.
* --normalize, three modes (--norm-mode); the signal band then shows the SHAPE-only systematics:
    stack       total background = 1 (composition kept), every signal = 1                (default)
    process     every process = 1, drawn as its own line (pure shape comparison)
    stack-each  every background group normalised to its own unit area (content / sum(content * width))
                and then stacked, signals likewise: exactly the normalisation of the original script

Command line examples (from the project root):
    python -m tttg.plotting.variables                                   # all variables, all cats, Signal_500
    python -m tttg.plotting.variables --cats noEFT --masses 500 1500 --signal-scale 100
    python -m tttg.plotting.variables --variables lepton_pt met_pt --logy --ratio --signal-scale 1000 100
    python -m tttg.plotting.variables --normalize                       # normalised stack + normalised signal
    python -m tttg.plotting.variables --normalize --norm-mode process   # shape comparison, one line per process
    python -m tttg.plotting.variables --normalize --norm-mode stack-each  # like the original script
    python -m tttg.plotting.variables --exclude-syst fsr --signal-scale 100
    python -m tttg.plotting.variables --list                            # show the variables and their labels
"""
from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tttg.config import (BACKGROUNDS, CAT_LABELS, CATS, COFFEA_OUTPUT, COM_ENERGY_TEV, LUMINOSITY, MASSES,
                         VARIABLE_LABELS, VARIABLE_PLOT_DIR)
from tttg.histograms.variables import (SIGNAL_SOURCES, VariableData, list_variables, load_variable,
                                       signal_systematics)
from tttg.plotting.style import CMS_COLORS

CHANNEL_LABEL = "1 lepton"                     # written in the legend title together with the category
SIGNAL_LINESTYLES = ["-", "--", "-.", ":"]     # signals are black; several signals differ by line style

RC = {
    "font.size": 14, "axes.linewidth": 1.4, "axes.labelsize": 17, "legend.fontsize": 10.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 7, "ytick.major.size": 7, "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "hatch.linewidth": 0.9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
}


# =====================================================================================================
# labels
# =====================================================================================================
_missing_labels: set[str] = set()


def variable_label(var: str) -> str:
    """x-axis label from config.VARIABLE_LABELS (the labels stored in the coffea histograms are not used)."""
    if var in VARIABLE_LABELS:
        return VARIABLE_LABELS[var]
    if var not in _missing_labels:
        _missing_labels.add(var)
        print(f"[variables] WARNING: no LaTeX label for {var!r} in config.VARIABLE_LABELS, using the plain name")
    return var.replace("_", " ")


def signal_label(name: str, scale: float) -> str:
    m = re.fullmatch(r"Signal_(\d+)", name)
    base = rf"Signal $m={m.group(1)}$ GeV" if m else name.replace("_", " ")
    if scale == 1:
        return base
    if scale >= 1e4:
        mant, exp = f"{scale:.3e}".split("e")
        mant = f"{float(mant):g}"
        fac = rf"10^{{{int(exp)}}}" if mant == "1" else rf"{mant}\times10^{{{int(exp)}}}"
        return rf"{base} ($\times {fac}$)"
    return rf"{base} ($\times${scale:g})"


# =====================================================================================================
# plot specification (everything that is drawn, after scaling / normalisation)
# =====================================================================================================
@dataclass
class SignalLine:
    label: str
    values: np.ndarray
    err: np.ndarray                 # stat (+) syst, same scaling as values
    scale: float = 1.0              # the S/B panel divides it out again
    color: str = "black"
    ls: str = "-"


@dataclass
class PlotSpec:
    edges: np.ndarray
    xlabel: str
    ylabel: str
    stacked: bool
    normalized: bool = False
    band_label: str = ""
    backgrounds: list[tuple[str, np.ndarray, str]] = field(default_factory=list)   # label, values, colour
    bkg_total: np.ndarray | None = None
    bkg_err: np.ndarray | None = None           # MC stat of the total background (None: not available)
    signals: list[SignalLine] = field(default_factory=list)
    scaled: bool = False


def _bkg_colors(groups: list[str]) -> dict[str, str]:
    """Colour per group, fixed by the position in config.BACKGROUNDS (same colour in every plot)."""
    keys = list(BACKGROUNDS)
    return {g: CMS_COLORS[keys.index(g) % len(CMS_COLORS)] if g in keys else CMS_COLORS[i % len(CMS_COLORS)]
            for i, g in enumerate(groups)}


def build_spec(data: VariableData, normalize: bool = False, norm_mode: str = "stack",
               signal_scales: list[float] | None = None, sort_by_yield: bool = False,
               exclude_syst: tuple[str, ...] = ()) -> PlotSpec:
    """Everything that is drawn. Bin contents are plain (weighted) events per bin, no division by bin width.

    norm_mode (only with normalize=True):
      "stack"      total background = 1 (composition kept), every signal = 1 (sum of the bins)
      "process"    every process = 1, drawn as separate lines (no stack)
      "stack-each" like the original script: every background group is normalised on its own to unit AREA
                   (content / sum(content * bin width)) and the groups are then stacked; signals likewise
    """
    if norm_mode not in ("stack", "process", "stack-each"):
        raise ValueError(f"unknown norm_mode {norm_mode!r}")
    sigs = list(data.signals)
    scales = list(signal_scales or [1.0])
    if len(scales) == 1:
        scales = scales * len(sigs)
    if len(scales) != len(sigs):
        raise ValueError(f"--signal-scale: give 1 value or one per signal ({len(sigs)}), got {len(scales)}")
    if normalize:
        scales = [1.0] * len(sigs)

    widths = np.diff(data.edges)
    by_area = normalize and norm_mode == "stack-each"

    def unit(v):                                    # normalisation factor of one histogram
        t = (v * widths).sum() if by_area else v.sum()
        return 1.0 / t if t > 0 else 1.0

    groups = list(data.backgrounds)
    if sort_by_yield:
        groups.sort(key=lambda g: data.backgrounds[g].values.sum())
    colors = _bkg_colors(groups)
    spec = PlotSpec(edges=data.edges, xlabel=variable_label(data.var),
                    ylabel="Normalized events" if normalize else "Events",
                    stacked=not (normalize and norm_mode == "process"), normalized=normalize,
                    scaled=any(s != 1 for s in scales))

    # ---- backgrounds
    tot_all = sum(data.backgrounds[g].values.sum() for g in groups) if groups else 0.0
    have_var = bool(groups) and all(data.backgrounds[g].variances is not None for g in groups)
    bvals, bvars = [], []
    for g in groups:
        h = data.backgrounds[g]
        if not normalize:
            f = 1.0
        elif norm_mode == "stack":
            f = 1.0 / tot_all if tot_all > 0 else 1.0
        else:
            f = unit(h.values)
        bvals.append(h.values * f)
        bvars.append(None if h.variances is None else h.variances * f * f)
    for g, v in zip(groups, bvals):
        spec.backgrounds.append((g, v, colors[g]))
    if groups and spec.stacked:
        spec.bkg_total = sum(bvals)
        if have_var:
            spec.bkg_err = np.sqrt(sum(bvars))

    # ---- signals
    has_syst = False
    for i, (name, scale) in enumerate(zip(sigs, scales)):
        sg = data.signals[name]
        stat2 = np.zeros_like(sg.values) if sg.variances is None else sg.variances.copy()
        f = unit(sg.values) if normalize else 1.0
        vals = sg.values * f
        syst = signal_systematics(sg, normalize=normalize, widths=widths if by_area else None,
                                  exclude=exclude_syst)["total"]
        has_syst |= bool(sg.variations) and len(set(SIGNAL_SOURCES) - set(exclude_syst)) > 0
        err = np.sqrt(stat2 * f * f + syst ** 2)
        spec.signals.append(SignalLine(
            label=signal_label(name, scale), values=vals * scale, err=err * scale,
            scale=scale, ls=SIGNAL_LINESTYLES[i % len(SIGNAL_LINESTYLES)]))
    kind = "shape" if normalize else "theory"
    spec.band_label = rf"Signal stat. $\oplus$ {kind} unc." if has_syst else "Signal stat. unc."
    return spec


# =====================================================================================================
# drawing
# =====================================================================================================
def _legend_rows(n_entries: int, ncol: int) -> int:
    return math.ceil(n_entries / ncol)


def _set_ylim(ax, spec: PlotSpec, logy: bool, ymin: float | None, rows: int) -> float:
    """Set the y range, leaving room at the top for the legend (`rows` lines of text). Returns the lower limit."""
    tops, lows = [], []
    if spec.bkg_total is not None:
        e = spec.bkg_err if spec.bkg_err is not None else 0.0
        tops.append((spec.bkg_total + e).max())
        lows.append(spec.bkg_total)
    else:
        for _, v, _ in spec.backgrounds:
            tops.append(v.max())
            lows.append(v)
    for s in spec.signals:
        tops.append((s.values + s.err).max())
        lows.append(s.values)
    ymax = max(tops) if tops else 1.0
    pos = np.concatenate([np.asarray(a)[np.asarray(a) > 0] for a in lows]) if lows else np.array([])
    frac = min(0.6, 0.065 * rows + 0.05)            # share of the axes height taken by the legend
    if not logy:
        floor = ymin or 0.0
        ax.set_ylim(floor, ymax / (1 - frac))
        return floor
    # log: lowest positive content, but never more than 6 decades below the maximum
    floor = ymin or 10 ** math.floor(math.log10(max(pos.min() if pos.size else 1e-3, ymax * 1e-6)))
    hi = (math.log10(ymax) - frac * math.log10(floor)) / (1 - frac)
    ax.set_yscale("log")
    ax.set_ylim(floor, 10 ** hi)
    return floor


def draw(spec: PlotSpec, cat: str, logy: bool = False, ratio: bool = False, ymin: float | None = None,
         exp_label: str = "") -> plt.Figure:
    edges = spec.edges
    if ratio and not spec.stacked:
        ratio = False
    if ratio and spec.normalized:
        ratio = False                                # S/B of unit-area histograms has no meaning
    with plt.rc_context(RC):
        if ratio:
            fig, (ax, rax) = plt.subplots(2, 1, figsize=(7.4, 7.4), sharex=True,
                                          gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.06})
        else:
            fig, ax = plt.subplots(figsize=(7.4, 5.9))
            rax = None

        n_entries = (len(spec.backgrounds) + (spec.bkg_err is not None) + len(spec.signals)
                     + bool(spec.signals))
        ncol = 3 if n_entries > 8 else 2
        floor = _set_ylim(ax, spec, logy, ymin, _legend_rows(n_entries, ncol) + 1)   # +1: legend title
        lowclip = floor if logy else 0.0

        handles, labels = [], []
        # ---- backgrounds
        if spec.stacked:
            cum = np.zeros(len(edges) - 1)
            for name, v, c in spec.backgrounds:
                h = ax.stairs(cum + v, edges, baseline=cum, fill=True, facecolor=c, edgecolor="black",
                              linewidth=0.5, label=name)
                handles.append(h)
                labels.append(name)
                cum = cum + v
            handles, labels = handles[::-1], labels[::-1]           # legend: top of the stack first
            if spec.bkg_err is not None:
                band = ax.stairs(spec.bkg_total + spec.bkg_err, edges,
                                 baseline=np.clip(spec.bkg_total - spec.bkg_err, lowclip, None), fill=True,
                                 facecolor="none", edgecolor="0.25", hatch="/////", linewidth=0)
                handles.append(band)
                labels.append("Bkg. MC stat. unc.")
        else:                                                         # one unit-area line per process
            for name, v, c in spec.backgrounds:
                h = ax.stairs(v, edges, color=c, linewidth=2.0, label=name)
                handles.append(h)
                labels.append(name)

        # ---- signals (line + uncertainty band)
        for s in spec.signals:
            ax.stairs(s.values + s.err, edges, baseline=np.clip(s.values - s.err, lowclip, None), fill=True,
                      color=s.color, alpha=0.22, linewidth=0)
            line = ax.stairs(s.values, edges, color=s.color, linestyle=s.ls, linewidth=2.2)
            handles.append(line)
            labels.append(s.label)
        if spec.signals:
            handles.append(Patch(facecolor="black", alpha=0.22, linewidth=0))
            labels.append(spec.band_label)

        # ---- axes, legend
        ax.set_xlim(edges[0], edges[-1])
        ax.minorticks_on()
        ax.set_ylabel(spec.ylabel)
        title = f"{CHANNEL_LABEL}, {CAT_LABELS.get(cat, cat)}"
        ax.legend(handles, labels, loc="upper right", ncol=ncol, frameon=False, title=title,
                  title_fontsize=12, columnspacing=0.9, handlelength=1.3, handletextpad=0.5,
                  labelspacing=0.25, borderaxespad=0.3)

        # ---- header: experiment label (left), luminosity / energy (right)
        ax.text(1.0, 1.012, rf"{LUMINOSITY / 1000:g} ab$^{{-1}}$ ($\sqrt{{s}} = {COM_ENERGY_TEV:g}$ TeV)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=14)
        if exp_label:
            cms = ax.text(0.0, 1.012, "CMS", transform=ax.transAxes, ha="left", va="bottom",
                          fontsize=18, fontweight="bold")
            ax.annotate(exp_label, xy=(1, 0), xycoords=cms, xytext=(6, 0), textcoords="offset points",
                        ha="left", va="bottom", fontsize=14, style="italic")

        # ---- optional S/B panel
        if rax is not None:
            btot = sum(v for _, v, _ in spec.backgrounds)
            curves = []
            for s_ in spec.signals:
                with np.errstate(divide="ignore", invalid="ignore"):
                    sb = np.where(btot > 0, s_.values / s_.scale / btot, np.nan)
                    err = np.where(btot > 0, s_.err / s_.scale / btot, np.nan)
                curves.append((s_, sb, err))
            pos = np.concatenate([sb[np.isfinite(sb) & (sb > 0)] for _, sb, _ in curves]) if curves else np.array([])
            lo = 1e-3
            if pos.size:
                lo, hi = 10 ** math.floor(math.log10(pos.min())), 10 ** math.ceil(math.log10(pos.max()))
                hi = hi if hi > lo else lo * 10
                lo = max(lo, hi * 1e-6)
            rax.set_yscale("log")
            if pos.size:
                rax.set_ylim(lo, hi)
            for s_, sb, err in curves:
                rax.stairs(sb, edges, color=s_.color, linestyle=s_.ls, linewidth=2.0)
                rax.stairs(sb + err, edges, baseline=np.clip(sb - err, lo, None), fill=True, color=s_.color,
                           alpha=0.22, linewidth=0)
            rax.set_ylabel("S/B", ha="center")
            rax.set_xlabel(spec.xlabel, ha="right", x=1.0)
            rax.minorticks_on()
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel(spec.xlabel, ha="right", x=1.0)
    return fig


# =====================================================================================================
# command line
# =====================================================================================================
def print_yields(data: VariableData, label: str) -> None:
    print(f"\n[{label}] yields (sum of the bins, luminosity-weighted events)")
    tot = 0.0
    for g, h in data.backgrounds.items():
        print(f"  {g:28s}{h.values.sum():14.4g}")
        tot += h.values.sum()
    print(f"  {'TOTAL background':28s}{tot:14.4g}")
    for s, h in data.signals.items():
        print(f"  {s:28s}{h.values.sum():14.4g}")
    print()


def run(output, args) -> None:
    groups = BACKGROUNDS
    signals = [f"Signal_{m}" for m in args.masses]
    used = [x for x in SIGNAL_SOURCES if x not in args.exclude_syst] if not args.no_syst else []
    print(f"signal systematics in the band: {used or 'none (MC stat only)'}")
    for cat in args.cats:
        if cat not in output["hists"]:
            print(f"[{cat}] not in the coffea file, skipped")
            continue
        variables = args.variables or list_variables(output, cat)
        out_dir = (args.out / cat)
        out_dir.mkdir(parents=True, exist_ok=True)
        printed = False
        for var in variables:
            try:
                data = load_variable(output, cat, var, groups, signals, bkg_cat=args.bkg_cat, rebin=args.rebin,
                                     overflow=args.overflow, with_syst=not args.no_syst)
            except (KeyError, ValueError) as err:
                print(f"[{cat}] {var}: skipped ({err})")
                continue
            if args.list:
                print(f"  {var:28s} {variable_label(var)}")
                continue
            if not printed:
                print_yields(data, cat)
                if data.missing:
                    print(f"  samples not found: {sorted(set(data.missing))}\n")
                printed = True
            spec = build_spec(data, args.normalize, args.norm_mode, args.signal_scale, args.sort_by_yield,
                              tuple(args.exclude_syst))
            fig = draw(spec, cat, logy=args.logy, ratio=args.ratio, ymin=args.ymin, exp_label=args.cms_label)
            stem = var + ("_log" if args.logy else "") + ("_normalized" if args.normalize else "") + args.tag
            with plt.rc_context(RC):                 # fonttype / bbox / dpi must be active when saving
                for fmt in args.formats:
                    fig.savefig(out_dir / f"{stem}.{fmt}", bbox_inches="tight", dpi=300)
            plt.close(fig)
            print(f"[{cat}] {var} -> {out_dir / stem}.{{{','.join(args.formats)}}}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coffea", default=COFFEA_OUTPUT, help="coffea file (default: config.COFFEA_OUTPUT)")
    p.add_argument("--cats", nargs="+", choices=CATS, default=CATS)
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=[500], help="signals to draw")
    p.add_argument("--variables", nargs="+", default=["ht_jets"],  help="only these variables (default: all in the file)")
    p.add_argument("--signal-scale", nargs="+", type=float, default=[3e3],
                   help="signal multiplication factor: one value for all signals or one per --masses entry; "
                        "ignored with --normalize")
    p.add_argument("--normalize", action="store_true", help="normalise to unit area (see --norm-mode)")
    p.add_argument("--norm-mode", choices=["stack", "process", "stack-each"], default="stack",
                   help="stack: total background = 1, composition kept (default); process: every process = 1, drawn "
                        "as separate lines; stack-each: every background normalised to unit area on its own and then "
                        "stacked, exactly like the original plotting script")
    p.add_argument("--logy", action="store_true", help="logarithmic y axis")
    p.add_argument("--ymin", type=float, help="lower y limit (default: 0, or automatic with --logy)")
    p.add_argument("--ratio", action="store_true", help="add an S/B panel (signal is NOT scaled there)")
    p.add_argument("--rebin", type=int, default=1, help="merge N adjacent bins")
    p.add_argument("--overflow", action="store_true", help="add under/overflow to the first/last bin")
    p.add_argument("--sort-by-yield", action="store_true",
                   help="stack the smallest background at the bottom (default: order of config.BACKGROUNDS)")
    p.add_argument("--bkg-cat", choices=["noEFT", "same"], default="noEFT",
                   help="category the backgrounds are read from (default noEFT, as in training and limits)")
    canon = {x.lower(): x for x in SIGNAL_SOURCES}
    p.add_argument("--exclude-syst", nargs="+", default=[], metavar="SRC",
                   type=lambda x: canon[x.lower()] if x.lower() in canon else p.error(
                       f"--exclude-syst: unknown source {x!r}, choose from {list(SIGNAL_SOURCES)}"),
                   help=f"signal systematics left out of the band, any of {list(SIGNAL_SOURCES)} (e.g. --exclude-syst fsr)")
    p.add_argument("--no-syst", action="store_true", help="signal band = MC stat only (all systematics off)")
    p.add_argument("--cms-label", default="", help='e.g. "Phase-2 Simulation Preliminary" (bold CMS is added)')
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--out", type=__import__("pathlib").Path, default=VARIABLE_PLOT_DIR)
    p.add_argument("--tag", default="", help="text appended to the file names")
    p.add_argument("--list", action="store_true", help="only list the variables and their x-axis labels")
    args = p.parse_args()

    from coffea.util import load
    run(load(str(args.coffea)), args)


if __name__ == "__main__":
    main()