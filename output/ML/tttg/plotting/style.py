"""Shared matplotlib style of the paper plots (the same style is used in the single-, di- and tri-lepton channels).

Everything that makes the plots look the same lives here: the rcParams (serif STIX fonts, ticks inside on all four
sides, embedded TrueType fonts), the colours of the backgrounds / signals / limit bands, and a few small helpers
(channel label, energy label, saving). Call apply_paper_style() once before drawing; every plotting module of tttg does
that on import.

There is NO category label (noEFT / S_T < Lambda / ...) in any plot: the category is given by the directory the plot is
saved in (plots/<kind>/<cat>/...).
"""
from pathlib import Path

import matplotlib.pyplot as plt

from tttg.config import COM_ENERGY_TEV, LUMINOSITY

# ---- old palettes (still used by the diagnostics and by plotters that were not restyled) --------------------------
CMS_NAMED = {
    "blue": "#3f90da",
    "orange": "#ffa90e",
    "red": "#bd1f01",
    "gray": "#94a4a2",
    "purple": "#832db6",
    "brown": "#a96b59",
    "dark_orange": "#e76300",
    "beige": "#b9ac70",
    "dark_gray": "#717581",
    "light_blue": "#92dadd",
    "cyan": "#17becf",
    "yellow-green": "#bcbd22",
}

CMS_COLORS = ["#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6", "#a96b59",
              "#e76300", "#b9ac70", "#717581", "#92dadd", "#17becf", "#bcbd22"]

# ---- the common style of the three channels -----------------------------------------------------------------------
PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.minor.size": 3, "ytick.minor.size": 3,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
    "pdf.fonttype": 42, "ps.fonttype": 42,        # embed TrueType fonts (journal-friendly)
}

FIGSIZE = (6.4, 5.0)
BG_ALPHA = 0.8
SIG_COLOR = "#0B0C0C"                             # signal line of the NN-output plot
NN_XLABEL = "NN score"
MASS_XLABEL = r"$m_T$ [GeV]"

# ---- channel / energy labels --------------------------------------------------------------------------------------
CHANNEL_NAME = "Single-lepton channel"            # di- / trilepton colleagues: "Dilepton channel" / "Trilepton channel"
CHANNEL_COLOR = "#2507CEF8"                       # NN-output and control plots (RGBA, as in the shared script)
LIMIT_CHANNEL_TEXT = r"$\mathbf{tttg},\ \mathbf{ttt}\to 1\boldsymbol{\ell}$ channel"   # limit plots
LIMIT_CHANNEL_COLOR = "#B22222"
ENERGY_TEXT = rf"$\mathrm{{\sqrt{{s}}}}$ = {COM_ENERGY_TEV:g} TeV, {LUMINOSITY / 1000:g} $\mathrm{{ab}}^{{-1}}$"

# ---- colours ------------------------------------------------------------------------------------------------------
# backgrounds: keys are the keys of config.BACKGROUNDS, colours and stacking order are those of the shared script.
# V+jets exists only in the single-lepton channel, so its colour is NEW (brown): check it with your colleagues.
BKG_COLORS = {
    r"$t\bar{t}$": "#990099",
    r"$VV+VVV+VH$": "#663399",
    r"$t\bar{t}H$": "#00BBFF",
    r"$t\bar{t}Z$": "#0066CC",
    r"$t\bar{t}W$": "#99FF66",
    r"$t\bar{t}t\bar{t}$": "#66CC66",
    r"$tWZ$": "#009999",
    r"$tXj~(X = Z,H)$": "#FF9966",
    r"$tttj$": "#FF7700",
    "V+jets": "#996633",
}

# signals of the control plots (three masses overlaid); other masses fall back to the palette below
SIGNAL_MASS_COLORS = {500: "#FFCC00", 1500: "#006699", 3000: "#FF6699"}
_SIGNAL_FALLBACK = ["#9C27B0", "#2E7D32", "#EF6C00", "#00838F", "#6D4C41"]

# limit plots
EXPECTED_COLOR = "black"
BAND1_COLOR = "#85C77A"
BAND2_COLOR = "#F5D76E"
THEORY_COLOR = "#5790FC"
# variable-importance bars
IMPORTANCE_COLOR = "#1764AB"


def apply_paper_style():
    plt.rcParams.update(PAPER_RC)


def bkg_color(label, index=0):
    """Colour of a background group; unknown groups get a palette colour (and no clash with the fixed ones is checked)."""
    return BKG_COLORS.get(label, CMS_COLORS[index % len(CMS_COLORS)])


def signal_color(mass, index=0):
    """Colour of Signal_<mass> in the control plots."""
    try:
        return SIGNAL_MASS_COLORS[int(mass)]
    except (KeyError, ValueError, TypeError):
        return _SIGNAL_FALLBACK[index % len(_SIGNAL_FALLBACK)]


def channel_label(ax, text=CHANNEL_NAME, color=CHANNEL_COLOR, x=0.05, y=0.93, ha="left"):
    """Bold coloured channel name inside the axes (top left by default)."""
    return ax.text(x, y, text, transform=ax.transAxes, fontsize=14, fontweight="bold", color=color,
                   ha=ha, va="top")


def energy_label(ax, x=0.9, y=0.9, ha="right"):
    return ax.text(x, y, ENERGY_TEXT, transform=ax.transAxes, fontsize=12, ha=ha, va="top")


def save_figure(fig, out_dir, stem, formats=("pdf",), dpi=150):
    """Save `fig` as <out_dir>/<stem>.<fmt> for every format; creates the directory. Returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        paths.append(path)
    return paths


def style_axes(ax):
    """Old helper kept for the diagnostics: thick frame and grid. The paper plots use apply_paper_style() instead."""
    ax.minorticks_on()
    ax.tick_params(axis="both", which="major", labelsize=14, width=2, length=8)
    ax.tick_params(axis="both", which="minor", labelsize=12, width=1.5, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.grid(True, alpha=0.3)


def paper_axes(ax):
    """Minor ticks, no grid: the axes treatment of the shared script."""
    ax.grid(False)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="both")
