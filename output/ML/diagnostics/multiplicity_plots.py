"""Jet / b-jet multiplicity plots with integer bins, made from output["features"] (no analysis.py rerun).

    python -m diagnostics.multiplicity_plots --cats sEFT
    python -m diagnostics.multiplicity_plots --cats sEFT --masses 500 1500 3000 --formats pdf png

Run from the project root. Read-only for tttg/ (it only imports the drawing code of tttg.plotting.variables).
The arrays "njets" / "nbjets" of output["features"][cat][sample] are histogrammed here with one bin per
integer value (integer edges: the bin [8, 9) holds 8 jets). Events above the last bin are dropped unless
--overflow is given (then they are folded into it). Weights are the nominal
xsec * lumi / N_gen of the coffea metadata (use="all": every selected event). Backgrounds come from noEFT,
signals from <cat>, as in the training and the limits. Signal systematic bands are not drawn.
Output: plots/diagnostics/variables/<cat>/<variable>[_normalized].<format>
(the variable names jets_multiplicity / bjets_multiplicity give the same x-axis labels as before).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator
from coffea.util import load

from tttg.config import BACKGROUNDS, CATS, COFFEA_OUTPUT, LUMINOSITY, MASSES, PLOT_DIR
from tttg.histograms.variables import Hist1D, SignalHist, VariableData
from tttg.plotting.style import save_figure
from tttg.plotting.variables import build_spec, draw

# variable name (config.VARIABLE_LABELS) -> (feature array, first integer, last integer)
VARIABLES = {
    "jets_multiplicity": ("njets", 8, 16),
    "bjets_multiplicity": ("nbjets", 2, 8),
}


def weighted_hist(values, weight, lo, hi, overflow=False):
    """One unit-width bin per integer value lo..hi (edges lo, lo+1, ..., hi+1; the bin [k, k+1) holds N = k).
    Values above hi are dropped, or folded into the last bin with overflow=True. Returns (sum w, sum w^2)."""
    v = np.asarray(values, dtype=float)
    v = np.minimum(v, hi) if overflow else v[v <= hi]
    edges = np.arange(lo, hi + 2, dtype=float)
    w = np.full(len(v), weight)
    return (np.histogram(v, edges, weights=w)[0], np.histogram(v, edges, weights=w ** 2)[0])


def sample_hist(output, cat, sample, feature, lo, hi, overflow=False):
    f = output["features"][cat].get(sample)
    if f is None or feature not in f:
        return None
    meta = output["metadata"][sample]
    weight = meta["xsec"] * LUMINOSITY / meta["nevents"]
    return weighted_hist(f[feature].value, weight, lo, hi, overflow)


def load_multiplicity(output, cat, var, signals, overflow=False):
    feature, lo, hi = VARIABLES[var]
    data = VariableData(var=var, cat=cat, edges=np.arange(lo, hi + 2, dtype=float))
    for label, samples in BACKGROUNDS.items():
        vals = var_ = None
        for s in samples:
            h = sample_hist(output, "noEFT", s, feature, lo, hi, overflow)
            if h is None:
                data.missing.append(f"noEFT/{feature}/{s}")
                continue
            vals = h[0] if vals is None else vals + h[0]
            var_ = h[1] if var_ is None else var_ + h[1]
        if vals is not None:
            data.backgrounds[label] = Hist1D(vals, var_)
    for sig in signals:
        h = sample_hist(output, cat, sig, feature, lo, hi, overflow)
        if h is None:
            raise KeyError(f"features/{cat}/{sig}/{feature} not found")
        data.signals[sig] = SignalHist(h[0], h[1], None)      # no variations -> no systematic band
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=["sEFT"])
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=[500, 1500, 3000])
    p.add_argument("--variables", nargs="+", choices=list(VARIABLES), default=list(VARIABLES))
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm-mode", choices=["stack", "process", "stack-each"], default="stack")
    p.add_argument("--overflow", action="store_true",
                   help="fold events above the last bin (N_j > 16, N_b > 8) into it; default: off, they are dropped")
    p.add_argument("--logy", action="store_true")
    p.add_argument("--formats", nargs="+", default=["pdf"])
    p.add_argument("--out", default=PLOT_DIR / "diagnostics" / "variables")
    a = p.parse_args()

    output = load(str(COFFEA_OUTPUT))
    signals = [f"Signal_{m}" for m in a.masses]
    for cat in a.cats:
        for var in a.variables:
            data = load_multiplicity(output, cat, var, signals, a.overflow)
            if data.missing:
                print(f"[{cat}] {var}: samples not found: {sorted(set(data.missing))}")
            spec = build_spec(data, a.normalize, a.norm_mode)
            fig = draw(spec, logy=a.logy)
            ax = fig.axes[0]
            _, lo, hi = VARIABLES[var]
            ax.set_xticks(np.arange(lo, hi + 2))                # integer bin edges
            ax.xaxis.set_minor_locator(NullLocator())
            stem = var + ("_log" if a.logy else "") + ("_normalized" if a.normalize else "")
            for path in save_figure(fig, a.out / cat if hasattr(a.out, "joinpath") else f"{a.out}/{cat}",
                                    stem, a.formats, dpi=300):
                print(f"[{cat}] {var} -> {path}")
            plt.close(fig)


if __name__ == "__main__":
    main()