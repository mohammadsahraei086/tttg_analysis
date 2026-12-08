"""Compare the expected limits on mu from pyhf (results/limits_pyhf.json) and Combine (results/limits_combine.json).

One figure per category (limits + Combine/pyhf ratio), saved as plots/limits/<cat>/compare_pyhf_combine.pdf, without any
category label in the plot.

    python -m tttg.plotting.compare
    python -m tttg.plotting.compare --pyhf results/limits_pyhf_norm.json --cats sEFT
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from tttg.config import BAND_INDEX, CATS, LIMITS_COMBINE_JSON, LIMITS_JSON, LIMIT_PLOT_DIR, MASSES
from tttg.limits.io import load_limits
from tttg.plotting.style import (EXPECTED_COLOR, MASS_XLABEL, THEORY_COLOR, apply_paper_style, save_figure)

apply_paper_style()


def median_mu(limits, cat):
    """Median expected mu limit per mass (NaN where missing or the fit failed)."""
    out = []
    for m in MASSES:
        entry = limits.get(cat, {}).get(str(m))
        v = np.nan if entry is None else entry["expected"][BAND_INDEX["median"]]
        out.append(v if np.isfinite(v) else np.nan)
    return np.array(out, dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pyhf", default=LIMITS_JSON)
    p.add_argument("--combine", default=LIMITS_COMBINE_JSON)
    p.add_argument("--cats", nargs="+", choices=CATS, default=CATS)
    p.add_argument("--formats", nargs="+", default=["pdf"], help="file formats (default: pdf)")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    pyhf_lim, comb_lim = load_limits(args.pyhf), load_limits(args.combine)
    masses = np.array(MASSES, float)

    print(f"{'cat':10}{'mass':>6}{'pyhf':>10}{'combine':>10}{'combine/pyhf':>14}")
    for cat in args.cats:
        a, c = median_mu(pyhf_lim, cat), median_mu(comb_lim, cat)
        ratio = c / a
        for m, x, y, r in zip(MASSES, a, c, ratio):
            print(f"{cat:10}{m:>6}{x:>10.3g}{y:>10.3g}{r:>14.3f}")

        fig, (top, bot) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})
        top.plot(masses, a, "o--", color=THEORY_COLOR, lw=2, ms=6, label="pyhf")
        top.plot(masses, c, "s-", color=EXPECTED_COLOR, lw=2, ms=6, label="Combine")
        top.set_yscale("log")
        top.set_ylabel(r"Expected 95% CL limit on $\mu$", fontsize=14)
        leg = top.legend(fontsize=12, framealpha=0.0, loc="upper left")
        leg.set_alignment("left")
        bot.plot(masses, ratio, "o-", color=EXPECTED_COLOR, lw=2, ms=5)
        bot.axhline(1, color="gray", lw=1)
        bot.set_ylabel("Combine / pyhf", fontsize=12)
        bot.set_xlabel(MASS_XLABEL, fontsize=14)
        for ax in (top, bot):
            ax.grid(False)
            ax.xaxis.set_major_locator(MultipleLocator(500))
            ax.xaxis.set_minor_locator(MultipleLocator(100))
            ax.minorticks_on()
        plt.setp(top.get_xticklabels(), visible=False)
        for path in save_figure(fig, LIMIT_PLOT_DIR / cat, "compare_pyhf_combine", args.formats):
            print(f"saved {path}")
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
