"""Signal theory uncertainty of the WHOLE signal (one number per source and mass), from the NN-output histograms.

    python -m diagnostics.signal_syst_table --cats sEFT
    python -m diagnostics.signal_syst_table --cats sEFT --masses 500 1500 3000

Run from the project root. Read-only for tttg/. For every mass it uses the same histograms as the limit
(nn_histograms.get_histograms + ExtractHistData) and prints two numbers per source, in %:

  rate  total yield (sum of all NN bins) of the up/down histograms against the nominal one:
        0.5 * (|N_up - N| + |N - N_down|) / N ; PDF: RMS of the 100 replica totals / N.
        This is the change of the expected signal yield (includes the cross-section ratio of the weights).
  fit   yield-weighted mean of the per-bin relative uncertainty, sum_b N_b delta_b / sum_b N_b: the "rbar" that
        pyhf_limits.build_model uses as the normalisation part of the nuisance. >= rate, because it also
        counts events that move between NN bins (shape).

"total" = the five sources added in quadrature. Writes results/diagnostics/signal_syst_<cat>.csv and a LaTeX
table body (signal_syst_<cat>.tex, rate numbers).
"""
import argparse
import csv

import numpy as np

from tttg.config import BACKGROUNDS, CATS, MASSES, RESULTS_DIR
from tttg.data.features import PrepareFeaturesForTraning
from tttg.histograms.extractor import ExtractHistData
from tttg.histograms.nn_histograms import get_histograms
from tttg.histograms.variables import ISR_FSR_NOMINAL, ISR_FSR_VARIATIONS, PDF_VARIATIONS, SCALE_VARIATIONS

SOURCES = ["muR", "muF", "isr", "fsr", "pdf"]
KEY = {"muR": "mur_unc", "muF": "muf_unc", "isr": "isr_unc", "fsr": "fsr_unc", "pdf": "pdf_unc"}
PRETTY = {"muR": r"$\mu_R$", "muF": r"$\mu_F$", "isr": "ISR", "fsr": "FSR", "pdf": "PDF", "total": "Total"}


def rate_uncertainties(h):
    """Relative change of the total signal yield per source (fraction)."""
    tot = lambda v: float(h[{"variation": v}].values().sum())      # noqa: E731
    out = {}
    pairs = {**SCALE_VARIATIONS, **ISR_FSR_VARIATIONS}
    for s, (up, dn) in pairs.items():
        nom = tot(ISR_FSR_NOMINAL if s in ISR_FSR_VARIATIONS else "Nominal")
        out[s] = 0.5 * (abs(tot(up) - nom) + abs(nom - tot(dn))) / nom
    nom = tot("Nominal")
    out["pdf"] = float(np.sqrt(np.mean([(tot(v) - nom) ** 2 for v in PDF_VARIATIONS]))) / nom
    return out


def fit_uncertainties(hd, name):
    """Yield-weighted mean of the per-bin relative uncertainty (the normalisation part used in the pyhf model)."""
    S = np.asarray(hd.signals[name], dtype=float)
    out = {}
    for s in SOURCES:
        r = np.nan_to_num(np.asarray(hd.syst[name][KEY[s]], dtype=float), nan=0.0, posinf=0.0)
        out[s] = float((r * S).sum() / S.sum())
    return out


def quad(d):
    return float(np.sqrt(sum(d[s] ** 2 for s in SOURCES)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=["sEFT"])
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=MASSES)
    a = p.parse_args()

    dataset = PrepareFeaturesForTraning()
    out_dir = RESULTS_DIR / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cat in a.cats:
        rows = []
        for m in a.masses:
            name = f"Signal_{m}"
            hists = get_histograms(m, dataset.get_folds_with_sample(signal=name, cat=cat), cat)
            hd = ExtractHistData(hists).extract_hist_info(MC_BCs=BACKGROUNDS, signals=[name])
            rate, fit = rate_uncertainties(hists[name]), fit_uncertainties(hd, name)
            rate["total"], fit["total"] = quad(rate), quad(fit)
            rows.append((m, rate, fit))

        keys = SOURCES + ["total"]
        print(f"\n[{cat}] signal theory uncertainty in %   (rate | fit)")
        print(f"  {'m_T':>6}" + "".join(f"{k:>16}" for k in keys))
        for m, rate, fit in rows:
            print(f"  {m:>6}" + "".join(f"{100 * rate[k]:>8.1f} |{100 * fit[k]:>5.1f}" for k in keys))

        with open(out_dir / f"signal_syst_{cat}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mass"] + [f"{k}_rate" for k in keys] + [f"{k}_fit" for k in keys])
            for m, rate, fit in rows:
                w.writerow([m] + [rate[k] for k in keys] + [fit[k] for k in keys])
        with open(out_dir / f"signal_syst_{cat}.tex", "w") as f:       # rows = sources, columns = masses
            for k in keys:
                f.write(f"{PRETTY[k]} & " + " & ".join(f"{100 * r[k]:.1f}" for _, r, _ in rows) + r" \\" + "\n")
        print(f"saved results/diagnostics/signal_syst_{cat}.csv and .tex")


if __name__ == "__main__":
    main()
