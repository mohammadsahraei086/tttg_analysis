"""Loading limit json files / signal cross sections and turning mu limits into cross-section limits."""
import json
from functools import lru_cache

import numpy as np

from tttg.config import BAND_INDEX, CATS, COFFEA_OUTPUT, LIMITS_JSON, MASSES


def load_limits(path=LIMITS_JSON) -> dict:
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _load_coffea(path):
    from coffea.util import load  # imported lazily so the other modules work without coffea

    return load(str(path))


def load_signal_xsecs(path=COFFEA_OUTPUT) -> dict[int, float]:
    """Signal cross sections [fb] at the reference coupling, from the coffea metadata."""
    fileset = _load_coffea(str(path))["metadata"]
    return {m: fileset[f"Signal_{m}"]["xsec"] for m in MASSES}


def signal_theory_rel_unc(cat: str, path=COFFEA_OUTPUT) -> dict[int, float]:
    """Relative theory uncertainty of the signal yield per mass: muR, muF, ISR, FSR and PDF added in quadrature.

    Same definition as diagnostics/signal_syst_table.py ("rate"), but computed straight from the event weights of
    the selected events of category `cat` (no NN histograms needed):
      scale / ISR / FSR  0.5 * (|N_up - N| + |N - N_down|) / N,  N = sum(w_variation / w_nominal)
      PDF                RMS of the 100 replicas (247001 ... 247100) / N
    Used for the theory band of the cross-section limit plot. Masses without weights come back as NaN.
    """
    from tttg.data.weights import WEIGHT_INDEX      # lazy: imports coffea
    from tttg.histograms.variables import (ISR_FSR_NOMINAL, ISR_FSR_VARIATIONS, PDF_VARIATIONS,
                                           SCALE_VARIATIONS)

    variations = _load_coffea(str(path))["variations"][cat]
    out = {}
    for m in MASSES:
        try:
            lhe = np.asarray(variations[f"Signal_{m}"]["LHEF"].value, dtype=float)
            wgt = np.asarray(variations[f"Signal_{m}"]["Weight"].value, dtype=float)
        except (KeyError, AttributeError):
            out[m] = np.nan
            continue

        def total(arr, name, nominal):
            return float(np.sum(arr[:, WEIGHT_INDEX[name]] / arr[:, WEIGHT_INDEX[nominal]]))

        rel2 = 0.0
        for up, dn in SCALE_VARIATIONS.values():
            n0 = total(lhe, "Nominal", "Nominal")
            rel2 += (0.5 * (abs(total(lhe, up, "Nominal") - n0) + abs(n0 - total(lhe, dn, "Nominal"))) / n0) ** 2
        for up, dn in ISR_FSR_VARIATIONS.values():
            n0 = total(wgt, ISR_FSR_NOMINAL, ISR_FSR_NOMINAL)
            rel2 += (0.5 * (abs(total(wgt, up, ISR_FSR_NOMINAL) - n0)
                            + abs(n0 - total(wgt, dn, ISR_FSR_NOMINAL))) / n0) ** 2
        n0 = total(lhe, "Nominal", "Nominal")
        reps = np.array([total(lhe, v, "Nominal") for v in PDF_VARIATIONS])
        rel2 += (float(np.sqrt(np.mean((reps - n0) ** 2))) / n0) ** 2
        out[m] = float(np.sqrt(rel2))
    return out


def xsec_limits(limits: dict, xsecs: dict[int, float], band: str = "median", cats=None) -> dict[str, np.ndarray]:
    """Expected cross-section limit (mu limit * theory xsec) per category, ordered as MASSES.

    Masses whose fit failed in limits/pyhf_limits.py come back as NaN.
    """
    k = BAND_INDEX[band]
    cats = CATS if cats is None else cats
    out = {}
    for cat in cats:
        vals = []
        for m in MASSES:
            entry = limits[cat].get(str(m))
            vals.append(np.nan if entry is None else entry["expected"][k] * xsecs[m])
        out[cat] = np.array(vals, dtype=float)
    return out
