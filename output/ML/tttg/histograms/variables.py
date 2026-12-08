"""Read per-variable histograms from the coffea output (output["hists"][cat][variable][sample]).

The histograms are already weighted (xsec * luminosity / N_gen), so NO weight is applied here. Only the
signal histograms carry systematic variations; the backgrounds have none, so their only uncertainty is
the MC statistical one (sqrt of the sum of squared weights, from the Weight storage).

Everything returned is a plain numpy array, ready for tttg/plotting/variables.py.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import boost_histogram as bh
import hist
import numpy as np

# names used on the "variation" axis (same as tttg/data/weights.py and tttg/histograms/systematics.py)
NOMINAL_NAMES = ("Nominal", "MUF=1.0_MUR=1.0_PDF=247000")
ISR_FSR_NOMINAL = "Nominal_isrMuR_fsrMuR"
SCALE_VARIATIONS = {                       # source -> (up, down); nominal = "Nominal"
    "muR": ("MUF=1.0_MUR=2.0_PDF=247000", "MUF=1.0_MUR=0.5_PDF=247000"),
    "muF": ("MUF=2.0_MUR=1.0_PDF=247000", "MUF=0.5_MUR=1.0_PDF=247000"),
}
ISR_FSR_VARIATIONS = {                     # source -> (up, down); nominal = ISR_FSR_NOMINAL
    "isr": ("isrMuRUp", "isrMuRDown"),
    "fsr": ("fsrMuRUp", "fsrMuRDown"),
}
PDF_VARIATIONS = [f"MUF=1.0_MUR=1.0_PDF=247{i:03d}" for i in range(1, 101)]
SIGNAL_SOURCES = ("pdf", "muR", "muF", "isr", "fsr")

_warned: set[str] = set()


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        warnings.warn(msg, stacklevel=3)


@dataclass
class Hist1D:
    values: np.ndarray
    variances: np.ndarray | None          # sum of squared weights; None if the storage has none


@dataclass
class SignalHist(Hist1D):
    # variation name -> values (processed exactly like the nominal); None if the histogram has no variations
    variations: dict[str, np.ndarray] | None = None


@dataclass
class VariableData:
    var: str
    cat: str
    edges: np.ndarray
    backgrounds: dict[str, Hist1D] = field(default_factory=dict)   # key = BACKGROUNDS label (LaTeX)
    signals: dict[str, SignalHist] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)               # samples not found in the file


# ---- helpers ------------------------------------------------------------------------------------------

def _nominal_name(h) -> str | None:
    if "variation" not in [a.name for a in h.axes]:
        return None
    cats = list(h.axes["variation"])
    for n in NOMINAL_NAMES:
        if n in cats:
            return n
    raise KeyError(f"no nominal variation on the 'variation' axis (found e.g. {cats[:4]})")


def _select(h, variation: str | None):
    """1D histogram of one variation (or the histogram itself when it has no variation axis)."""
    if "variation" in [a.name for a in h.axes]:
        h = h[{"variation": variation or _nominal_name(h)}]
    if h.ndim != 1:
        raise ValueError(f"expected a 1D histogram (variable [+ variation]), got axes "
                         f"{[a.name for a in h.axes]}")
    return h


def _array(h, which: str, overflow: bool, rebin: int):
    """values / variances of a 1D hist: optional under/overflow folded into the edge bins, then rebinned."""
    # Only Weight storage knows sum(w^2). For other storages boost-histogram returns the plain content as
    # "variances" (Poisson), which is wrong for luminosity-weighted histograms -> treat as unavailable.
    if which == "variances" and not issubclass(h.storage_type, bh.storage.Weight):
        return None
    arr = getattr(h, which)(flow=True)
    if arr is None:
        return None
    tr = h.axes[0].traits
    lo, hi = int(tr.underflow), len(arr) - int(tr.overflow)
    core = np.array(arr[lo:hi], dtype=float)
    if overflow:
        if tr.underflow:
            core[0] += arr[0]
        if tr.overflow:
            core[-1] += arr[-1]
    if rebin > 1:
        if len(core) % rebin:
            raise ValueError(f"cannot rebin {len(core)} bins by {rebin}")
        core = core.reshape(-1, rebin).sum(axis=1)
    return core


def _get(output, cat, var, sample):
    try:
        return output["hists"][cat][var][sample]
    except KeyError:
        return None


def list_variables(output, cat: str) -> list[str]:
    return list(output["hists"][cat].keys())


# ---- main entry point ---------------------------------------------------------------------------------

def load_variable(output, cat: str, var: str, groups: dict[str, list[str]], signals: list[str],
                  bkg_cat: str = "noEFT", rebin: int = 1, overflow: bool = False,
                  with_syst: bool = True) -> VariableData:
    """Histograms of one variable.

    groups   : {label: [sample, ...]}  (config.BACKGROUNDS) - samples of a group are summed
    signals  : e.g. ["Signal_500"]
    bkg_cat  : category the backgrounds are read from. "noEFT" (default) is what the NN training and the
               limits use (tttg/data/features.py takes every background from noEFT); "same" reads them from `cat`.
    """
    bcat = cat if bkg_cat == "same" else bkg_cat
    data = VariableData(var=var, cat=cat, edges=np.array([]))
    first = None

    for label, samples in groups.items():
        vals = var_ = None
        have_var = True                      # False as soon as one sample has no variances
        for s in samples:
            h = _get(output, bcat, var, s)
            if h is None:
                data.missing.append(f"{bcat}/{var}/{s}")
                continue
            h1 = _select(h, None)
            first = h1 if first is None else first
            v, e = _array(h1, "values", overflow, rebin), _array(h1, "variances", overflow, rebin)
            vals = v if vals is None else vals + v
            if e is None:
                have_var = False
            else:
                var_ = e if var_ is None else var_ + e
        if not have_var:
            _warn_once("some background histograms are not Weight storage (no sum of w^2) -> "
                       "no MC statistical uncertainty band")
            var_ = None
        if vals is not None:
            data.backgrounds[label] = Hist1D(vals, var_)
        else:
            _warn_once(f"background group {label!r}: none of {samples} found in hists/{bcat}/{var}; group skipped")

    for sig in signals:
        h = _get(output, cat, var, sig)
        if h is None:
            raise KeyError(f"hists/{cat}/{var}/{sig} not found in the coffea file")
        h1 = _select(h, None)
        first = h1 if first is None else first
        variations = None
        if with_syst and _nominal_name(h) is not None:
            names = set(h.axes["variation"])
            needed = [ISR_FSR_NOMINAL, *PDF_VARIATIONS]
            for up, dn in [*SCALE_VARIATIONS.values(), *ISR_FSR_VARIATIONS.values()]:
                needed += [up, dn]
            missing = [n for n in needed if n not in names]
            if missing:
                _warn_once(f"{sig}: {len(missing)} systematic variations missing (e.g. {missing[0]}); "
                           "the corresponding sources are left out of the signal uncertainty")
            variations = {n: _array(_select(h, n), "values", overflow, rebin) for n in needed if n in names}
        elif with_syst:
            _warn_once(f"{sig}: histogram has no 'variation' axis -> signal systematics not available")
        data.signals[sig] = SignalHist(_array(h1, "values", overflow, rebin),
                                       _array(h1, "variances", overflow, rebin), variations)

    if first is None:
        raise KeyError(f"nothing found for variable {var!r} in category {cat!r}")
    edges = np.asarray(first.axes[0].edges, dtype=float)
    if rebin > 1:
        edges = edges[::rebin]
    data.edges = edges
    n = len(edges) - 1
    for comp in [*data.backgrounds.values(), *data.signals.values()]:
        if len(comp.values) != n:
            raise ValueError(f"{var}: histograms have different binnings in the file")
    return data


# ---- signal systematics --------------------------------------------------------------------------------

def signal_systematics(sig: SignalHist, normalize: bool = False, widths: np.ndarray | None = None,
                       exclude: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Absolute per-bin theory uncertainty of one signal, by source, plus "total" (quadrature sum).

    Same definitions as tttg/histograms/systematics.py:
      muR, muF  : mean of |up - nom| and |nom - down|
      isr, fsr  : same, but relative to the isr/fsr nominal histogram (different weight set)
      pdf       : RMS of the 100 PDF replicas around the nominal
    Each source is turned into a relative uncertainty w.r.t. its own nominal and multiplied by the plotted
    nominal, which is how limits/root_files.py applies them (nominal * (1 +- rel)).
    normalize=True gives the SHAPE-only uncertainty: every variation is normalised to unit area before the
    comparison, so a pure rate change of the signal does not show up in a normalised plot. With `widths` the
    normalisation is to unit AREA (sum of content * bin width) instead of unit sum.
    exclude: sources (subset of SIGNAL_SOURCES) that are left out of the total, e.g. ("fsr",).
    """
    unknown = set(exclude) - set(SIGNAL_SOURCES)
    if unknown:
        raise ValueError(f"unknown signal systematic(s) {sorted(unknown)}; choose from {list(SIGNAL_SOURCES)}")
    out = {s: np.zeros_like(sig.values) for s in SIGNAL_SOURCES}
    if not sig.variations:
        out["total"] = np.zeros_like(sig.values)
        return out

    def norm(a):
        if not normalize:
            return a
        t = a.sum() if widths is None else (a * widths).sum()
        return a / t if t > 0 else np.zeros_like(a)

    def rel(x, ref):
        return np.divide(x, ref, out=np.zeros_like(x, dtype=float), where=ref > 0)

    v = sig.variations
    nom = norm(sig.values)

    def sym(up, dn, ref):
        return 0.5 * (np.abs(norm(v[up]) - ref) + np.abs(ref - norm(v[dn])))

    for name, (up, dn) in SCALE_VARIATIONS.items():
        if up in v and dn in v:
            out[name] = rel(sym(up, dn, nom), nom) * nom
    if ISR_FSR_NOMINAL in v:
        nom2 = norm(v[ISR_FSR_NOMINAL])
        for name, (up, dn) in ISR_FSR_VARIATIONS.items():
            if up in v and dn in v:
                out[name] = rel(sym(up, dn, nom2), nom2) * nom
    reps = [norm(v[n]) for n in PDF_VARIATIONS if n in v]
    if reps:
        out["pdf"] = rel(np.sqrt(np.mean((np.array(reps) - nom) ** 2, axis=0)), nom) * nom
    for src in exclude:
        out[src] = np.zeros_like(sig.values)
    out["total"] = np.sqrt(sum(out[s] ** 2 for s in SIGNAL_SOURCES))
    return out