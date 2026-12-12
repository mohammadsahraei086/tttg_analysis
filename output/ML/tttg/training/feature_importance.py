"""Which input features does the trained NN use?  Importance per (category, signal mass).

Two methods (--method):

  gradient (default)      Input-gradient sensitivity: weighted mean over the test half of |d logit / d x_i| on the
                          standardised inputs, per input COLUMN, as a share of the total (sums to 100 %). It is
                          evaluated on real events, so it needs no impossible (shuffled) inputs. A vector variable such
                          as jet_pt (8 columns) is ONE variable: --vector-agg mean (default) gives the average share per
                          column (not summed, so more columns do not mean more importance), max the largest column,
                          none every column separately. It measures how strongly the output reacts to an input, not
                          how much performance depends on it.
  permutation             How much does the PERFORMANCE of the trained network drop when one input variable is
                          destroyed?  The values of a variable are shuffled between the events of the test half and the
                          network is evaluated again.  A variable is ALL the columns it occupies in the network input:
                          jet_pt (8 columns) is shuffled as ONE variable, with the same permutation for all its
                          columns, so it is neither split into 8 bars nor summed (no over-counting of vector features).
                          importance = metric(original) - metric(shuffled), averaged over --n-repeats shuffles and over
                          the two folds (the error bar is their spread).  --metric chooses the performance measure:
                            z_shape  (default) sqrt(sum_bins S^2/B) of the NN-score histogram, after the same rebin()
                                     as the limit chain, with PHYSICAL yields.  Importance = relative loss of this
                                     sensitivity in %.   The quantity that matters for the limit.
                            auc      weighted ROC AUC (--weights).  Importance = absolute loss of AUC.
                          Not recommended for these inputs: shuffling one variable gives events that cannot exist (the
                          other variables are computed from the same objects) and the z_shape metric is noisy.

Caveat of both: strongly correlated variables (pT's, DeltaR's, S_T / H_T ...) share their information, so a variable
that is redundant with another one can look unimportant (permutation) or get a split / inflated share (gradient).

Names of the variables come from the coffea output through PrepareFeaturesForTraning.feature_groups() (nothing is listed
in this file); the plot labels are built from the naming convention of those names by label() (delta_r_<a><b>,
<object>_<pt|eta|mass>, ...). A name that does not follow the convention is drawn with its raw name.

Every fold is evaluated on its own test half, which its networks never saw; the networks of the ensemble are averaged
(sigmoid outputs), as in the limit chain.

--top N keeps only the N most important variables in the plots (for the heat map: the N with the largest mean over the
masses); the json files always contain all variables.

Writes
    results/feature_importance[_perm_<metric>]/<cat>/Signal_<m>.json
    plots/feature_importance[_perm_<metric>]/<cat>/feature_importance_<m>[_top<N>].pdf       bars: one mass
    plots/feature_importance[_perm_<metric>]/<cat>/feature_importance_vs_mass[_top<N>].pdf   heat map: all masses

Examples
    python -m tttg.training.feature_importance --cats sEFT                          # permutation, z_shape, all masses
    python -m tttg.training.feature_importance --cats sEFT --masses 500 1000 --max-events 500000
    python -m tttg.training.feature_importance --cats sEFT --metric auc --weights physical
    python -m tttg.training.feature_importance --cats sEFT --method gradient
    python -m tttg.training.feature_importance --cats sEFT --plots-only --top 10    # redraw, ten best only
"""
import argparse
import json
import re

import numpy as np
import matplotlib.pyplot as plt

from tttg.config import (CATS, MASSES, NN_BINS, PLOT_DIR, RESULTS_DIR, SIG_SYSTS, TRAIN_MIN_EVENTS,
                         TRAIN_SCHEME, model_path, model_paths)
from tttg.plotting.style import (CMS_COLORS, IMPORTANCE_COLOR, apply_paper_style, paper_axes, style_axes)

apply_paper_style()


# ---------------------------------------------------------------------------
# labels, built from the NAMES stored in the coffea output (no list of variables here)
# ---------------------------------------------------------------------------
# Object tokens of the naming convention of analysis.py. Reconstruction (event_selector.py):
#   W = lepton + neutrino,  t = W + leading b-jet,  T = t + leading non-b jet (the vector-like top candidate).
# l / lepton = lepton, jet = leading non-b jet, bjet = leading b-jet, met = missing pT, w = W, top = t, t = T.
_OBJECTS = {"lepton": r"\ell", "l": r"\ell", "jet": "j", "bjet": "b", "met": r"\mathrm{miss}",
            "w": "W", "top": "t", "t": "T"}
_QUANTITY = {"pt": lambda o: rf"p_{{\mathrm{{T}}}}^{{{o}}}", "eta": lambda o: rf"\eta^{{{o}}}", "mass": lambda o: rf"m_{{{o}}}"}


def _object(token, width=1):
    """LaTeX of an object; a jet-like object occupying `width` > 1 input columns is drawn as j_{1...width}."""
    sym = _OBJECTS[token.lower()]
    if width > 1 and token.lower() in ("jet", "bjet"):
        sym += "_{1,2}" if width == 2 else rf"_{{1\ldots{width}}}"
    return sym


def _split_pair(text):
    """'topl' -> ('top', 'l');  None if the text is not exactly two object tokens (or is ambiguous)."""
    hits = [(text[:i], text[i:]) for i in range(1, len(text))
            if text[:i].lower() in _OBJECTS and text[i:].lower() in _OBJECTS]
    return hits[0] if len(hits) == 1 else None


def _label_base(base, width=1):
    """Math-mode label of a feature name, or None if the name does not follow the convention."""
    m = re.fullmatch(r"delta_(r|phi)_([A-Za-z]+)", base)
    if m:
        pair = _split_pair(m.group(2))
        if pair:
            a, b = (_object(t) for t in pair)
            return rf"\Delta R({a},{b})" if m.group(1) == "r" else rf"\cos\Delta\phi({a},{b})"
    m = re.fullmatch(r"([A-Za-z]+)_(pt|eta|mass)", base)           # <object>_<quantity>
    if m and m.group(1).lower() in _OBJECTS:
        return _QUANTITY[m.group(2)](_object(m.group(1), width))
    m = re.fullmatch(r"m_([a-z]+)t", base)                          # transverse mass of an object: m_wt
    if m and m.group(1) in _OBJECTS:
        return rf"m_{{\mathrm{{T}}}}^{{{_OBJECTS[m.group(1)]}}}"
    m = re.fullmatch(r"n([a-z]+)s", base)                           # multiplicity: njets, nbjets
    if m and m.group(1) in _OBJECTS:
        return rf"N_{{{_OBJECTS[m.group(1)]}}}"
    if base == "s_t":
        return r"S_{\mathrm{T}}"
    if base == "s_hat":
        return r"\sqrt{\hat{s}}"
    m = re.fullmatch(r"ht_([A-Za-z]+)", base)
    if m:
        return r"H_{\mathrm{T}}" if m.group(1) == "jets" else rf"H_{{\mathrm{{T}}}}^{{\mathrm{{{m.group(1)}}}}}"
    return None


def label(name, width=1):
    """Plot label of a feature; a column of a vector feature is named  <feature>[k]  (k-th entry, pT-ordered)."""
    base, _, idx = name.partition("[")
    lab = _label_base(base, 1 if idx else width)
    lab = f"${lab}$" if lab else base
    return f"{lab} [{idx[:-1]}]" if idx else lab


# ---------------------------------------------------------------------------
# weights and models (the only parts that need torch / coffea)
# ---------------------------------------------------------------------------
def test_weights(dataset, data, kind):
    """Class-balanced weight of every row of data.X_test (same order): 'train' (loss weights) or 'physical' (xsec)."""
    from tttg.data.weights import event_weights, physical_event_weight
    if kind == "train":
        per = data.process_weight
    elif kind == "physical":
        meta = dataset.output["metadata"]
        per = {n: physical_event_weight(meta, n) for n in data.n_train}
    else:
        raise ValueError(f"weights must be 'train' or 'physical', got {kind!r}")
    w, _ = event_weights(dataset.sid_test, data.y_test, per, dataset.sample_names)
    return w


def yield_weights(dataset, data, signal):
    """Expected-yield weight of every test row: xsec * lumi * 2 / N_gen for signal AND background (nominal signal,
    mu = 1). The factor 2 makes the test half represent the full sample, as in the limit histograms."""
    from tttg.data.weights import physical_event_weight
    w = np.asarray(data.w_test, dtype=np.float64).copy()
    w[data.y_test == 1] = physical_event_weight(dataset.output["metadata"], signal)
    return w


def load_members(paths, input_dim, device):
    import torch
    from tttg.training.model import OptimizedHEPClassifier
    models = []
    for p in paths:
        m = OptimizedHEPClassifier(input_dim=input_dim)
        m.load_state_dict(torch.load(p, weights_only=True))
        models.append(m.to(device).eval())
    return models


def torch_score_fn(models, device, batch=65536):
    """fn(X) -> NN score = mean of the sigmoid outputs of the ensemble members (as in the limit chain)."""
    import torch

    def fn(X):
        out = np.empty(len(X))
        with torch.no_grad():
            for i in range(0, len(X), batch):
                xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
                out[i:i + batch] = np.mean([torch.sigmoid(m(xb)).cpu().numpy().ravel() for m in models], axis=0)
        return out
    return fn


def torch_grad_fn(model, device, batch=65536):
    """fn(X, w) -> per-column  sum_i w_i |d logit_i / d x_i| / sum_i w_i.
    The model is in eval mode (BatchNorm uses running statistics), so the rows are independent and the gradient
    of the summed logit is the per-row gradient."""
    import torch

    def fn(X, w):
        acc = np.zeros(X.shape[1])
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device).requires_grad_(True)
            model(xb).sum().backward()
            wb = torch.as_tensor(w[i:i + batch], dtype=torch.float32, device=device)
            acc += (xb.grad.abs() * wb[:, None]).sum(0).cpu().numpy().astype(np.float64)
        return acc / float(np.sum(w))
    return fn


# ---------------------------------------------------------------------------
# performance measures of a score distribution (pure numpy / sklearn)
# ---------------------------------------------------------------------------
def z_shape(score, y, w, nbins=NN_BINS):
    """sqrt(sum_bins S^2/B) of the NN-score histogram on [0, 1], after rebin() of the limit chain (bins merged until
    the background MC statistical error is <= 30 %, no signal systematics). w: expected-yield weights."""
    from tttg.limits.pyhf_limits import rebin
    s = np.clip(np.nan_to_num(np.asarray(score, float), nan=0.0), 0.0, 1.0 - 1e-9)   # a score of 1.0 stays in the last bin
    edges = np.linspace(0.0, 1.0, nbins + 1)
    sig, bkg = y == 1, y == 0
    S, _ = np.histogram(s[sig], edges, weights=w[sig])
    B, _ = np.histogram(s[bkg], edges, weights=w[bkg])
    Vb, _ = np.histogram(s[bkg], edges, weights=w[bkg] ** 2)
    S_, B_, *_ = rebin(S, B, Vb, {f"{n}_unc": np.zeros(nbins) for n in SIG_SYSTS})
    ok = B_ > 0
    return float(np.sqrt(np.sum(S_[ok] ** 2 / B_[ok])))


def weighted_auc(score, y, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score, sample_weight=w))


# ---------------------------------------------------------------------------
# importance
# ---------------------------------------------------------------------------
def permutation_importance(score_fn, X, groups, metric_fn, n_repeats=3, seed=0):
    """Loss of the metric when the columns of one variable are shuffled together (same row permutation for all of its
    columns, so correlations INSIDE the variable survive, but its link to the rest of the event and to the label is
    destroyed). X is modified in place during the loop and restored.

    score_fn(X) -> scores;  metric_fn(scores) -> number (higher = better);  groups {name: [columns]}.
    Returns (baseline, {name: [metric(original) - metric(shuffled) for every repeat]})."""
    rng = np.random.default_rng(seed)
    base = metric_fn(score_fn(X))
    drops = {}
    for name, cols in groups.items():
        saved = X[:, cols].copy()
        vals = []
        for _ in range(n_repeats):
            X[:, cols] = saved[rng.permutation(len(X))]
            vals.append(base - metric_fn(score_fn(X)))
        X[:, cols] = saved
        drops[name] = vals
    return base, drops


def gradient_shares(grad_fns, X, w, groups):
    """One {feature: share} dict per network; shares sum to 1. grad_fns: list of fn(X, w) -> per-column value."""
    out = []
    for fn in grad_fns:
        per_col = fn(X, w)
        per_feat = {n: float(per_col[c].sum()) for n, c in groups.items()}
        tot = sum(per_feat.values()) or 1.0
        out.append({n: v / tot for n, v in per_feat.items()})
    return out


def aggregate_shares(share, groups, agg):
    """{column: share} of one network -> {variable: value}. A vector variable (jet_pt, ...) occupies several columns,
    named  <variable>[k]  in `share`:
        mean  average share per column of the variable (default): NOT summed, so a variable is not favoured for
              occupying more columns; comparable with a scalar input (the 'equal share' line is then 100 / n_columns)
        max   share of its most sensitive column
        none  every column separately (jet_pt[0], jet_pt[1], ...)"""
    out = {}
    for var, cols in groups.items():
        if len(cols) == 1:
            out[var] = share[var]
            continue
        names = [f"{var}[{k}]" for k in range(len(cols))]
        if agg == "none":
            out.update({n: share[n] for n in names})
        else:
            out[var] = float((np.mean if agg == "mean" else np.max)([share[n] for n in names]))
    return out


def gradient_unit(agg):
    g = r"$|\partial\,\mathrm{logit}/\partial x|$"
    return {"none": f"share of the mean {g} [%]",
            "mean": f"mean per-column share of the mean {g} [%]",
            "max": f"largest per-column share of the mean {g} [%]"}[agg]


def summarize(values, widths, scale=1.0):
    """{feature: {importance_mean, importance_std, n_columns}} from {feature: list of values}."""
    return {n: {"importance_mean": float(scale * np.mean(v)), "importance_std": float(scale * np.std(v)),
                "n_columns": int(widths[n])} for n, v in values.items()}


def normalise(res):
    """Results written by the old gradient-only version (gradient_share_*, share as a fraction) -> current format."""
    feats = res["features"]
    if feats and "importance_mean" not in next(iter(feats.values())):
        res["features"] = {n: {"importance_mean": 100 * v["gradient_share_mean"],
                               "importance_std": 100 * v["gradient_share_std"], "n_columns": 1}
                           for n, v in feats.items()}
        res.setdefault("method", "gradient")
        res.setdefault("unit", "share of the mean $|\\partial\\,\\mathrm{logit}/\\partial x|$ [%]")
    return res


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_one(res, cat, mass, out, top=None):
    res = normalise(res)
    feats = res["features"]
    order = sorted(feats, key=lambda n: feats[n]["importance_mean"])              # largest ends up on top
    if top:
        order = order[-top:]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(order) + 2.2))
    ax.barh(y, [feats[n]["importance_mean"] for n in order], 0.7,
            # xerr=[feats[n]["importance_std"] for n in order],
            color=IMPORTANCE_COLOR,
            # error_kw={"elinewidth": 1.5, "capsize": 3}
           )
    # if res.get("method") == "gradient" and res.get("vector_agg", "none") != "max":
    #     n_cols = sum(f["n_columns"] for f in feats.values()) if res.get("vector_agg") == "mean" else len(feats)
    #     ax.axvline(100.0 / n_cols, color="k", ls="--", lw=1.2, label="equal share of every input")
    #     ax.legend(loc="center right", fontsize=10, framealpha=0.0)
    ax.set_yticks(y)
    ax.set_yticklabels([label(n, feats[n]["n_columns"]) for n in order], fontsize=12 if len(order) < 40 else 9)
    # the unit / method (res["unit"], res["weights_label"]) stays in the json: quote it in the caption
    ax.set_xlabel("Variable Importance", fontsize=14)
    ax.set_title(rf"$m_T$ = {mass} GeV", fontsize=14)
    paper_axes(ax)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(order) - 0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_vs_mass(cat, res_dir, out, top=None):
    """Heat map of the importance of every variable for every mass that has a json file."""
    data, stale, meta = {}, [], None
    for m in MASSES:
        f = res_dir / cat / f"Signal_{m}.json"
        if f.exists():
            res = normalise(json.loads(f.read_text()))
            if res.get("method") == "gradient" and not res.get("per_column"):
                stale.append(m)       # written by the very old version that summed jet_pt / jet_eta / bjet_pt into one bar
            else:
                data[m], meta = res["features"], res
    if stale:
        print(f"[{cat}] heat map: skipped masses {stale} (old-format results, re-run them to include them)")
    if len(data) < 2:
        print(f"[{cat}] heat map needs at least 2 masses in the new format, found {len(data)}")
        return
    masses = sorted(data)
    names = list(data[masses[0]])
    M = np.array([[data[m][n]["importance_mean"] if n in data[m] else np.nan for m in masses] for n in names])
    order = np.argsort(-np.nan_to_num(np.nanmean(M, axis=1)))
    if top:
        order = order[:top]
    M, names = M[order], [names[i] for i in order]
    widths = {n: data[masses[0]][n]["n_columns"] for n in names}
    fmt = "{:.4f}" if meta.get("metric") == "auc" else "{:.1f}"

    fig, ax = plt.subplots(figsize=(1.0 * len(masses) + 4, 0.3 * len(names) + 2))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(masses)))
    ax.set_xticklabels([str(m) for m in masses], fontsize=12)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([label(n, widths[n]) for n in names], fontsize=12)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8 if top else 7,
                        color="w" if M[i, j] < 0.6 * np.nanmax(M) else "k")
    ax.set_xlabel(r"$m_T$ [GeV]", fontsize=14)
    fig.colorbar(im, ax=ax, label=meta["unit"])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _dirs(method, metric):
    """(results dir, plot dir): the old gradient results keep their place, permutation results get their own."""
    tag = "feature_importance" if method == "gradient" else f"feature_importance_perm_{metric}"
    return RESULTS_DIR / tag, PLOT_DIR / tag


def _training_setup(cat, mass, fold):
    """(scheme, min_events) the networks of this fold were trained with (models/.../Signal_<m>_fold<f>.json)."""
    f = model_path(cat, mass, fold=fold).with_suffix(".json")
    if f.exists():
        info = json.loads(f.read_text())
        return info.get("scheme", TRAIN_SCHEME), info.get("min_events", TRAIN_MIN_EVENTS)
    print(f"   warning: {f.name} not found, using config.TRAIN_SCHEME / TRAIN_MIN_EVENTS")
    return TRAIN_SCHEME, TRAIN_MIN_EVENTS


def _fold_inputs(dataset, cat, mass, fold, max_events, seed):
    """(data, X, y, row index or None, scheme) of the test half of `fold`, optionally randomly sub-sampled."""
    signal = f"Signal_{mass}"
    scheme, min_events = _training_setup(cat, mass, fold)
    data = dataset.get_training_data(signal=signal, cat=cat, scheme=scheme, min_events=min_events, fold=fold)
    idx = None
    if max_events and len(data.X_test) > max_events:
        idx = np.sort(np.random.default_rng(seed + fold).choice(len(data.X_test), max_events, replace=False))
    return data, idx, scheme


def importance_for(dataset, cat, mass, a, device):
    signal = f"Signal_{mass}"
    groups = dataset.feature_groups(signal, cat)                      # {variable: [columns]} from the coffea output
    widths = {n: len(c) for n, c in groups.items()}
    schemes, per_fold, baselines = set(), [], []
    for fold in (0, 1):
        paths = model_paths(cat, mass, fold)
        if not paths:
            print(f"   fold {fold}: no trained model for {cat} {signal}, skipped")
            continue
        data, idx, scheme = _fold_inputs(dataset, cat, mass, fold, a.max_events, a.seed)
        schemes.add(scheme)
        sel = slice(None) if idx is None else idx
        X, y = data.X_test[sel].copy(), data.y_test[sel]
        models = load_members(paths, X.shape[1], device)
        print(f"   fold {fold}: {len(models)} network(s), {len(X)} test events, {len(groups)} variables")

        if a.method == "gradient":
            w = test_weights(dataset, data, a.weights)[sel]
            cols = {(v if len(c) == 1 else f"{v}[{k}]"): [c[k]] for v, c in groups.items() for k in range(len(c))}
            shares = gradient_shares([torch_grad_fn(m, device) for m in models], X, w, cols)
            per_fold += [aggregate_shares(s, groups, a.vector_agg) for s in shares]
            continue

        if a.metric == "z_shape":
            w = yield_weights(dataset, data, signal)[sel]
            if idx is not None:
                w = w * len(data.X_test) / len(idx)                  # uniform sub-sample: restore the yields
            metric = lambda s: z_shape(s, y, w)                      # noqa: E731
        else:
            w = test_weights(dataset, data, a.weights)[sel]
            metric = lambda s: weighted_auc(s, y, w)                 # noqa: E731
        base, drops = permutation_importance(torch_score_fn(models, device), X, groups, metric,
                                             n_repeats=a.n_repeats, seed=a.seed + fold)
        baselines.append(base)
        per_fold.append(drops)
        print(f"      baseline {a.metric} = {base:.4g}")
    if not per_fold:
        raise FileNotFoundError(f"no fold models for {cat} {signal}; run tttg.training.train_eval first")

    scheme_txt = "/".join(sorted(schemes))
    if a.method == "gradient":
        names = list(per_fold[0])
        w_cols = {n: (1 if a.vector_agg == "none" else widths[n]) for n in names}
        res = {"method": "gradient", "per_column": True, "vector_agg": a.vector_agg, "unit": gradient_unit(a.vector_agg),
               "weights": a.weights, "n_networks": len(per_fold),
               "weights_label": (f"training weights ({scheme_txt})" if a.weights == "train"
                                 else "physical (xsec) weights, class-balanced"),
               "features": summarize({n: [s[n] for s in per_fold] for n in names}, w_cols, 100.0)}
        return res
    # permutation: pool the repeats of all folds; z_shape is expressed as a relative loss in %
    names = list(groups)
    pooled = {n: [v for drops in per_fold for v in drops[n]] for n in names}
    if a.metric == "z_shape":
        base = float(np.mean(baselines))
        res = {"unit": "relative loss of sensitivity [%]", "scale": 100.0 / base,
               "weights_label": "physical yields"}
        feats = summarize(pooled, widths, 100.0 / base)
    else:
        res = {"unit": r"loss of AUC", "weights_label": f"{a.weights} weights, class-balanced"}
        feats = summarize(pooled, widths)
    res.update({"method": "permutation", "metric": a.metric, "weights": a.weights if a.metric == "auc" else "physical",
                "n_networks": len(per_fold), "n_repeats": a.n_repeats, "baseline": float(np.mean(baselines)),
                "features": feats})
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=["sEFT"])
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=MASSES)
    p.add_argument("--method", choices=["permutation", "gradient"], default="gradient",
                   help="gradient (default): sensitivity of the output on real events; permutation: performance loss "
                        "when a variable is shuffled (unreliable here: the inputs are functions of each other)")
    p.add_argument("--vector-agg", choices=["mean", "max", "none"], default="mean",
                   help="gradient method: how the columns of a vector variable (jet_pt, ...) become one number: "
                        "mean per-column share (default, not summed), the largest column, or none = every column "
                        "separately")
    p.add_argument("--metric", choices=["z_shape", "auc"], default="z_shape",
                   help="performance measure of the permutation method (default z_shape, the limit-like sensitivity)")
    p.add_argument("--weights", choices=["train", "physical"], default=None,
                   help="event weights of the gradient average / of the AUC: training-loss weights or physical xsec "
                        "weights (default: train for gradient, physical for the AUC). z_shape always uses yields.")
    p.add_argument("--n-repeats", type=int, default=3, help="shuffles per variable and fold (default 3)")
    p.add_argument("--max-events", type=int, default=0,
                   help="random subsample of the test half per fold, for speed (default 0 = all events). With z_shape "
                        "the yields are rescaled, but rare backgrounds lose MC statistics, so keep it large.")
    p.add_argument("--top", type=int, default=10, help="show only the N most important variables in the plots")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plots-only", action="store_true", help="redraw the plots from the saved json files")
    a = p.parse_args()
    if a.weights is None:
        a.weights = "train" if a.method == "gradient" else "physical"
    res_dir, plot_dir = _dirs(a.method, a.metric)
    suffix = f"_top{a.top}" if a.top else ""

    dataset, device = None, None
    if not a.plots_only:
        import torch
        from tttg.data.features import PrepareFeaturesForTraning
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = PrepareFeaturesForTraning()

    for cat in a.cats:
        for m in a.masses:
            f = res_dir / cat / f"Signal_{m}.json"
            print(f"[{cat}] Signal_{m}")
            if a.plots_only:
                if not f.exists():
                    print(f"   skipped: {f} not found")
                    continue
                res = json.loads(f.read_text())
            else:
                res = importance_for(dataset, cat, m, a, device)
                res.update({"cat": cat, "mass": m, "max_events": a.max_events})
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(res, indent=1))
            plot_one(res, cat, m, plot_dir / cat / f"feature_importance_{m}{suffix}.pdf", top=a.top)
            res = normalise(res)
            best = sorted(res["features"].items(), key=lambda kv: -kv[1]["importance_mean"])[:5]
            print("   top 5:", ", ".join(f"{n} {v['importance_mean']:.3g}" for n, v in best))
        plot_vs_mass(cat, res_dir, plot_dir / cat / f"feature_importance_vs_mass{suffix}.pdf", top=a.top)


if __name__ == "__main__":
    main()
