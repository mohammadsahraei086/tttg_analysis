"""Which of the SAVED features are worth feeding to the NN?  Quantitative separation/discrimination per feature.

For every (category, signal mass) the script takes ALL variables stored in the coffea file (not only the ones in
PrepareFeaturesForTraning.training_features), builds the training data exactly like the training does (same events,
same scaler, same weights) and uses ONLY the training half of the chosen fold (train + validation rows), so the test
half stays untouched and the selection does not leak into the performance numbers.

Per feature (every column of a vector feature such as jet_pt separately; all numbers use the TRAINING weights:
per-process weights of config.TRAIN_SCHEME, class-balanced; --scheme / --min-events change them):
  auc_w        weighted single-feature ROC AUC; `discrimination` = max(AUC, 1 - AUC) (0.5 = none, 1 = perfect)
  separation   TMVA separation <S^2> = 1/2 sum_bins (s_i - b_i)^2 / (s_i + b_i) of the weighted, unit-area signal
               and background histograms (0 = identical, 1 = no overlap). Main ranking variable.
  ks           Kolmogorov-Smirnov distance of the same two histograms
  sep_null, z  separation expected from pure statistical noise, from shuffling the labels `--n-null` times, and
               z = (separation - null mean) / null std. A feature needs z >= --min-z to count as significant:
               the separation of a useless feature is not zero, and its size depends on the statistics and weights.
  redundancy   weighted Pearson correlation between features. Going down the separation ranking, a feature is
               'selected' unless it is insignificant or has |rho| > --max-corr with an already selected one.
Then a gradient-boosted-tree classifier (sklearn HistGradientBoosting, a fast PROXY for the NN, not the NN itself)
is trained on the top-k selected features for growing k and evaluated on the untouched test half (weighted AUC),
next to the same classifier on ALL features and on the features currently used in training. The k at which the
curve flattens is how many features are actually needed.

Writes
    results/feature_selection/<cat>/Signal_<m>.json / .csv           all numbers
    plots/feature_selection/<cat>/feature_ranking_<m>.png            separation and AUC per feature
    plots/feature_selection/<cat>/feature_performance_<m>.png        test AUC vs number of features
    plots/feature_selection/<cat>/feature_separation_vs_mass.png     heat map over the masses

Examples
    python -m tttg.training.feature_selection --cats noEFT --masses 500 1000
    python -m tttg.training.feature_selection --no-performance            # ranking only (fast)
    python -m tttg.training.feature_selection --plots-only                # redraw from the json files
"""
import argparse
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from tttg.config import (CAT_LABELS, CATS, MASSES, PLOT_DIR, RESULTS_DIR, TRAIN_MIN_EVENTS, TRAIN_SCHEME)
from tttg.plotting.style import CMS_COLORS, style_axes
from tttg.training.feature_importance import FEATURE_LABELS, test_weights

SELECTION_DIR = RESULTS_DIR / "feature_selection"
SELECTION_PLOT_DIR = PLOT_DIR / "feature_selection"

# variables that are saved by analysis.py but have no label in feature_importance.FEATURE_LABELS
_EXTRA_LABELS = {
    "jet_shape": r"$N_{j}$ [jet_shape]",
    "bjet_shape": r"$N_{b}$ [bjet_shape]",
    "ht_jets": r"$H_T^{\mathrm{all\ jets}}$",
    "W_eta": r"$\eta^{W}$",
}


def col_label(col):
    """Plot label of a column name; vector features are named  <feature>[k]  (k-th entry, pT-ordered)."""
    base, _, idx = col.partition("[")
    lab = {**FEATURE_LABELS, **_EXTRA_LABELS}.get(base, base)
    return f"{lab} [{idx[:-1]}]" if idx else lab


# ---------------------------------------------------------------------------
# metrics (pure numpy)
# ---------------------------------------------------------------------------
def _edges(x, nbins, q=0.005):
    """Bin edges between the q and 1-q quantile of x (robust to outliers; the tails fall in the end bins)."""
    lo, hi = np.quantile(x, [q, 1 - q])
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, nbins + 1)


def hist_pair(x, y, w, edges):
    """Weighted, unit-area histograms of x for signal (y == 1) and background (y == 0)."""
    xc = np.clip(x, edges[0], edges[-1])
    out = []
    for cls in (1, 0):
        m = y == cls
        h, _ = np.histogram(xc[m], edges, weights=w[m])
        out.append(h / h.sum() if h.sum() > 0 else h)
    return out


def separation(s, b):
    """TMVA separation <S^2> of two unit-area histograms."""
    m = (s + b) > 0
    return float(0.5 * np.sum((s[m] - b[m]) ** 2 / (s[m] + b[m])))


def ks_distance(s, b):
    return float(np.max(np.abs(np.cumsum(s) - np.cumsum(b))))


def weighted_corr(X, w):
    """Weighted Pearson correlation matrix of the columns of X (0 for constant columns)."""
    w = w / w.sum()
    Xc = X - w @ X
    cov = (Xc * w[:, None]).T @ Xc
    sd = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        c = cov / np.outer(sd, sd)
    return np.nan_to_num(c)


def analyze(X, y, w, names, in_training=(), nbins=40, n_null=10, max_corr=0.9, min_z=3.0, seed=0):
    """One dict per column of X: separation, AUC, KS, noise level, z, correlation and selection status.
    X: (n, d) any scale (only the ordering within a column matters), y: 1 signal / 0 background, w: weights >= 0."""
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(n_null)]          # the same shuffled labels for every column
    rows = []
    for j, name in enumerate(names):
        x = X[:, j]
        edges = _edges(x, nbins)
        s, b = hist_pair(x, y, w, edges)
        sep = separation(s, b)
        null = np.array([separation(*hist_pair(x, yp, w, edges)) for yp in perms])
        auc = float(roc_auc_score(y, x, sample_weight=w))
        rows.append({"name": name, "auc_w": auc, "discrimination": max(auc, 1 - auc),
                     "direction": "signal-high" if auc >= 0.5 else "signal-low",
                     "separation": sep, "ks": ks_distance(s, b),
                     "sep_null": float(null.mean()), "sep_null_std": float(null.std()),
                     "z": float((sep - null.mean()) / max(null.std(), 1e-12)),
                     "in_training": name in set(in_training)})
    corr = weighted_corr(X, w)
    selected = []
    for j in np.argsort([-r["separation"] for r in rows], kind="stable"):
        r = rows[j]
        r["max_corr_to_selected"] = float(np.max(np.abs(corr[j, selected]))) if selected else 0.0
        if r["z"] < min_z:
            r["status"] = "insignificant"
        elif selected and r["max_corr_to_selected"] > max_corr:
            k = selected[int(np.argmax(np.abs(corr[j, selected])))]
            r["status"] = f"redundant with {names[k]}"
        else:
            r["status"] = "selected"
            selected.append(int(j))
        r["selected"] = r["status"] == "selected"
    return rows


def performance_curve(Xtr, ytr, wtr, Xte, yte, wte_train, wte_phys, order_cols, all_cols, current_cols,
                      max_rows=100000, max_iter=100, seed=0):
    """Test AUC of a boosted-tree classifier on the top-k columns of `order_cols` for growing k, plus the references
    on all columns and on `current_cols`. Trained on (a subsample of) the training rows with the training weights,
    evaluated on the test rows with `wte_train` (training-style weights) and `wte_phys` (cross-section weights)."""
    idx = np.arange(len(ytr))
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(len(idx), max_rows, replace=False))

    def fit_eval(cols):
        clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=False,
                                             random_state=seed)
        clf.fit(Xtr[idx][:, cols], ytr[idx], sample_weight=wtr[idx])
        p = clf.predict_proba(Xte[:, cols])[:, 1]
        return (float(roc_auc_score(yte, p, sample_weight=wte_train)),
                float(roc_auc_score(yte, p, sample_weight=wte_phys)))

    n = len(order_cols)
    ks = sorted({k for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50) if k < n} | {n})
    curve = [fit_eval(list(order_cols[:k])) for k in ks]
    return {"k": ks, "auc_train_w": [c[0] for c in curve], "auc_phys_w": [c[1] for c in curve],
            "ref_all": fit_eval(list(all_cols)), "ref_current": fit_eval(list(current_cols)),
            "n_all": len(all_cols), "n_current": len(current_cols)}


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_ranking(res, cat, mass, out):
    rows = sorted(res["features"], key=lambda r: r["separation"])               # best ends up on top
    y = np.arange(len(rows))
    col = [CMS_COLORS[0] if r["in_training"] else CMS_COLORS[1] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.27 * len(rows) + 2.5), sharey=True)

    ax1.barh(y, [r["separation"] for r in rows], 0.7, color=col)
    ax1.plot([r["sep_null"] for r in rows], y, "k|", ms=9, mew=1.5, label="noise level (shuffled labels)")
    sel = [i for i, r in enumerate(rows) if r["selected"]]
    ax1.plot([rows[i]["separation"] for i in sel], sel, "o", color="k", ms=5, label="selected (significant, not redundant)")
    ax1.set_xlabel(r"separation $\langle S^2\rangle$", fontsize=14)
    ax1.set_title("Separation (training weights)", fontsize=14)
    ax1.set_yticks(y)
    ax1.set_yticklabels([col_label(r["name"]) for r in rows], fontsize=11)
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CMS_COLORS[0]), plt.Rectangle((0, 0), 1, 1, color=CMS_COLORS[1]),
                        ax1.lines[0], ax1.lines[1]],
               labels=["used in training", "not used in training", "noise level (shuffled labels)",
                       "selected (significant, not redundant)"], loc="lower right", fontsize=9)
    style_axes(ax1)

    ax2.barh(y, [r["discrimination"] - 0.5 for r in rows], 0.7, left=0.5, color=col)
    ax2.axvline(0.5, color="k", lw=1)
    ax2.set_xlabel("single-feature AUC, max(AUC, 1-AUC)", fontsize=14)
    ax2.set_title("Discrimination (training weights)", fontsize=14)
    style_axes(ax2)
    ax1.set_ylim(-0.7, len(rows) - 0.3)
    fig.suptitle(f"{CAT_LABELS.get(cat, cat)}, Signal_{mass}", fontsize=15)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_performance(res, cat, mass, out):
    perf = res.get("performance")
    if not perf:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(perf["k"], perf["auc_train_w"], "o-", color=CMS_COLORS[0], lw=2, label="test AUC, training weights")
    ax.plot(perf["k"], perf["auc_phys_w"], "s--", color=CMS_COLORS[1], lw=2, label="test AUC, xsec weights")
    ax.axhline(perf["ref_all"][0], color=CMS_COLORS[0], ls=":", lw=1.5, label=f"all {perf['n_all']} features")
    ax.axhline(perf["ref_current"][0], color=CMS_COLORS[2], ls=":", lw=1.5,
               label=f"features used now ({perf['n_current']})")
    ax.set_xlabel("number of features (top of the non-redundant separation ranking)", fontsize=13)
    ax.set_ylabel("AUC on the untouched test half", fontsize=13)
    ax.set_title(f"{CAT_LABELS.get(cat, cat)}, Signal_{mass}: boosted-tree proxy", fontsize=14)
    ax.legend(fontsize=10, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_vs_mass(cat, out):
    """Heat map of the separation of every feature for every mass that has a json file ('x' = selected)."""
    data = {}
    for m in MASSES:
        f = SELECTION_DIR / cat / f"Signal_{m}.json"
        if f.exists():
            data[m] = {r["name"]: r for r in json.loads(f.read_text())["features"]}
    if len(data) < 2:
        return
    masses = sorted(data)
    names = list(data[masses[0]])
    M = np.array([[data[m][n]["separation"] if n in data[m] else np.nan for m in masses] for n in names])
    order = np.argsort(-np.nanmean(M, axis=1))
    names = [names[i] for i in order]
    M = M[order]
    fig, ax = plt.subplots(figsize=(1.0 * len(masses) + 4, 0.27 * len(names) + 2))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(masses)))
    ax.set_xticklabels([str(m) for m in masses], fontsize=12)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([col_label(n) for n in names], fontsize=10)
    for i, n in enumerate(names):
        for j, m in enumerate(masses):
            if n in data[m]:
                ax.text(j, i, ("x " if data[m][n]["selected"] else "") + f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=6.5, color="w" if M[i, j] < 0.6 * np.nanmax(M) else "k")
    ax.set_xlabel("signal mass [GeV]", fontsize=14)
    ax.set_title(f"{CAT_LABELS.get(cat, cat)}: separation  (x = selected)", fontsize=14)
    fig.colorbar(im, ax=ax, label=r"$\langle S^2\rangle$")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# driver (the only part that needs coffea / the training pipeline)
# ---------------------------------------------------------------------------
def load_all_features(dataset, cat, mass, fold, scheme, min_events, exclude):
    """Training data (train + val rows, scaled, training weights) and the test half, with EVERY saved variable."""
    signal = f"Signal_{mass}"
    feats = dataset.output["features"]
    bkgs = [s for s in feats["noEFT"] if not s.startswith("Signal_") and s != "tt"]   # as concatenate_features
    use = [v for v in feats[cat][signal]
           if v not in exclude and all(v in feats["noEFT"][s] for s in bkgs)]
    current = list(dataset.training_features)
    dataset.training_features = use
    try:
        data = dataset.get_training_data(signal=signal, cat=cat, scheme=scheme, min_events=min_events, fold=fold)
        groups = dataset.feature_groups(signal, cat)
        w_te_train = test_weights(dataset, data, "train")
        w_te_phys = test_weights(dataset, data, "physical")
    finally:
        dataset.training_features = current
        dataset.fitted = None                    # the scaler now belongs to a different column set
    names, cur_cols = [], []
    for var, cols in groups.items():
        for k, c in enumerate(cols):
            names.append(var if len(cols) == 1 else f"{var}[{k}]")
            if var in current:
                cur_cols.append(c)
    return data, names, cur_cols, w_te_train, w_te_phys


def run_one(dataset, cat, mass, a):
    data, names, cur_cols, w_te_train, w_te_phys = load_all_features(
        dataset, cat, mass, a.fold, a.scheme, a.min_events, a.exclude)
    X = np.vstack([data.X_train, data.X_val])
    y = np.concatenate([data.y_train, data.y_val])
    w = np.concatenate([data.w_train, data.w_val]).astype(np.float64)
    print(f"   {len(names)} feature columns, {len(y)} training rows ({int(y.sum())} signal), "
          f"dropped from training: {data.dropped or 'none'}")
    rows = analyze(X, y, w, names, in_training={names[c] for c in cur_cols}, nbins=a.bins, n_null=a.n_null,
                   max_corr=a.max_corr, min_z=a.min_z, seed=a.seed)
    res = {"cat": cat, "mass": mass, "fold": a.fold, "scheme": a.scheme, "bins": a.bins, "max_corr": a.max_corr,
           "min_z": a.min_z, "n_rows": int(len(y)), "features": sorted(rows, key=lambda r: -r["separation"])}
    if not a.no_performance:
        order = [names.index(r["name"]) for r in res["features"] if r["selected"]]
        print(f"   boosted-tree check with up to {len(order)} selected features ...")
        res["performance"] = performance_curve(X, y, w, data.X_test, data.y_test, w_te_train, w_te_phys,
                                               order, list(range(len(names))), cur_cols,
                                               max_rows=a.bdt_rows, seed=a.seed)
    return res


def save(res, cat, mass):
    d = SELECTION_DIR / cat
    d.mkdir(parents=True, exist_ok=True)
    (d / f"Signal_{mass}.json").write_text(json.dumps(res, indent=1))
    cols = ["name", "separation", "z", "auc_w", "discrimination", "direction", "ks", "sep_null", "sep_null_std",
            "max_corr_to_selected", "status", "in_training"]
    with open(d / f"Signal_{mass}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(res["features"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=CATS)
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=MASSES)
    p.add_argument("--fold", type=int, choices=[0, 1], default=0,
                   help="use the training half of this fold, test on its test half (default 0)")
    p.add_argument("--scheme", default=TRAIN_SCHEME, help=f"training weights (default {TRAIN_SCHEME})")
    p.add_argument("--min-events", type=int, default=TRAIN_MIN_EVENTS)
    p.add_argument("--exclude", nargs="*", default=["s_hat"],
                   help="saved variables to leave out (default: s_hat, not reconstructable in data)")
    p.add_argument("--bins", type=int, default=40, help="histogram bins for the separation (default 40)")
    p.add_argument("--n-null", type=int, default=10, help="label shuffles for the noise level (default 10)")
    p.add_argument("--min-z", type=float, default=3.0, help="significance needed over the noise level (default 3)")
    p.add_argument("--max-corr", type=float, default=0.9, help="|rho| above which a feature is redundant (default 0.9)")
    p.add_argument("--no-performance", action="store_true", help="skip the boosted-tree check (much faster)")
    p.add_argument("--bdt-rows", type=int, default=100000, help="training rows of the boosted-tree check (default 100000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plots-only", action="store_true", help="redraw the plots from the saved json files")
    a = p.parse_args()

    dataset = None
    if not a.plots_only:
        from tttg.data.features import PrepareFeaturesForTraning
        dataset = PrepareFeaturesForTraning()

    for cat in a.cats:
        for m in a.masses:
            print(f"[{cat}] Signal_{m}")
            f = SELECTION_DIR / cat / f"Signal_{m}.json"
            if a.plots_only:
                if not f.exists():
                    print(f"   skipped: {f} not found")
                    continue
                res = json.loads(f.read_text())
            else:
                res = run_one(dataset, cat, m, a)
                save(res, cat, m)
            plot_ranking(res, cat, m, SELECTION_PLOT_DIR / cat / f"feature_ranking_{m}.png")
            plot_performance(res, cat, m, SELECTION_PLOT_DIR / cat / f"feature_performance_{m}.png")
            sel = [r["name"] for r in res["features"] if r["selected"]]
            print(f"   selected {len(sel)}/{len(res['features'])}: {', '.join(sel)}")
        plot_vs_mass(cat, SELECTION_PLOT_DIR / cat / "feature_separation_vs_mass.png")


if __name__ == "__main__":
    main()
