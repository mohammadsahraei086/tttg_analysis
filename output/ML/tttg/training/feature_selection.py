"""Which of the SAVED features are worth feeding to the NN?  Quantitative separation/discrimination per feature,
and the SENSITIVITY of the analysis as a function of the number of input features.

For every (category, signal mass) the script takes ALL variables stored in the coffea file (not only the ones in
PrepareFeaturesForTraning.training_features), builds the training data exactly like the training does (same events,
same scaler, same weights) and uses ONLY the training half of the chosen fold (train + validation rows) to rank the
features, so the test half stays untouched and the selection does not leak into the performance numbers.

Per feature (every column of a vector feature such as jet_pt separately; all numbers use the TRAINING weights:
per-process weights of config.TRAIN_SCHEME, class-balanced; --scheme / --min-events change them):
  auc_w        weighted single-feature ROC AUC; `discrimination` = max(AUC, 1 - AUC) (0.5 = none, 1 = perfect)
  separation   TMVA separation <S^2> = 1/2 sum_bins (s_i - b_i)^2 / (s_i + b_i) of the weighted, unit-area signal
               and background histograms (0 = identical, 1 = no overlap). Main ranking variable.
  ks           Kolmogorov-Smirnov distance of the same two histograms
  sep_null, z  separation expected from pure statistical noise, from shuffling the labels `--n-null` times, and
               z = (separation - null mean) / null std. A feature needs z >= --min-z to count as significant.
  redundancy   weighted Pearson correlation between features. Going down the separation ranking, a feature is
               'selected' unless it is insignificant or has |rho| > --max-corr with an already selected one.

Performance vs number of features (skipped with --no-performance)
  For growing k the SAME network as in the analysis (OptimizedHEPClassifier, same loss weights, same early
  stopping) is trained on the top-k selected features (--nn-seeds seeds, mean +- std is plotted), next to the network
  on ALL features and on the features currently used in training. Every network is evaluated on the untouched test
  half of the chosen fold with the physical (cross-section) weights, and the score distribution is turned into
  the quantity that matters for the paper, the expected sensitivity:
      limit    expected median 95% CL upper limit on mu from the pyhf chain of tttg/limits/pyhf_limits.py
               (NN_BINS bins on [0,1], rebin() for the background MC statistics, total background with the
               config.BKG_REL_UNC normalisation uncertainty and the MC-stat gammas; NO signal systematics, which
               hardly change the ranking). Lower is better.
      z_shape  sqrt(sum_bins S^2/B) over the same rebinned bins (a cheap proxy of the limit, higher is better)
      auc      physically weighted, class-normalised AUC (stored in the json, not plotted)
  Only ONE fold's test half is used, so the absolute limit is worse than the final 2-fold one (half the MC events,
  weights x2); only the dependence on the feature set is meaningful.

  --bdt switches the boosted-tree cross-check ON (default OFF). It then appears as a second curve in the plot and
  in the json, evaluated with exactly the same sensitivity measures as the NN.

Writes
    results/feature_selection/<cat>/Signal_<m>.json / .csv           all numbers
    plots/feature_selection/<cat>/feature_ranking_<m>.png            separation and AUC per feature
    plots/feature_selection/<cat>/feature_performance_<m>.png        sensitivity vs number of features
    plots/feature_selection/<cat>/feature_separation_vs_mass.png     heat map over the masses

Examples
    python -m tttg.training.feature_selection --cats noEFT --masses 500 1000
    python -m tttg.training.feature_selection --cats noEFT --masses 1000 --nn-seeds 5 --ks 5 10 20 30 40
    python -m tttg.training.feature_selection --cats noEFT --masses 1000 --bdt     # add the boosted-tree curve
    python -m tttg.training.feature_selection --no-performance                     # ranking only (fast)
    python -m tttg.training.feature_selection --plots-only --plot-metric z_shape   # redraw from the json files
"""
import argparse
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from tttg.config import (CAT_LABELS, CATS, EPOCHS, MASSES, NN_BINS, PATIENCE, PLOT_DIR, RESULTS_DIR,
                         SIG_SYSTS, TRAIN_MIN_EVENTS, TRAIN_SCHEME)
from tttg.plotting.style import CMS_COLORS, style_axes
from tttg.training.feature_importance import FEATURE_LABELS, test_weights

SELECTION_DIR = RESULTS_DIR / "feature_selection"
SELECTION_PLOT_DIR = PLOT_DIR / "feature_selection"

DEFAULT_KS = (5, 10, 15, 20, 25, 30, 40, 50)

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


# ---------------------------------------------------------------------------
# sensitivity of a score distribution (the quantity shown in the performance plot)
# ---------------------------------------------------------------------------
def sensitivity(score, y, w, nbins=NN_BINS, n_scan=40, with_limit=True):
    """Expected sensitivity of a classifier output on the test half.

    score: classifier output in [0, 1];  y: 1 signal / 0 background;  w: PHYSICAL weights (signal: xsec*lumi*2/N_gen,
    background likewise, i.e. the yield of the half sample is the full yield).
    Returns {"limit": expected median mu limit (pyhf), "z_shape": sqrt(sum S^2/B), "auc": class-normalised weighted AUC}.
    Same steps as tttg/limits/pyhf_limits.py: histogram on [0,1] -> rebin() -> pyhf model -> CLs scan, but with one
    total background and without signal systematics. A score of exactly 1.0 (float32 sigmoid saturates) is kept in
    the last bin here (the final limit chain loses these events, see diagnostics/bkg_nn_histograms.py)."""
    from tttg.limits.pyhf_limits import extract_limit, merge_groups, rebin

    score = np.nan_to_num(np.asarray(score, dtype=float), nan=0.0)
    s = np.clip(score, 0.0, 1.0 - 1e-9)
    edges = np.linspace(0.0, 1.0, nbins + 1)
    sig, bkg = y == 1, y == 0
    S, _ = np.histogram(s[sig], edges, weights=w[sig])
    Vs, _ = np.histogram(s[sig], edges, weights=w[sig] ** 2)
    B, _ = np.histogram(s[bkg], edges, weights=w[bkg])
    Vb, _ = np.histogram(s[bkg], edges, weights=w[bkg] ** 2)

    zeros = {f"{n}_unc": np.zeros(nbins) for n in SIG_SYSTS}
    S_, B_, V_, rel, groups = rebin(S, B, Vb, zeros)
    ok = B_ > 0
    z = float(np.sqrt(np.sum(S_[ok] ** 2 / B_[ok])))

    limit = float("nan")
    if with_limit:
        try:
            res = extract_limit(S_, {"background": (B_, V_)}, rel, Vs=merge_groups(Vs, groups),
                                use_sig_syst=False, n_scan=n_scan)
            limit = float(res["expected"][2])
        except Exception as e:                                   # a failed fit must not stop the scan
            print(f"      (limit fit failed: {type(e).__name__}: {e})")

    wc = w.astype(float).copy()                                  # class-normalised: only the composition matters
    wc[sig] /= wc[sig].sum()
    wc[bkg] /= wc[bkg].sum()
    return {"limit": limit, "z_shape": z, "auc": float(roc_auc_score(y, score, sample_weight=wc))}


# ---------------------------------------------------------------------------
# classifiers evaluated on a column subset
# ---------------------------------------------------------------------------
def train_nn(Xtr, ytr, wtr, Xva, yva, wva, seed, epochs, patience, device):
    """The analysis network (OptimizedHEPClassifier, AdamW + OneCycleLR per batch, weighted BCE, grad clip 1, batch 256,
    early stopping on the weighted validation AUC), trained on the given columns. NOTHING is written to models/."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from tttg.training.model import OptimizedHEPClassifier

    torch.manual_seed(seed)
    model = OptimizedHEPClassifier(Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.002)
    ds = TensorDataset(torch.FloatTensor(Xtr), torch.FloatTensor(ytr).reshape(-1, 1),
                       torch.FloatTensor(wtr).reshape(-1, 1))
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed),
                        drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002, steps_per_epoch=len(loader), epochs=epochs,
                                                pct_start=0.3)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    xva = torch.FloatTensor(Xva).to(device)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad()
            loss = (crit(model(xb), yb) * wb).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(xva)).cpu().numpy().ravel()
        auc = roc_auc_score(yva, p, sample_weight=wva)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def nn_scores(model, Xte, device, chunk=65536):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), chunk):
            xb = torch.FloatTensor(Xte[i:i + chunk]).to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy().ravel())
    return np.concatenate(out)


def performance_curve(data, w_phys, order_cols, all_cols, current_cols, ks=DEFAULT_KS, nn_seeds=3, epochs=EPOCHS,
                      patience=PATIENCE, use_bdt=False, bdt_rows=100000, max_iter=100, n_scan=40, seed=0):
    """Sensitivity vs number of features. data: TrainingData of the chosen fold; w_phys: physical weight of every
    test row; order_cols: columns of the selected features, best first.
    Returns {"k": [...], "nn": {"curve": [...], "all": ..., "current": ...}, ["bdt": {...}]} where every entry is
    {"limit": [per seed], "z_shape": [per seed], "auc": [per seed]}."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xte, yte = data.X_test, data.y_test

    def eval_nn(cols):
        cols = list(cols)
        rows = []
        for s in range(nn_seeds):
            model = train_nn(data.X_train[:, cols], data.y_train, data.w_train, data.X_val[:, cols], data.y_val,
                             data.w_val, seed + s, epochs, patience, device)
            rows.append(sensitivity(nn_scores(model, Xte[:, cols], device), yte, w_phys, n_scan=n_scan))
        return {key: [r[key] for r in rows] for key in rows[0]}

    if use_bdt:
        Xtv = np.vstack([data.X_train, data.X_val])
        ytv = np.concatenate([data.y_train, data.y_val])
        wtv = np.concatenate([data.w_train, data.w_val]).astype(np.float64)
        idx = np.arange(len(ytv))
        if len(idx) > bdt_rows:
            idx = np.sort(np.random.default_rng(seed).choice(len(idx), bdt_rows, replace=False))

        def eval_bdt(cols):
            cols = list(cols)
            clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=False,
                                                 random_state=seed)
            clf.fit(Xtv[idx][:, cols], ytv[idx], sample_weight=wtv[idx])
            r = sensitivity(clf.predict_proba(Xte[:, cols])[:, 1], yte, w_phys, n_scan=n_scan)
            return {key: [r[key]] for key in r}

    n = len(order_cols)
    ks = sorted({k for k in ks if 0 < k < n} | {n})
    res = {"k": ks, "n_all": len(all_cols), "n_current": len(current_cols), "nn_seeds": nn_seeds, "n_scan": n_scan}
    models = {"nn": eval_nn}
    if use_bdt:
        models["bdt"] = eval_bdt
    for name, fn in models.items():
        print(f"   [{name}] sensitivity vs number of features: k = {ks}, all ({len(all_cols)}), "
              f"current ({len(current_cols)})")
        curve = []
        for k in ks:
            curve.append(fn(order_cols[:k]))
            print(f"      k={k:>3}  limit {np.nanmean(curve[-1]['limit']):.4g}  z_shape {np.nanmean(curve[-1]['z_shape']):.4g}")
        res[name] = {"curve": curve, "all": fn(all_cols), "current": fn(current_cols)}
        print(f"      all     limit {np.nanmean(res[name]['all']['limit']):.4g}   "
              f"current limit {np.nanmean(res[name]['current']['limit']):.4g}")
    return res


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


_METRIC_LABEL = {"limit": r"expected 95% CL limit on $\mu$  (lower is better)",
                 "z_shape": r"$\sqrt{\sum_{\rm bins} S^2/B}$  (higher is better)"}


def _mean_std(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std())) if len(v) else (np.nan, 0.0)


def plot_performance(res, cat, mass, out, metric="limit"):
    perf = res.get("performance")
    if not perf or "nn" not in perf:            # nothing, or the old AUC-only format
        return
    fig, ax = plt.subplots(figsize=(8, 5.5))
    style = {"nn": ("o-", CMS_COLORS[0], "NN"), "bdt": ("s--", CMS_COLORS[1], "boosted trees (cross-check)")}
    for name in ("nn", "bdt"):
        if name not in perf:
            continue
        fmt, color, lab = style[name]
        m = np.array([_mean_std(c[metric]) for c in perf[name]["curve"]])
        ax.errorbar(perf["k"], m[:, 0], yerr=m[:, 1], fmt=fmt, color=color, lw=2, capsize=3,
                    label=f"{lab}: top-$k$ selected features")
        for key, ls, txt in (("all", ":", f"all {perf['n_all']} features"),
                             ("current", "-.", f"features used now ({perf['n_current']})")):
            mu, sd = _mean_std(perf[name][key][metric])
            c = color if key == "all" else CMS_COLORS[2]
            if name == "nn" or key == "all":
                ax.axhline(mu, color=c, ls=ls, lw=1.5, label=f"{lab}, {txt}" if name == "bdt" else txt)
            if sd > 0 and name == "nn":
                ax.axhspan(mu - sd, mu + sd, color=c, alpha=0.12)
    ax.set_xlabel("number of features (top of the non-redundant separation ranking)", fontsize=13)
    ax.set_ylabel(_METRIC_LABEL[metric], fontsize=13)
    ax.set_title(f"{CAT_LABELS.get(cat, cat)}, Signal_{mass}", fontsize=14)
    ax.legend(fontsize=9, loc="best")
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
    finally:
        dataset.training_features = current
        dataset.fitted = None                    # the scaler now belongs to a different column set
    names, cur_cols = [], []
    for var, cols in groups.items():
        for k, c in enumerate(cols):
            names.append(var if len(cols) == 1 else f"{var}[{k}]")
            if var in current:
                cur_cols.append(c)
    return data, names, cur_cols


def physical_test_weights(dataset, data, signal):
    """Yield weight of every test row: xsec*lumi*2/N_gen for the background (data.w_test) and the same for the signal
    (nominal variation = ratio 1). The test half carries half of the events, hence the 2."""
    from tttg.data.weights import physical_event_weight
    w = np.asarray(data.w_test, dtype=np.float64).copy()
    w[data.y_test == 1] = physical_event_weight(dataset.output["metadata"], signal)
    return w


def run_one(dataset, cat, mass, a):
    signal = f"Signal_{mass}"
    data, names, cur_cols = load_all_features(dataset, cat, mass, a.fold, a.scheme, a.min_events, a.exclude)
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
        print(f"   sensitivity check with up to {len(order)} selected features"
              f"{' (+ boosted trees)' if a.bdt else ''} ...")
        res["performance"] = performance_curve(
            data, physical_test_weights(dataset, data, signal), order, list(range(len(names))), cur_cols,
            ks=a.ks, nn_seeds=a.nn_seeds, epochs=a.nn_epochs, patience=a.nn_patience, use_bdt=a.bdt,
            bdt_rows=a.bdt_rows, n_scan=a.n_scan, seed=a.seed)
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
    p.add_argument("--exclude", nargs="*", default=["s_hat", 'jet_shape', 'bjet_shape', 'ht_goodJets'],
                   help="saved variables to leave out (default: s_hat, not reconstructable in data)")
    p.add_argument("--bins", type=int, default=40, help="histogram bins for the separation (default 40)")
    p.add_argument("--n-null", type=int, default=10, help="label shuffles for the noise level (default 10)")
    p.add_argument("--min-z", type=float, default=3.0, help="significance needed over the noise level (default 3)")
    p.add_argument("--max-corr", type=float, default=0.9, help="|rho| above which a feature is redundant (default 0.9)")
    p.add_argument("--no-performance", action="store_true", help="skip the sensitivity-vs-features check (much faster)")
    p.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS),
                   help="numbers of top-ranked features to evaluate (the full selected set is always added)")
    p.add_argument("--nn-seeds", type=int, default=1,
                   help="networks (seeds) trained per feature set; mean +- std is plotted (default 1)")
    p.add_argument("--nn-epochs", type=int, default=EPOCHS, help=f"max epochs per network (default {EPOCHS})")
    p.add_argument("--nn-patience", type=int, default=PATIENCE, help=f"early-stopping patience (default {PATIENCE})")
    p.add_argument("--n-scan", type=int, default=40, help="mu points of the CLs scan per limit (default 40)")
    p.add_argument("--bdt", action=argparse.BooleanOptionalAction, default=False,
                   help="ALSO evaluate the boosted-tree cross-check and show it in the plot/json "
                        "(default off; --no-bdt switches it off explicitly)")
    p.add_argument("--bdt-rows", type=int, default=100000, help="training rows of the boosted-tree check (default 100000)")
    p.add_argument("--plot-metric", choices=["limit", "z_shape"], default="limit",
                   help="quantity on the y axis of the performance plot (default limit; also with --plots-only)")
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
            plot_performance(res, cat, m, SELECTION_PLOT_DIR / cat / f"feature_performance_{m}.png",
                             metric=a.plot_metric)
            sel = [r["name"] for r in res["features"] if r["selected"]]
            print(f"   selected {len(sel)}/{len(res['features'])}: {', '.join(sel)}")
        plot_vs_mass(cat, SELECTION_PLOT_DIR / cat / "feature_separation_vs_mass.png")


if __name__ == "__main__":
    main()