"""Which input features does the trained NN use?  Input-gradient importance per (category, signal mass).

Importance of feature i = weighted mean over the TEST half of |d logit / d x_i|, with x the standardised input
the network sees, for every input COLUMN separately (vector features such as jet_pt are shown as jet_pt[0],
jet_pt[1], ...), as a share of the total (sums to 100 %). The dashed line is the share every input would have if
they were all equally important. It measures how strongly the network output reacts to the input. Because the
gradient is taken with respect to the standardised inputs, the inputs are comparable.

Weights (the unweighted mean is NOT used):
  --weights train     (default) the weights of the training loss: per-process weights of the training scheme
                      (config.TRAIN_SCHEME, read from models/<cat>/Signal_<m>_fold<f>.json), processes dropped
                      from the training have weight 0, signal scaled so signal and background have the same total.
  --weights physical  the cross-section weights of the limit histograms (xsec * lumi * 2 / N_gen), with the same
                      signal/background balance.

Every (fold, ensemble member) is one network; the bar is the mean over the networks and the error bar their spread
(zero if there is only one network). Every fold is evaluated on its own test half, which its networks never saw.

Caveat: this is the sensitivity of the network, not of its performance. Strongly correlated features (pT's, DeltaR's,
S_T / H_T ...) share their information, so the gradient can be split between them or large for a feature that is
redundant.

Writes
    results/feature_importance/<cat>/Signal_<m>.json
    plots/feature_importance/<cat>/feature_importance_<m>.png         bars: one mass
    plots/feature_importance/<cat>/feature_importance_vs_mass.png     heat map: all masses of this category

Examples
    python -m tttg.training.feature_importance                         # all categories and masses
    python -m tttg.training.feature_importance --cats noEFT --masses 500 1000
    python -m tttg.training.feature_importance --weights physical
    python -m tttg.training.feature_importance --plots-only            # redraw from the saved json files
"""
import argparse
import json

import numpy as np
import matplotlib.pyplot as plt

from tttg.config import (CAT_LABELS, CATS, MASSES, PLOT_DIR, RESULTS_DIR, TRAIN_MIN_EVENTS, TRAIN_SCHEME,
                         model_path, model_paths)
from tttg.plotting.style import CMS_COLORS, style_axes

IMPORTANCE_DIR = RESULTS_DIR / "feature_importance"
IMPORTANCE_PLOT_DIR = PLOT_DIR / "feature_importance"

# Reconstruction (event_selector.py):  W = lepton + neutrino,  t = W + leading b-jet,  T = t + leading non-b jet
# (the vector-like top candidate).  j = leading non-b jet, b = leading b-jet.  The delta_phi features are stored as
# cos|Delta phi|.  A feature that is not listed here (e.g. a newly added one) is drawn with its raw name.
FEATURE_LABELS = {
    "lepton_pt": r"$p_T^{\ell}$",
    "lepton_eta": r"$\eta^{\ell}$",
    "jet_pt": r"$p_T^{j}$",
    "jet_eta": r"$\eta^{j}$",
    "bjet_pt": r"$p_T^{b}$",
    "bjet_eta": r"$\eta^{b}$",
    "met_pt": r"$p_T^{\mathrm{miss}}$",
    "met_eta": r"$\eta^{\mathrm{miss}}$",
    "s_t": r"$S_T$",
    "ht_goodJets": r"$H_T$",
    "m_wt": r"$m_T^{W}$",
    "W_pt": r"$p_T^{W}$",
    "top_mass": r"$m_{t}$",
    "top_pt": r"$p_T^{t}$",
    "top_eta": r"$\eta^{t}$",
    "t_mass": r"$m_{T}$",
    "t_pt": r"$p_T^{T}$",
    "t_eta": r"$\eta^{T}$",
    "njets": r"$N_{j}$",
    "nbjets": r"$N_{b}$",
    # angular distances: DeltaR(object1, object2)
    "delta_r_ljet": r"$\Delta R(\ell,j)$",
    "delta_r_lbjet": r"$\Delta R(\ell,b)$",
    "delta_r_wl": r"$\Delta R(W,\ell)$",
    "delta_r_wjet": r"$\Delta R(W,j)$",
    "delta_r_wbjet": r"$\Delta R(W,b)$",
    "delta_r_topl": r"$\Delta R(t,\ell)$",
    "delta_r_topjet": r"$\Delta R(t,j)$",
    "delta_r_topbjet": r"$\Delta R(t,b)$",
    "delta_r_tl": r"$\Delta R(T,\ell)$",
    "delta_r_tjet": r"$\Delta R(T,j)$",
    "delta_r_tbjet": r"$\Delta R(T,b)$",
    "delta_r_wtop": r"$\Delta R(W,t)$",
    "delta_r_wt": r"$\Delta R(W,T)$",
    "delta_r_ttop": r"$\Delta R(T,t)$",
    # cos of the azimuthal angle between the objects
    "delta_phi_ljet": r"$\cos\Delta\phi(\ell,j)$",
    "delta_phi_lbjet": r"$\cos\Delta\phi(\ell,b)$",
    "delta_phi_wl": r"$\cos\Delta\phi(W,\ell)$",
    "delta_phi_wjet": r"$\cos\Delta\phi(W,j)$",
    "delta_phi_wbjet": r"$\cos\Delta\phi(W,b)$",
    "delta_phi_topl": r"$\cos\Delta\phi(t,\ell)$",
    "delta_phi_topjet": r"$\cos\Delta\phi(t,j)$",
    "delta_phi_topbjet": r"$\cos\Delta\phi(t,b)$",
    "delta_phi_tl": r"$\cos\Delta\phi(T,\ell)$",
    "delta_phi_tjet": r"$\cos\Delta\phi(T,j)$",
    "delta_phi_tbjet": r"$\cos\Delta\phi(T,b)$",
    "delta_phi_wtop": r"$\cos\Delta\phi(W,t)$",
    "delta_phi_wt": r"$\cos\Delta\phi(W,T)$",
    "delta_phi_ttop": r"$\cos\Delta\phi(T,t)$",
}


def label(name):
    """Plot label of a column; the k-th entry of a vector feature is named  <feature>[k]  (pT-ordered)."""
    base, _, idx = name.partition("[")
    lab = FEATURE_LABELS.get(base, base)
    return f"{lab} [{idx[:-1]}]" if idx else lab


# ---------------------------------------------------------------------------
# weights and models (the only parts that need torch / coffea)
# ---------------------------------------------------------------------------
def test_weights(dataset, data, kind):
    """Weight of every row of data.X_test (same order). See the module docstring for 'train' / 'physical'."""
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


def load_members(paths, input_dim, device):
    import torch
    from tttg.training.model import OptimizedHEPClassifier
    models = []
    for p in paths:
        m = OptimizedHEPClassifier(input_dim=input_dim)
        m.load_state_dict(torch.load(p, weights_only=True))
        models.append(m.to(device).eval())
    return models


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
# importance
# ---------------------------------------------------------------------------
def gradient_shares(grad_fns, X, w, groups):
    """One {feature: share} dict per network; shares sum to 1. grad_fns: list of fn(X, w) -> per-column value."""
    out = []
    for fn in grad_fns:
        per_col = fn(X, w)
        per_feat = {n: float(per_col[c].sum()) for n, c in groups.items()}
        tot = sum(per_feat.values()) or 1.0
        out.append({n: v / tot for n, v in per_feat.items()})
    return out


def summarize(shares, groups):
    """Mean and spread (std) of the share over all networks (folds x ensemble members)."""
    return {"n_networks": len(shares),
            "features": {n: {"gradient_share_mean": float(np.mean([s[n] for s in shares])),
                             "gradient_share_std": float(np.std([s[n] for s in shares]))} for n in groups}}


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_one(res, cat, mass, out):
    feats = res["features"]
    order = sorted(feats, key=lambda n: feats[n]["gradient_share_mean"])          # largest ends up on top
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(order) + 2.2))
    ax.barh(y, [100 * feats[n]["gradient_share_mean"] for n in order], 0.7,
            xerr=[100 * feats[n]["gradient_share_std"] for n in order], color=CMS_COLORS[0],
            error_kw={"elinewidth": 1.5, "capsize": 3})
    ax.axvline(100.0 / len(order), color="k", ls="--", lw=1.2, label="equal share of every input")
    ax.legend(loc="center right", fontsize=10)
    ax.set_yticks(y)
    ax.set_yticklabels([label(n) for n in order], fontsize=12 if len(order) < 40 else 9)
    ax.set_xlabel(r"share of the mean $|\partial\,\mathrm{logit}/\partial x|$  [%]", fontsize=14)
    ax.set_title(f"{CAT_LABELS.get(cat, cat)}, Signal_{mass}", fontsize=15)
    ax.text(0.98, 0.03, res.get("weights_label", ""), transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    style_axes(ax)
    ax.set_ylim(-0.7, len(order) - 0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_vs_mass(cat, out):
    """Heat map of the share (%) of every feature for every mass that has a json file."""
    data, stale = {}, []
    for m in MASSES:
        f = IMPORTANCE_DIR / cat / f"Signal_{m}.json"
        if f.exists():
            res = json.loads(f.read_text())
            if res.get("per_column"):
                data[m] = res["features"]
            else:
                stale.append(m)       # written by the old version that summed jet_pt / jet_eta / bjet_pt into one bar
    if stale:
        print(f"[{cat}] heat map: skipped masses {stale} (old-format results, re-run them to include them)")
    if len(data) < 2:
        print(f"[{cat}] heat map needs at least 2 masses in the new format, found {len(data)}")
        return
    masses = sorted(data)
    names = list(data[masses[0]])
    M = 100 * np.array([[data[m][n]["gradient_share_mean"] if n in data[m] else np.nan for m in masses]
                        for n in names])
    order = np.argsort(-np.nan_to_num(np.nanmean(M, axis=1)))
    M, names = M[order], [names[i] for i in order]

    fig, ax = plt.subplots(figsize=(1.0 * len(masses) + 4, 0.3 * len(names) + 2))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(masses)))
    ax.set_xticklabels([str(m) for m in masses], fontsize=12)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([label(n) for n in names], fontsize=12)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="w" if M[i, j] < 0.6 * np.nanmax(M) else "k")
    ax.set_xlabel("signal mass [GeV]", fontsize=14)
    ax.set_title(f"{CAT_LABELS.get(cat, cat)}: input-gradient importance [%]", fontsize=14)
    fig.colorbar(im, ax=ax, label="%")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _training_setup(cat, mass, fold):
    """(scheme, min_events) the networks of this fold were trained with (models/.../Signal_<m>_fold<f>.json)."""
    f = model_path(cat, mass, fold=fold).with_suffix(".json")
    if f.exists():
        info = json.loads(f.read_text())
        return info.get("scheme", TRAIN_SCHEME), info.get("min_events", TRAIN_MIN_EVENTS)
    print(f"   warning: {f.name} not found, using config.TRAIN_SCHEME / TRAIN_MIN_EVENTS")
    return TRAIN_SCHEME, TRAIN_MIN_EVENTS


def importance_for(dataset, cat, mass, weights_kind, max_events, seed, device):
    signal = f"Signal_{mass}"
    # ONE entry per input column. Vector features (jet_pt, jet_eta, bjet_pt) are NOT summed into one bar: a sum over
    # 8 columns would get ~8x the share of a scalar feature just from having more inputs.
    groups = {(var if len(cols) == 1 else f"{var}[{k}]"): [c]
              for var, cols in dataset.feature_groups(signal, cat).items() for k, c in enumerate(cols)}
    shares, schemes = [], set()
    for fold in (0, 1):
        paths = model_paths(cat, mass, fold)
        if not paths:
            print(f"   fold {fold}: no trained model for {cat} {signal}, skipped")
            continue
        scheme, min_events = _training_setup(cat, mass, fold)
        schemes.add(scheme)
        data = dataset.get_training_data(signal=signal, cat=cat, scheme=scheme, min_events=min_events, fold=fold)
        X, w = data.X_test, test_weights(dataset, data, weights_kind)
        if max_events and len(X) > max_events:
            idx = np.sort(np.random.default_rng(seed + fold).choice(len(X), max_events, replace=False))
            X, w = X[idx], w[idx]
        models = load_members(paths, X.shape[1], device)
        print(f"   fold {fold}: {len(models)} network(s), {len(X)} test events, "
              f"{int((w > 0).sum())} with non-zero weight, {len(groups)} features")
        shares += gradient_shares([torch_grad_fn(m, device) for m in models], X, w, groups)
    if not shares:
        raise FileNotFoundError(f"no fold models for {cat} {signal}; run tttg.training.train_eval first")
    res = summarize(shares, groups)
    scheme_txt = "/".join(sorted(schemes))
    res["per_column"] = True          # marks the new format (one entry per input column) for plot_vs_mass
    res["weights"] = weights_kind
    res["weights_label"] = (f"training weights ({scheme_txt})" if weights_kind == "train"
                            else "physical (xsec) weights, class-balanced")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cats", nargs="+", choices=CATS, default=CATS)
    p.add_argument("--masses", nargs="+", type=int, choices=MASSES, default=MASSES)
    p.add_argument("--weights", choices=["train", "physical"], default="train",
                   help="event weights of the average: training-loss weights (default) or physical xsec weights")
    p.add_argument("--max-events", type=int, default=0,
                   help="random subsample of the test half per fold, for speed (default 0 = all events)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plots-only", action="store_true", help="redraw the plots from the saved json files")
    args = p.parse_args()

    dataset, device = None, None
    if not args.plots_only:
        import torch
        from tttg.data.features import PrepareFeaturesForTraning
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = PrepareFeaturesForTraning()

    for cat in args.cats:
        for m in args.masses:
            f = IMPORTANCE_DIR / cat / f"Signal_{m}.json"
            print(f"[{cat}] Signal_{m}")
            if args.plots_only:
                if not f.exists():
                    print(f"   skipped: {f} not found")
                    continue
                res = json.loads(f.read_text())
            else:
                res = importance_for(dataset, cat, m, args.weights, args.max_events, args.seed, device)
                res.update({"cat": cat, "mass": m, "max_events": args.max_events})
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(res, indent=1))
            plot_one(res, cat, m, IMPORTANCE_PLOT_DIR / cat / f"feature_importance_{m}.png")
            top = sorted(res["features"].items(), key=lambda kv: -kv[1]["gradient_share_mean"])[:5]
            print("   top 5:", ", ".join(f"{n} {100 * v['gradient_share_mean']:.1f}%" for n, v in top))
        plot_vs_mass(cat, IMPORTANCE_PLOT_DIR / cat / "feature_importance_vs_mass.png")


if __name__ == "__main__":
    main()