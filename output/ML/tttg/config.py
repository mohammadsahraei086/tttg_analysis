"""Shared configuration for the pp -> tttg limit chain (single-lepton channel).

Every path is anchored to the project root (the folder that contains ``tttg/``), so the code
works from any working directory.
"""
import os
import re
from pathlib import Path

# ---- project layout --------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"            # <cat>/Signal_<mass>.pth        (training/)
ROOT_OUT_DIR = PROJECT_ROOT / "output"         # <cat>/mT<mass>/output_root/    (limits/root_files.py)
RESULTS_DIR = PROJECT_ROOT / "results"         # limit json files
INPUTS_DIR = PROJECT_ROOT / "inputs"           # external inputs (cross-section scan)
PLOT_DIR = PROJECT_ROOT / "plots"
TRAIN_PLOT_DIR = PLOT_DIR / "training"         # <cat>/training_curves_<m>.png, nn_performance_<m>.png
NN_HIST_PLOT_DIR = PLOT_DIR / "nn_histograms"  # <cat>/Signal_<m>_normalized.png
LIMIT_PLOT_DIR = PLOT_DIR / "limits"           # xsec_limit_*.png, g_limit_*.png, compare_*.png

LIMITS_JSON = RESULTS_DIR / "limits_pyhf_groups.json"             # written by limits/pyhf_limits.py
LIMITS_COMBINE_JSON = RESULTS_DIR / "limits_combine.json"  # written by limits/combine.py
G_LIMITS_JSON = RESULTS_DIR / "g_limits.json"              # written by limits/coupling.py
XSEC_TABLE = INPUTS_DIR / "tttg_CrossSection.txt"          # sigma(g/Lambda) scan from MadGraph

# The coffea file with features, weights and cross sections lives one level above the project
# (as before). Set TTTG_COFFEA to point somewhere else.
COFFEA_OUTPUT = Path(os.environ.get("TTTG_COFFEA", PROJECT_ROOT.parent / "output.coffea"))

# ---- analysis grid ---------------------------------------------------------
MASSES = [500, 800, 1000, 1200, 1500, 2000, 2500, 3000]
CATS = ["noEFT", "sEFT", "s_hatEFT"]

CAT_LABELS = {
    "noEFT": "No EFT Validity",
    "sEFT": r"$S_T<\Lambda$",
    "s_hatEFT": r"$\sqrt{\hat{s}}<\Lambda$",
}

LUMINOSITY = 3000   # fb^-1 (phase 2)

BACKGROUNDS_old = {
    # "ttt": ["tttJets"],
    "tt": ["tt"],
    # "tttt": ["tttt"],
    # "ttV": ["ttZ", "ttW"],
    # "VV+VVV": ["WZ", "WW", "ZZ", "WWW"],
    # "tWZ": ["tWZ"],
    # "ttH": ["ttH"],
    # "other": ["WJets", "tZJets", "tHJets", "HW"], # , "DYJets"
}

BACKGROUNDS = {
    r"$t\bar{t}$": ["tt_1lep", "tt_2lep"],
    r"$VV+VVV+VH$": ["WZ", "WW", "ZZ", "WWW", "HW"],
    r"$t\bar{t}H$": ["ttH"],
    r"$t\bar{t}Z$": ["ttZ"],
    r"$t\bar{t}W$": ["ttW"],
    r"$t\bar{t}t\bar{t}$": ["tttt"],
    r"$tWZ$": ["tWZ"],
    r"$tXj~(X = Z,H)$": ["tZJets", "tHJets"],
    r"$tttj$": ["tttJets"],
    r"V+jets":  ["WJets", "DYJets"] # 
}

# Relative normalisation uncertainty on the backgrounds in the pyhf limits. Default for every
# group; override single groups in BKG_REL_UNC_BY_GROUP, e.g. {"tt": 0.2, "other": 0.5}.
# (Only relevant when the groups are treated separately: with --bkg-grouping total the single
# summed background always uses BKG_REL_UNC.)
BKG_REL_UNC = 0.3
BKG_REL_UNC_BY_GROUP: dict[str, float] = {}

# Background grouping used only for the NN-output control plots (plots/nn_histograms)
NN_PLOT_BACKGROUNDS = {
    "ttt": ["tttJets"],
    "tt": ["tt"],
    "tttt": ["tttt"],
    r"ttV+tVJets": ["ttZ", "ttW", "tZJets"],
    "VV+VVV": ["WZ", "WW", "ZZ", "WWW"],
    "tWZ": ["tWZ"],
    "ttH+tHJets": ["ttH", "tHJets"],
    "HW": ["HW"],
    "VJets": ["WJets", "DYJets"],
}

# background group (key of BACKGROUNDS) -> file stem. The ROOT file is <stem>.root and the nominal
# histogram inside is named nn_score_<stem>; these are also the process names in the Combine datacard.
# Naming convention agreed with the colleague who combines the channels (signal.root, bg_*.root,
# total_background.root with data_obs).
_BKG_STEMS = [
    "bg_tt",             # tt_loose_cut + tt_tight_cut + tt_2lep
    "bg_VV_VVV_HV",      # WZ, WW, ZZ, WWW, HW
    "bg_tth",            # ttH
    "bg_ttZ",            # ttZ
    "bg_ttW",            # ttW
    "bg_tttt",           # tttt
    "bg_tWZ",            # tWZ
    "bg_tXj",            # tZJets + tHJets
    "bg_tttj",           # tttJets
    "bg_Vjets",          # WJets + DYJets  (single-lepton only: not in the requested file list)
]
# zipped in the order of BACKGROUNDS, so the LaTeX keys do not have to be retyped
BKG_FILE_NAMES = dict(zip(BACKGROUNDS, _BKG_STEMS))
assert len(BKG_FILE_NAMES) == len(BACKGROUNDS) == len(_BKG_STEMS), "BACKGROUNDS and _BKG_STEMS differ in length"

# key in hd.syst[signal]  ->  name used in the signal histograms (nn_score_signal__<name>Up/Down)
SYST_NAMES = {
    "mur_unc": "muR",
    "muf_unc": "muF",
    "isr_unc": "isr",
    "fsr_unc": "fsr",
    "pdf_unc": "pdf",
}

# signal theory systematics (keys of hd.syst[signal] are f"{name}_unc")
SIG_SYSTS = ["pdf", "mur", "muf", "isr", "fsr"]

# order of the expected-limit list stored in the limit json files
BAND_INDEX = {"minus2": 0, "minus1": 1, "median": 2, "plus1": 3, "plus2": 4}

# ---- NN histogram binning --------------------------------------------------
NN_BINS = 15

# ---- training --------------------------------------------------------------
EPOCHS = 40
PATIENCE = 15
RF_BENCHMARK_AUC = 0.8359   # dashed reference line in the training-curve plots

# How the physical (cross-section) weights enter the training. Both can be overridden on the command
# line of tttg.training.train_eval (--scheme, --min-events / --keep-low-stat, --seed). See CHANGES.md.
#   "baseline"  : every background event counts the same (the old behaviour, classes still balanced)
#   "proc:<a>"  : every background PROCESS gets a total weight ~ (its yield)^a, spread uniformly over its
#                 events.  a=1 -> physical composition, a=0.5 -> tempered (default), a=0 -> all processes equal
TRAIN_SCHEME = "proc:0.5"
# Background processes with fewer TRAINING events than this are left out of the training (they are still
# evaluated and still enter the limit histograms). 0 = keep every process.
TRAIN_MIN_EVENTS = 100
TRAIN_SEED = 0          # torch / numpy seed (initial weights, batch order, dropout)
# Seed ensemble: N_SEEDS networks per (cat, mass) are trained with seeds TRAIN_SEED, TRAIN_SEED+1, ... and their
# sigmoid outputs are averaged (tttg.training.train_eval.test and tttg.histograms.nn_histograms).
N_SEEDS = 1


N_FOLDS = 2   # 2-fold cross-training: fold f = networks trained on the OTHER half, applied to half f (see CHANGES.md)


def model_path(cat: str, mass, seed=None, fold=None) -> Path:
    """models/<cat>/Signal_<mass>.pth (a single model), with a seed one ensemble member
    models/<cat>/Signal_<mass>_seed<seed>.pth, and with a fold the member of the 2-fold training
    models/<cat>/Signal_<mass>_fold<fold>[_seed<seed>].pth"""
    suffix = "" if fold is None else f"_fold{fold}"
    suffix += "" if seed is None else f"_seed{seed}"
    return MODEL_DIR / cat / f"Signal_{mass}{suffix}.pth"


def model_paths(cat: str, mass, fold=None) -> list:
    """Files of the NN ensemble of (cat, mass), ordered by seed.

    fold=None (old behaviour): Signal_<mass>_seed<k>.pth if they exist, otherwise the single model Signal_<mass>.pth.
    fold=0/1 : only the members of that fold, Signal_<mass>_fold<fold>_seed<k>.pth (no fallback: a missing fold
               model must be an error, never silently another fold's network). Empty list: no model.
    """
    tag = "" if fold is None else f"_fold{fold}"
    pattern = re.compile(rf"Signal_{mass}{tag}_seed(\d+)\.pth$")
    members = []
    for p in (MODEL_DIR / cat).glob(f"Signal_{mass}{tag}_seed*.pth"):
        hit = pattern.search(p.name)
        if hit:
            members.append((int(hit.group(1)), p))
    if members:
        return [p for _, p in sorted(members)]
    if fold is not None:
        return []
    single = model_path(cat, mass)
    return [single] if single.exists() else []


# ---- cross-section table ---------------------------------------------------
XSEC_MASS_COLUMN = "mass#9000017"
XSEC_G_COLUMN = "frblock#3"
XSEC_VALUE_COLUMN = "cross"
XSEC_UNIT_FACTOR = 1e3        # table is in pb, limits are in fb
LAMBDA_TEV = 5.0              # Lambda = 5000 GeV, so g/Lambda = g / 5 [TeV^-1]

# ---- Combine cross-check ---------------------------------------------------
DATACARD_NAME = "tttg_limit.txt"
DATACARD_BIN = "SR_1lepton"
BKG_LNN = 1.3                 # flat normalisation uncertainty on every background (lnN)
AUTOMCSTATS = 10              # threshold of "* autoMCStats"
# extra arguments appended to the combine command. The pyhf limits (mu ~ 10-80) are above
# Combine's default POI range, so the range is widened. Set to [] for the plain command.
COMBINE_ARGS = ["--rMax", "200"]


# ---- variable (input-feature) plots ------------------------------------------
# tttg/plotting/variables.py writes plots/variables/<cat>/<variable>[_log][_normalized].pdf/png
VARIABLE_PLOT_DIR = PLOT_DIR / "variables"
COM_ENERGY_TEV = 14          # printed in the top-right corner of the variable plots, next to LUMINOSITY

# x-axis label of every variable (LaTeX, journal style). The histogram-axis labels of the coffea file are NOT used.
# Put the unit in square brackets at the end. Variables that are missing here fall back to the plain variable
# name and the plotter prints a warning, so just add a line for any new variable.
# ASSUMPTION to check: "top_*" are drawn as t_1 and "t_*" as t_2 (the "W", "top", "t" objects are not defined
# anywhere in the project) - rename them (e.g. t_{\mathrm{lep}}, t') in the entries below.
VARIABLE_LABELS: dict[str, str] = {
    "lepton_pt": r"$p_{\mathrm{T}}^{\ell}$ [GeV]",
    "lepton_eta": r"$\eta^{\ell}$",
    "jet_pt": r"$p_{\mathrm{T}}^{j}$ [GeV]",
    "jet_eta": r"$\eta^{j}$",
    "bjet_pt": r"$p_{\mathrm{T}}^{b}$ [GeV]",
    "bjet_eta": r"$\eta^{b}$",
    "met_pt": r"$p_{\mathrm{T}}^{\mathrm{miss}}$ [GeV]",
    "met_eta": r"$\eta^{\mathrm{miss}}$",
    "ht_jets": r"$H_{\mathrm{T}}$ [GeV]",
    "s_t": r"$S_{\mathrm{T}}$ [GeV]",
    "m_tw": r"$m_{\mathrm{T}}^{W}$ [GeV]",
    "W_pt": r"$p_{\mathrm{T}}^{W}$ [GeV]",
    "W_eta": r"$\eta^{W}$",
    'm_top': r"$m^{t_{1}}$ [GeV]",
    "top_pt": r"$p_{\mathrm{T}}^{t_{1}}$ [GeV]",
    "top_eta": r"$\eta^{t_{1}}$",
    "m_t": r"$m^{t_{2}}$ [GeV]",
    "t_pt": r"$p_{\mathrm{T}}^{t_{2}}$ [GeV]",
    "t_eta": r"$\eta^{t_{2}}$",
    "delta_r_ljet": r"$\Delta R(\ell, j)$",
    "delta_r_lbjet": r"$\Delta R(\ell, b)$",
    "delta_r_wl": r"$\Delta R(W, \ell)$",
    "delta_r_wjet": r"$\Delta R(W, j)$",
    "delta_r_wbjet": r"$\Delta R(W, b)$",
    "delta_r_topl": r"$\Delta R(t_{1}, \ell)$",
    "delta_r_topjet": r"$\Delta R(t_{1}, j)$",
    "delta_r_topbjet": r"$\Delta R(t_{1}, b)$",
    "delta_r_tl": r"$\Delta R(t_{2}, \ell)$",
    "delta_r_tjet": r"$\Delta R(t_{2}, j)$",
    "delta_r_tbjet": r"$\Delta R(t_{2}, b)$",
    "delta_r_wtop": r"$\Delta R(W, t_{1})$",
    "delta_r_wt": r"$\Delta R(W, t_{2})$",
    "delta_r_ttop": r"$\Delta R(t_{2}, t_{1})$",
    "delta_phi_ljet": r"$\Delta\phi(\ell, j)$",
    "delta_phi_lbjet": r"$\Delta\phi(\ell, b)$",
    "delta_phi_wl": r"$\Delta\phi(W, \ell)$",
    "delta_phi_wjet": r"$\Delta\phi(W, j)$",
    "delta_phi_wbjet": r"$\Delta\phi(W, b)$",
    "delta_phi_topl": r"$\Delta\phi(t_{1}, \ell)$",
    "delta_phi_topjet": r"$\Delta\phi(t_{1}, j)$",
    "delta_phi_topbjet": r"$\Delta\phi(t_{1}, b)$",
    "delta_phi_tl": r"$\Delta\phi(t_{2}, \ell)$",
    "delta_phi_tjet": r"$\Delta\phi(t_{2}, j)$",
    "delta_phi_tbjet": r"$\Delta\phi(t_{2}, b)$",
    "delta_phi_wtop": r"$\Delta\phi(W, t_{1})$",
    "delta_phi_wt": r"$\Delta\phi(W, t_{2})$",
    "delta_phi_ttop": r"$\Delta\phi(t_{2}, t_{1})$",
    'jets_multiplicity': r"$N_{\mathrm{jets}}$",
    'bjets_multiplicity': r"$N_{b\,\mathrm{jets}}$",
}