# %% [markdown]
# # Does Fairness Travel? Testing Adversarial Debiasing of Recidivism Prediction Across Jurisdictions and Time
#
# **Analysis notebook (reproducible pipeline)** · Principles of AI, Fall 2026 · Proshan Sharma Prithu
#
# **What this notebook does.** It trains three recidivism classifiers once, on Broward County (Florida) COMPAS screenings from 2013, then *freezes* them and scores them unchanged on three test sets:
#
# | Condition | Test set | Shift | Answers |
# |---|---|---|---|
# | **A** | Broward 2013 hold-out (30 %) | none (in time, in place) | RQ1 / H1 |
# | **T** | Broward 2014 (all four quarters) | **time** (one year later, same county) | RQ2-T, RQ3-T |
# | **B** | Georgia NIJ parolees, test rows (released 2013–2015) | **place** (new jurisdiction, overlapping period) | RQ2 / H2, RQ3 / H3 |
# | **R** | Models retrained locally on 2014 / Georgia | reference only | "what local retraining would give" |
#
# Models: logistic regression (LR), Fairlearn `ExponentiatedGradient` with an equalized-odds constraint (EG), and Fairlearn `AdversarialFairnessClassifier` with the equalized-odds adversary of Zhang et al. (2018) (ADV). An MLP with the adversary switched off (α = 0) is kept as an ablation, so the effect of the adversary is separated from the effect of using a neural network.
#
# **How to run (Google Colab).** `Runtime → Run all`. The two Broward files download automatically from ProPublica's public GitHub repository. You will be asked to upload `nij-challenge2021_full_dataset.csv` (NIJ Recidivism Forecasting Challenge, public download) unless it is already in the working folder. A full run takes roughly 60–90 minutes on a CPU runtime; results are cached in `outputs/cache/`, so a rerun is fast. All figures (PNG 300 dpi + PDF) and tables (CSV) are written to `outputs/` and zipped at the end.
#
# **Integrity rules built into the code.** (1) Every analysis decision is fixed in the `CFG` cell before any model is scored on a target. (2) All tuning uses Broward 2013 training data only; no 2014 or Georgia record touches any tuning decision. (3) Every number reported in the manuscript must come from the tables this notebook writes.

# %% [markdown]
# ## 1. Environment and pre-specified analysis plan

# %%
import sys, subprocess, importlib, importlib.util

def ensure(module, pip_spec, version=None):
    """Install a package only if it is missing (or the wrong version)."""
    need = importlib.util.find_spec(module) is None
    if not need and version is not None:
        need = importlib.import_module(module).__version__ != version
    if need:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])

ensure("fairlearn", "fairlearn==0.15.0", version="0.15.0")
ensure("torch", "torch")

import os, json, time, hashlib, pickle, urllib.request, warnings, zipfile, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import rankdata
import sklearn, torch, fairlearn
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds, ErrorRate
from fairlearn.adversarial import AdversarialFairnessClassifier
from fairlearn.metrics import (MetricFrame, equalized_odds_difference,
                               demographic_parity_difference, true_positive_rate,
                               false_positive_rate)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
try:                      # `display` exists in Jupyter/Colab; fall back to print when run as a plain script
    display
except NameError:
    display = print

VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "fairlearn": fairlearn.__version__,
            "torch": torch.__version__, "matplotlib": matplotlib.__version__}
print(VERSIONS)

# %%
# ---------------- PRE-SPECIFIED ANALYSIS PLAN (do not change after seeing target results) -------------
CFG = dict(
    seeds=list(range(10)),          # 10 seeds: each redraws the 2013 split and re-initialises the networks
    test_size=0.30,                 # Broward 2013 hold-out share (condition A)
    val_size=0.15,                  # share of the training part held out for tuning
    decision_rule="balanced_cost",  # flag if p >= training prevalence (frozen); 0.5 kept as robustness
    n_boot=1000,                    # percentile bootstrap resamples, stratified by race x label
    boot_seed=20261129,
    lr_Cs=list(np.logspace(-3, 2, 12)),           # LR inverse-regularisation grid, 5-fold CV, log loss
    eg_bound_grid=[0.005, 0.01, 0.02, 0.05, 0.10],  # EG equalized-odds difference bounds
    adv_hidden=32,                  # one hidden layer of 32 units (predictor and adversary)
    adv_lr=1e-3, adv_batch=64,
    adv_epoch_grid=[25, 50, 100],   # chosen by validation log loss with alpha = 0
    adv_alpha_grid=[0.1, 0.3, 1.0, 3.0, 10.0],
    auc_tolerance=0.02,             # selection rule: lowest CV EOD with balanced accuracy >= LR - 0.02
    ece_bins=10,
    primary_label="one_year",       # one-year rearrest (full 2014 testable); two-year label = robustness
    r_nij_seeds=list(range(5)),     # local-retraining reference on Georgia (18,028 rows) uses 5 seeds
    alpha_level=0.05,
)
if os.environ.get("FT_QUICK") == "1":   # developer smoke test only; the reported analysis uses the plan above
    CFG.update(seeds=[0, 1], n_boot=100, r_nij_seeds=[0])
GROUPS = ("Black", "White")         # sensitive attribute; never a model input
OUT = Path(os.environ.get("FT_OUT", "outputs")); FIG = OUT / "figures"; TAB = OUT / "tables"; CACHE = OUT / "cache"; DATA = Path("data")
for p in (FIG, TAB, CACHE, DATA): p.mkdir(parents=True, exist_ok=True)
json.dump({"CFG": CFG, "versions": VERSIONS}, open(OUT / "analysis_plan.json", "w"), indent=2, default=str)
print(json.dumps(CFG, indent=1, default=str))

# %% [markdown]
# ## 2. Data acquisition and integrity checks
#
# * **Broward** (ProPublica, 2016): `compas-scores.csv` (all screenings, used for the primary one-year label) and `compas-scores-two-years.csv` (ProPublica's two-year file, used for the proposal's two-year label as a robustness check).
# * **Georgia** (National Institute of Justice, 2021): `nij-challenge2021_full_dataset.csv`, 25,835 parolees released 2013–2015.

# %%
BROWARD_URLS = {
    "compas-scores.csv": ("https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores.csv",
                          "14c38b686ad790afcb8ef2ab4d585ed7"),
    "compas-scores-two-years.csv": ("https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
                                    "9165d40c400bba93a8cffece2b74622b"),
}
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

for fname, (url, expected) in BROWARD_URLS.items():
    dest = DATA / fname
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    got = md5(dest)
    print(f"{fname:32s} md5={got}  {'OK' if got == expected else 'MISMATCH - check source'}")
    assert got == expected, f"{fname} differs from the version this analysis was built on"

NIJ_NAME = "nij-challenge2021_full_dataset.csv"
NIJ_PATH = Path(os.environ.get("NIJ_PATH", DATA / NIJ_NAME))
if not NIJ_PATH.exists() and Path(NIJ_NAME).exists():
    NIJ_PATH = Path(NIJ_NAME)
if not NIJ_PATH.exists():
    try:
        from google.colab import files  # only available in Colab
        print("Please upload", NIJ_NAME)
        up = files.upload()
        fn = [k for k in up if k.endswith(".csv")][0]
        Path(fn).rename(DATA / NIJ_NAME); NIJ_PATH = DATA / NIJ_NAME
    except ImportError:
        raise FileNotFoundError(f"Put {NIJ_NAME} in {DATA}/ or set NIJ_PATH")

raw = pd.read_csv(DATA / "compas-scores.csv")
two = pd.read_csv(DATA / "compas-scores-two-years.csv")
nij_raw = pd.read_csv(NIJ_PATH)
print("NIJ md5:", md5(NIJ_PATH))
assert raw.shape[0] == 11757 and two.shape[0] == 7214, "Unexpected Broward file size"
assert nij_raw.shape == (25835, 54), "Unexpected NIJ file shape"
assert raw["id"].is_unique
print("Shapes:", raw.shape, two.shape, nij_raw.shape)

# %% [markdown]
# ## 3. Cohort construction and labels
#
# **Broward filters** follow ProPublica (Larson et al., 2016): screening within ±30 days of arrest, a matched case (`is_recid ≠ −1`), charge degree not "O" (ordinary traffic), and a valid score text. Only African-American and Caucasian records are kept to match Georgia, which releases Black and White only. COMPAS scores and deciles are **not** used as features (they are outputs of the tool under study).
#
# **Primary label (one-year rearrest).** For every screening, rearrest = a new offence dated within 365 days after the COMPAS screening date (`r_offense_date`). Data run to 29 March 2016, so every 2013–2014 screening has at least 15 months of follow-up. **Two-year label (robustness).** ProPublica's `two_year_recid`, restricted to screenings with complete two-year follow-up (2013 and 2014 Q1), because the two-year file retained later defendants mainly when they reoffended (Barenstein, 2019).

# %%
def broward_filter(df, label_name):
    steps = [("Records in file", df)]
    d = df[df["days_b_screening_arrest"].between(-30, 30)]; steps.append(("Screened within ±30 days of arrest", d))
    d = d[d["is_recid"] != -1];                             steps.append(("Matched case (is_recid ≠ −1)", d))
    d = d[d["c_charge_degree"] != "O"];                     steps.append(("Charge degree not 'O'", d))
    d = d[d["score_text"] != "N/A"];                        steps.append(("Valid COMPAS score text", d))
    d = d[d["race"].isin(["African-American", "Caucasian"])].copy(); steps.append(("African-American or Caucasian", d))
    flow = []
    for name, x in steps:
        yr = pd.to_datetime(x["compas_screening_date"]).dt.year
        flow.append({"file": label_name, "step": name, "n": len(x),
                     "n_2013": int((yr == 2013).sum()), "n_2014": int((yr == 2014).sum())})
    d["race_bin"] = d["race"].map({"African-American": "Black", "Caucasian": "White"})
    d["screen"] = pd.to_datetime(d["compas_screening_date"])
    d["year"] = d["screen"].dt.year; d["quarter"] = d["screen"].dt.quarter
    return d, flow

b1, flow1 = broward_filter(raw, "compas-scores.csv")
r_days = (pd.to_datetime(b1["r_offense_date"], errors="coerce") - b1["screen"]).dt.days
b1["y"] = ((b1["is_recid"] == 1) & r_days.between(0, 365)).astype(int)
assert ((b1["is_recid"] == 1) & r_days.isna()).sum() == 0 and (r_days < 0).sum() == 0

b2, flow2 = broward_filter(two, "compas-scores-two-years.csv")
b2["y"] = b2["two_year_recid"].astype(int)

# Georgia (NIJ). Labels: Year 1 arrest (one-year), Year 1 or Year 2 (two-year).
nij = nij_raw.copy()
yes = lambda c: nij[c].eq("Yes").astype(int)
nij["y1"] = yes("Recidivism_Arrest_Year1"); nij["y2"] = (yes("Recidivism_Arrest_Year1") | yes("Recidivism_Arrest_Year2")).astype(int)
nij["y3"] = yes("Recidivism_Within_3years")
assert (yes("Recidivism_Arrest_Year1") & yes("Recidivism_Arrest_Year2")).sum() == 0  # year flags are exclusive
nij["race_bin"] = nij["Race"].map({"BLACK": "Black", "WHITE": "White"})
assert nij["race_bin"].notna().all()

flow = pd.DataFrame(flow1 + flow2 + [
    {"file": NIJ_NAME, "step": "Records in file (all retained)", "n": len(nij), "n_2013": np.nan, "n_2014": np.nan},
    {"file": NIJ_NAME, "step": "NIJ training rows (Training_Sample = 1)", "n": int((nij.Training_Sample == 1).sum()), "n_2013": np.nan, "n_2014": np.nan},
    {"file": NIJ_NAME, "step": "NIJ test rows (Training_Sample = 0)", "n": int((nij.Training_Sample == 0).sum()), "n_2013": np.nan, "n_2014": np.nan}])
flow.to_csv(TAB / "table_S1_flow.csv", index=False)
flow

# %% [markdown]
# ### 3.1 Why the two-year file cannot test 2014 (label-selection diagnostic)

# %%
def q_rate(d, ycol):
    g = d.groupby(["year", "quarter"])[ycol].agg(["size", "mean"]).reset_index()
    g["period"] = g["year"].astype(str) + " Q" + g["quarter"].astype(str); return g

r_days2 = (pd.to_datetime(b2["r_offense_date"], errors="coerce") - b2["screen"]).dt.days
b2["y_1yr_from_2yfile"] = ((b2["is_recid"] == 1) & r_days2.between(0, 365)).astype(int)
diag = (q_rate(b2, "y").rename(columns={"size": "n_two_year_file", "mean": "two_year_label__two_year_file"})
        .merge(q_rate(b2, "y_1yr_from_2yfile")[["period", "mean"]].rename(columns={"mean": "one_year_label__two_year_file"}), on="period")
        .merge(q_rate(b1, "y")[["period", "size", "mean"]].rename(columns={"size": "n_all_screenings_file", "mean": "one_year_label__all_screenings_file"}), on="period"))
diag = diag.drop(columns=["year", "quarter"]); diag.to_csv(TAB / "table_S2_label_diagnostic.csv", index=False)
diag.round(3)

# %% [markdown]
# ## 4. Harmonised features and offence crosswalk
#
# Only concepts present in both jurisdictions are used: **age band** (NIJ's seven release-age bands), **sex**, **prior record band** (Broward `priors_count`; Georgia felony + misdemeanour prior arrest episodes, which NIJ top-codes at "10 or more" and "6 or more"), and **offence group** (Broward charge description mapped to NIJ's five `Prison_Offense` groups, plus *Missing*). Race is used only as the sensitive attribute.

# %%
AGE_BANDS = ["18-22", "23-27", "28-32", "33-37", "38-42", "43-47", "48 or older"]
PRIOR_BANDS = ["0", "1", "2-3", "4-6", "7+"]
OFFENCES = ["Violent/Sex", "Violent/Non-Sex", "Property", "Drug", "Other", "Missing"]

def age_band(a):
    return pd.cut(a, [17, 22, 27, 32, 37, 42, 47, 200], labels=AGE_BANDS).astype(str)
def prior_band(n):
    return pd.cut(n, [-1, 0, 1, 3, 6, 10_000], labels=PRIOR_BANDS).astype(str)

# Ordered keyword rules: first match wins. Order matters (e.g. 'agg fleeing' is a traffic offence, not violence).
RULES = [
    ("Missing", ["arrest case no charge"]),
    ("Violent/Sex", ["sex batt", "sexual battery", "lewd or lascivious molestation", "lewd/lasc battery",
                     "lewd act presence child", "lewd/lasc exhib", "lewd or lascivious exhibition",
                     "child pornography", "computer pornography", "sexual performance by a child",
                     "voyeur", "traveling to meet a minor", "use computer for child exploit",
                     "trans/harm/material to a minor"]),
    ("Other", ["fleeing", "eluding", "injunct", "injunc", "fail to reg", "sex offender", "fail sex offend",
               "pretrial release", "prostitut", "lewdness", "lewd act assignation", "secure/lewd", "secure for lewd",
               "carrying concealed", "concealed weapon", "poss wep conv", "firearm by convic", "felon in pos",
               "poss f/arm delinq", "firearm/ammun", "firearm school", "weapon on school", "weapon school",
               "open carrying", "firearm w/altered", "trespass", "tresspass", "dui", "d.u.i", "driving",
               "drivg", "dwls", "dwi", "license", "licenc", "lic ", "susp dl", "expired dl", "reckless",
               "resist/obstruct w/o", "resisting w/o", "tamper", "fabricating", "escape", "contraband",
               "disorderly", "alcohol", "alcoholic", "loitering", "culpable negligence", "neglect child",
               "contribute delinquency", "threat", "false info", "false name", "false 911", "misuse of 911",
               "giving false crime", "imperson", "corrupt public", "bribery", "obstruct fire", "depriv leo",
               "fail to obey", "interference with custody", "money launder", "telemarketing", "littering",
               "extradition", "aiding escape", "principal in the first", "simulation of legal",
               "unauthorized interf", "interfere w/traf", "disrupting school", "unl/disturb", "fighting/baiting",
               "cruelty to animals", "obscenity", "hiv", "refuse", "manage busn", "vehicle", "veh ", "tag",
               "lve/scen", "leave acc", "leave accd", "leaving", "opert", "oper ", "operating", "insurance card",
               "temporary tag", "consume alcoholic", "carry open", "attempt/solicitation", "crim attempt",
               "criminal attempt", "solicitation on felony", "contradict statement", "use of 2 way device",
               "intoxicated", "exposes culpable", "obstruct officer by disguise", "unlawful conveyance of fuel",
               "impair/impede", "doc/cause public"]),
    ("Violent/Non-Sex", ["battery", "batt", "assault", "robbery", "carjacking", "murder", "manslaughter",
                         "kidnap", "false imprisonment", "stalking", "child abuse", "cruelty toward child",
                         "crlty twrd child", "abuse", "resist officer w/violence", "obstruct officer w/violence",
                         "shoot", "discharge firearm", "deadly missile", "throw missile", "harm public servant",
                         "agg ", "aggrav"]),
    ("Drug", ["cocaine", "cannabis", "heroin", "oxycodone", "hydrocodone", "hydromorphone", "morphine",
              "amphetamine", "methamphetamine", "mdma", "methylenediox", "methylendiox", "3,4methylenediox",
              "alprazolam", "pyrrolidino", "ethylone", "codeine", "carisoprodol", "fentanyl", "buprenorphine",
              "clonazepam", "methadone", "xlr11", "lsd", "butylone", "diazepam", "steroid", "phentermine",
              "oxymorphone", "benzylpiperazine", "gamma-hydroxy", "butanediol", "amobarbital", "jwh",
              "tetrahydrocannabinols", "methylethcathinone", "controlled substance", "contr subst", "cont subs",
              "contr sub", "control subst", "paraphernalia", "rx without rx", "w/o a prescription", "traffick",
              "traff ", "lease for purpose trafficking", "deliv control"]),
    ("Property", ["theft", "burgl", "stolen", "mischief", "forged", "forging", "forge", "uttering", "counterfeit",
                  "cntrft", "countrfeit", "fraud", "defraud", "credit card", "unlawful use cc", "worthless",
                  "personal id", "prson id", "pawn", "arson", "intellectual prop", "sound article", "sounds>",
                  "trade secrets", "redeliv hire", "return hired", "taxi cab", "innkeeper", "altered bills",
                  "alt vin", "anti-shoplifting", "scanning device", "unauth poss id", "unlaw lic use",
                  "similitude", "unlaw issue", "fictitious", "dealing in stolen"]),
]

def map_offence(desc):
    if pd.isna(desc): return "Missing"
    s = " ".join(str(desc).strip().lower().split()) + " "
    for group, keys in RULES:
        if any(k in s for k in keys):
            return group
    return "Other"

def harmonise_broward(d):
    return pd.DataFrame({"age_band": age_band(d["age"]), "male": (d["sex"] == "Male").astype(int),
                         "prior_band": prior_band(d["priors_count"]), "offence": d["c_charge_desc"].map(map_offence),
                         "race": d["race_bin"].values, "y": d["y"].to_numpy(dtype=int),
                         "year": d["year"].values, "quarter": d["quarter"].values}, index=d.index)

def harmonise_nij(d, ycol):
    fel = d["Prior_Arrest_Episodes_Felony"].replace("10 or more", "10").astype(int)
    mis = d["Prior_Arrest_Episodes_Misd"].replace("6 or more", "6").astype(int)
    return pd.DataFrame({"age_band": d["Age_at_Release"].astype(str), "male": (d["Gender"] == "M").astype(int),
                         "prior_band": prior_band(fel + mis), "offence": d["Prison_Offense"].fillna("Missing"),
                         "race": d["race_bin"].values, "y": d[ycol].values,
                         "nij_train": d["Training_Sample"].values}, index=d.index)

H1 = harmonise_broward(b1); H2 = harmonise_broward(b2)
G1 = harmonise_nij(nij, "y1"); G2 = harmonise_nij(nij, "y2")
for H in (H1, H2, G1):
    assert set(H.age_band) <= set(AGE_BANDS) and set(H.prior_band) <= set(PRIOR_BANDS) and set(H.offence) <= set(OFFENCES)

# Crosswalk audit table: every distinct Broward description, its group, and its frequency. REVIEW THIS BY HAND.
cw = (b1.assign(desc=b1["c_charge_desc"].fillna("<missing>"), group=H1["offence"])
        .groupby(["desc", "group"]).size().reset_index(name="n").sort_values(["group", "n"], ascending=[True, False]))
cw.to_csv(TAB / "table_S3_offence_crosswalk.csv", index=False)
print("Distinct Broward charge descriptions:", cw.desc.nunique())
print(pd.crosstab(H1["offence"], H1["race"], margins=True))

def design_matrix(H, use_offence=True):
    cols = [pd.Categorical(H["age_band"], AGE_BANDS), pd.Categorical(H["prior_band"], PRIOR_BANDS)]
    names = ["age_band", "prior_band"]
    if use_offence:
        cols.append(pd.Categorical(H["offence"], OFFENCES)); names.append("offence")
    parts = [pd.get_dummies(pd.Series(c, name=n, index=H.index), prefix=n, dtype=np.float32) for c, n in zip(cols, names)]
    X = pd.concat([H[["male"]].astype(np.float32)] + parts, axis=1)
    return X

FEATURE_NAMES = list(design_matrix(H1.head(50)).columns)
print(len(FEATURE_NAMES), "features:", FEATURE_NAMES)

# %% [markdown]
# ## 5. Analysis samples and descriptive statistics

# %%
SAMPLES = {
    "Broward 2013 (source)": H1[H1.year == 2013],
    "Broward 2014 (time target)": H1[H1.year == 2014],
    "Georgia NIJ test (place target)": G1[G1.nij_train == 0],
    "Georgia NIJ all": G1,
}
def describe(H, name):
    rows = []
    for g in ("All",) + GROUPS:
        x = H if g == "All" else H[H.race == g]
        r = {"sample": name, "group": g, "n": len(x), "rearrest_rate_%": 100 * x.y.mean(), "male_%": 100 * x.male.mean()}
        for col, levels in (("age_band", AGE_BANDS), ("prior_band", PRIOR_BANDS), ("offence", OFFENCES)):
            for lv in levels:
                r[f"{col}={lv} %"] = 100 * (x[col] == lv).mean()
        rows.append(r)
    return rows
desc = pd.DataFrame(sum([describe(H, n) for n, H in SAMPLES.items()], []))
desc.to_csv(TAB / "table_2_descriptives.csv", index=False)
desc.iloc[:, :5].round(1)

# %%
print("Racial base-rate gap (Black - White), percentage points, one-year label:")
for n, H in SAMPLES.items():
    print(f"  {n:34s} {100*(H[H.race=='Black'].y.mean()-H[H.race=='White'].y.mean()):+.1f}")
print("Two-year label: Broward 2013 = %+.1f, Broward 2014 Q1 = %+.1f, Georgia test = %+.1f" % tuple(
    100*(h[h.race=='Black'].y.mean()-h[h.race=='White'].y.mean()) for h in
    (H2[H2.year==2013], H2[(H2.year==2014)&(H2.quarter==1)], G2[G2.nij_train==0])))

# %% [markdown]
# ## 6. Metrics
#
# Fairness is measured for race (Black vs White) on each model's decisions (decision rule in §7). **EOD** (equalized-odds difference, primary) = max(|TPR gap|, |FPR gap|); equal-opportunity difference = |TPR gap|; the **signed FPR gap** (Black − White) is reported because it is the error ProPublica emphasised; demographic-parity difference is secondary. Performance: accuracy, balanced accuracy, AUC, Brier score. Calibration: calibration-in-the-large and expected calibration error (ECE, 10 equal-width bins) per group. The hand-written functions are checked against Fairlearn below.

# %%
def group_rates(y, yhat, A, g):
    m = A == g; pos = m & (y == 1); neg = m & (y == 0)
    return yhat[pos].mean(), yhat[neg].mean(), yhat[m].mean(), y[m].mean()

def ece(y, p, bins):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())

def metrics(y, yhat, p, A):
    y, yhat, p, A = map(np.asarray, (y, yhat, p, A))
    tB, fB, sB, bB = group_rates(y, yhat, A, "Black"); tW, fW, sW, bW = group_rates(y, yhat, A, "White")
    out = {"accuracy": (y == yhat).mean(), "bal_acc": 0.5 * (yhat[y == 1].mean() + (1 - yhat[y == 0]).mean()),
           "auc": roc_auc_score(y, p), "brier": np.mean((p - y) ** 2),
           "eod": max(abs(tB - tW), abs(fB - fW)), "eopp": abs(tB - tW), "fpr_gap_signed": fB - fW,
           "tpr_gap_signed": tB - tW, "dpd": abs(sB - sW),
           "tpr_Black": tB, "tpr_White": tW, "fpr_Black": fB, "fpr_White": fW,
           "sel_Black": sB, "sel_White": sW, "base_Black": bB, "base_White": bW}
    for g in GROUPS:
        m = A == g
        out[f"auc_{g}"] = roc_auc_score(y[m], p[m]); out[f"ece_{g}"] = ece(y[m], p[m], CFG["ece_bins"])
        out[f"citl_{g}"] = p[m].mean() - y[m].mean()
    return out

# Self-test against Fairlearn on random data
_r = np.random.default_rng(0); _y = _r.integers(0, 2, 500); _p = _r.random(500); _h = (_p > .5).astype(int)
_A = _r.choice(GROUPS, 500); _m = metrics(_y, _h, _p, _A)
assert np.isclose(_m["eod"], equalized_odds_difference(_y, _h, sensitive_features=_A))
assert np.isclose(_m["dpd"], demographic_parity_difference(_y, _h, sensitive_features=_A))
_mf = MetricFrame(metrics={"tpr": true_positive_rate, "fpr": false_positive_rate}, y_true=_y, y_pred=_h, sensitive_features=_A)
assert np.isclose(_m["fpr_Black"], _mf.by_group.loc["Black", "fpr"])
print("Metric functions agree with Fairlearn.")

# %% [markdown]
# ## 7. Models, decision rule, and the tuning protocol
#
# **Decision rule (revised after the pilot run; see the note below).** All models use the *balanced-cost* rule: a person is flagged when the predicted probability is at least π, the rearrest prevalence in the model's own training data. For calibrated scores this is the Bayes-optimal rule when a false positive and a false negative carry equal weight relative to their class sizes. π is fixed on the source training data and carried **unchanged** to every target, as an agency adopting a tool would. EG, which outputs decisions rather than scores, is trained under the same rule through Fairlearn's cost-sensitive objective `ErrorRate(costs={"fp": π, "fn": 1 − π})`.
#
# *Why not 0.5?* With a one-year base rate of about 26 %, a 0.5 cut-off flagged only about 6 % of 2013 defendants (LR) and under 1 % (EG) in the pilot run, so true- and false-positive rates were close to zero for both groups and the error-rate gaps were degenerate. The 0.5 rule is kept as a robustness check (§13).
#
# * **LR**: `LogisticRegressionCV`, L2, 12 values of C, 5-fold stratified CV on log loss, fitted on the full training part.
# * **EG**: `ExponentiatedGradient(LogisticRegression(C*), EqualizedOdds(difference_bound=b), objective=ErrorRate(costs))`. Decisions are drawn from the randomised classifier with a fixed seed; its expected positive-class probability is used for AUC.
# * **ADV**: `AdversarialFairnessClassifier`, PyTorch backend, `constraints="equalized_odds"` (set explicitly; the library default is demographic parity), predictor and adversary each one hidden layer of 32 units (leaky ReLU), Adam, learning rate 0.001, batch 64, shuffling on. The library exposes no `predict_proba`; the predictor's sigmoid output (`_raw_predict`) is used as the probability.
# * **MLP (α = 0)**: the same network with the adversary switched off: an ablation that separates "neural network" from "adversary".
# * **Tuning (same rule for EG and ADV)**: 5-fold stratified cross-validation inside the training part (a single 15 % split when the training set exceeds 10,000 records, i.e. Georgia local retraining). ADV epochs are chosen first, with α = 0, by mean validation log loss. Then the setting with the lowest mean validation EOD is chosen among those whose mean validation balanced accuracy is within 0.02 of LR's; the chosen setting is refitted on the whole training part.

# %%
def make_adv(alpha, epochs, seed):
    return AdversarialFairnessClassifier(
        backend="torch", predictor_model=[CFG["adv_hidden"], "leaky_relu"], adversary_model=[CFG["adv_hidden"], "leaky_relu"],
        constraints="equalized_odds", learning_rate=CFG["adv_lr"], alpha=alpha, epochs=epochs,
        batch_size=CFG["adv_batch"], shuffle=True, random_state=seed)

def make_eg(C, bound, pi):
    return ExponentiatedGradient(LogisticRegression(C=C, max_iter=5000), EqualizedOdds(difference_bound=bound),
                                 objective=ErrorRate(costs={"fp": pi, "fn": 1 - pi}))

def adv_proba(m, X):
    return np.clip(np.asarray(m._raw_predict(X), dtype=float).ravel(), 1e-7, 1 - 1e-7)

class Fitted:
    """Uniform interface: .proba(X), .label(X). `t` is the frozen decision threshold (training prevalence)."""
    def __init__(self, kind, model, seed, t):
        self.kind, self.model, self.seed, self.t = kind, model, seed, t
    def proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.kind == "LR": return self.model.predict_proba(X)[:, 1]
        if self.kind == "EG": return self.model._pmf_predict(X)[:, 1]
        return adv_proba(self.model, X)
    def label(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.kind == "EG": return np.asarray(self.model.predict(X, random_state=self.seed)).astype(int)
        return (self.proba(X) >= self.t).astype(int)

def bal_acc(y, h):
    return 0.5 * (h[y == 1].mean() + (1 - h[y == 0]).mean())

def val_scores(f, X, y, A):
    h = f.label(X)
    return {"eod": equalized_odds_difference(y, h, sensitive_features=A), "bal_acc": bal_acc(y, h),
            "auc": roc_auc_score(y, f.proba(X))}

def choose(grid, ref):
    ok = [g for g in grid if g["bal_acc"] >= ref - CFG["auc_tolerance"]]
    pool = ok if ok else [max(grid, key=lambda g: g["bal_acc"])]
    return min(pool, key=lambda g: (g["eod"], -g["bal_acc"]))

def mean_over_folds(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

def fit_all(X, y, A, seed, keep_grid=False):
    """Fit LR, EG, ADV and MLP(alpha=0) on (source) training data only. Returns fitted models, tuning log, grid models."""
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y).astype(int); A = np.asarray(A)
    pi = float(y.mean())
    strat = (pd.Series(A).astype(str) + "_" + pd.Series(y).astype(str)).values
    if len(y) < 10_000:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat)); tuning = "5-fold CV"
    else:
        i_fit, i_val = train_test_split(np.arange(len(y)), test_size=CFG["val_size"], stratify=strat, random_state=seed)
        folds = [(i_fit, i_val)]; tuning = "single 15% split"
    log = {"seed": seed, "n_train": len(y), "threshold_pi": pi, "tuning": tuning}
    lr = LogisticRegressionCV(Cs=CFG["lr_Cs"], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              scoring="neg_log_loss", max_iter=5000).fit(X, y)
    C = float(lr.C_[0]); log["lr_C"] = C
    # Reference: LR on each fold
    ref = mean_over_folds([val_scores(Fitted("LR", LogisticRegression(C=C, max_iter=5000).fit(X[tr], y[tr]), seed, y[tr].mean()),
                                      X[va], y[va], A[va]) for tr, va in folds])
    log["val_bal_acc_lr"], log["val_eod_lr"] = ref["bal_acc"], ref["eod"]
    # EG grid
    eg_grid = []
    for b in CFG["eg_bound_grid"]:
        sc = []
        for tr, va in folds:
            pi_f = float(y[tr].mean())
            m = make_eg(C, b, pi_f).fit(X[tr], y[tr], sensitive_features=A[tr])
            sc.append(val_scores(Fitted("EG", m, seed, pi_f), X[va], y[va], A[va]))
        eg_grid.append({"param": b, **mean_over_folds(sc)})
    b_star = choose(eg_grid, ref["bal_acc"])["param"]; log["eg_bound"] = b_star; log["eg_grid"] = eg_grid
    # ADV epochs (alpha = 0), warm-started checkpoints, mean validation log loss over folds
    ep_ll = {ep: [] for ep in CFG["adv_epoch_grid"]}
    for tr, va in folds:
        m0 = make_adv(0.0, CFG["adv_epoch_grid"][0], seed); m0.set_params(warm_start=True); done = 0
        for ep in CFG["adv_epoch_grid"]:
            m0.set_params(epochs=ep - done); m0.fit(X[tr], y[tr], sensitive_features=A[tr]); done = ep
            ep_ll[ep].append(log_loss(y[va], adv_proba(m0, X[va])))
    ep_log = [{"epochs": ep, "val_logloss": float(np.mean(v))} for ep, v in ep_ll.items()]
    epochs = min(ep_log, key=lambda e: e["val_logloss"])["epochs"]; log["adv_epochs"] = epochs; log["epoch_grid"] = ep_log
    adv_grid = []
    for a in CFG["adv_alpha_grid"]:
        sc = []
        for tr, va in folds:
            m = make_adv(a, epochs, seed).fit(X[tr], y[tr], sensitive_features=A[tr])
            sc.append(val_scores(Fitted("ADV", m, seed, float(y[tr].mean())), X[va], y[va], A[va]))
        adv_grid.append({"param": a, **mean_over_folds(sc)})
    a_star = choose(adv_grid, ref["bal_acc"])["param"]; log["adv_alpha"] = a_star; log["adv_grid"] = adv_grid
    # Refit chosen settings on the whole training part
    models = {"LR": Fitted("LR", lr, seed, pi),
              "EG": Fitted("EG", make_eg(C, b_star, pi).fit(X, y, sensitive_features=A), seed, pi),
              "ADV": Fitted("ADV", make_adv(a_star, epochs, seed).fit(X, y, sensitive_features=A), seed, pi),
              "MLP": Fitted("MLP", make_adv(0.0, epochs, seed).fit(X, y, sensitive_features=A), seed, pi)}
    grid_models = {}
    if keep_grid:   # every grid setting refitted on the whole training part, for the trade-off figure
        grid_models[("LR", None)] = models["LR"]
        for b in CFG["eg_bound_grid"]:
            grid_models[("EG", b)] = models["EG"] if b == b_star else Fitted("EG", make_eg(C, b, pi).fit(X, y, sensitive_features=A), seed, pi)
        for a in CFG["adv_alpha_grid"]:
            grid_models[("ADV", a)] = models["ADV"] if a == a_star else Fitted("ADV", make_adv(a, epochs, seed).fit(X, y, sensitive_features=A), seed, pi)
    return models, log, grid_models

MODELS = ["LR", "EG", "ADV", "MLP"]
MODEL_LABEL = {"LR": "Logistic regression", "EG": "Exponentiated gradient (EO)",
               "ADV": "Adversarial debiasing (EO)", "MLP": "MLP, no adversary (α = 0)"}

# %% [markdown]
# ## 8. Transfer experiment: train once on Broward 2013, freeze, score A / T / B
#
# Each seed redraws the 70/30 split of Broward 2013 (stratified by race × label) and re-initialises the networks. The same frozen models score every target, so differences between targets cannot come from retraining. Predictions are cached.

# %%
def run_regime(name, S, targets, use_offence=True, keep_grid=True):
    cache = CACHE / f"regime_{name}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    t0 = time.time()
    XS = design_matrix(S, use_offence).values; yS = S["y"].to_numpy(dtype=int); AS = S["race"].to_numpy(dtype=str)
    XT = {k: design_matrix(v, use_offence).values for k, v in targets.items()}
    res = {"name": name, "seeds": {}, "targets": {k: {"y": v["y"].to_numpy(dtype=int), "A": v["race"].to_numpy(dtype=str),
                                                       "male": v["male"].to_numpy(dtype=int)} for k, v in targets.items()}}
    for seed in CFG["seeds"]:
        strat = pd.Series(AS).astype(str) + "_" + pd.Series(yS).astype(str)
        i_tr, i_te = train_test_split(np.arange(len(yS)), test_size=CFG["test_size"], stratify=strat, random_state=seed)
        models, log, grid = fit_all(XS[i_tr], yS[i_tr], AS[i_tr], seed, keep_grid=keep_grid)
        sets = {"A": (XS[i_te], yS[i_te], AS[i_te], S["male"].to_numpy(dtype=int)[i_te])}
        sets.update({k: (XT[k], *[res["targets"][k][c] for c in ("y", "A", "male")]) for k in targets})
        pred = {m: {k: (models[m].proba(x), models[m].label(x)) for k, (x, *_ ) in sets.items()} for m in MODELS}
        gpred = {key: {k: (f.proba(x), f.label(x)) for k, (x, *_ ) in sets.items()} for key, f in grid.items()}
        train_flag = {m: float(models[m].label(XS[i_tr]).mean()) for m in MODELS}   # for the selection-matched rule
        res["seeds"][seed] = {"log": log, "pred": pred, "grid_pred": gpred, "train_flag": train_flag,
                              "A_test": {"y": yS[i_te], "A": AS[i_te], "male": S["male"].to_numpy(dtype=int)[i_te]}}
        print(f"[{name}] seed {seed}: C={log['lr_C']:.3g}, EG bound={log['eg_bound']}, ADV alpha={log['adv_alpha']}, "
              f"epochs={log['adv_epochs']}  ({time.time()-t0:.0f}s)")
    pickle.dump(res, open(cache, "wb")); return res

S1 = H1[H1.year == 2013]
TARGETS_1 = {"T": H1[H1.year == 2014], "B": G1[G1.nij_train == 0], "B_full": G1}
R1 = run_regime("one_year_primary", S1, TARGETS_1)

# %% [markdown]
# ## 9. Local-retraining reference (condition R)
#
# What fairness would an agency get if it retrained the same model family on its own data? Broward 2014: 70/30 split of 2014 itself (10 seeds). Georgia: train on NIJ training rows, test on NIJ test rows (5 seeds, because each fit uses 18,028 records). The same tuning protocol is applied inside each local training set.

# %%
def run_local(name, Htr_fn, seeds, use_offence=True):
    cache = CACHE / f"local_{name}.pkl"
    if cache.exists(): return pickle.load(open(cache, "rb"))
    out = {}; t0 = time.time()
    for seed in seeds:
        Htr, Hte = Htr_fn(seed)
        Xtr = design_matrix(Htr, use_offence).values; Xte = design_matrix(Hte, use_offence).values
        models, log, _ = fit_all(Xtr, Htr["y"].to_numpy(dtype=int), Htr["race"].to_numpy(dtype=str), seed)
        out[seed] = {"log": log, "y": Hte["y"].to_numpy(dtype=int), "A": Hte["race"].to_numpy(dtype=str),
                     "pred": {m: (models[m].proba(Xte), models[m].label(Xte)) for m in MODELS}}
        print(f"[local {name}] seed {seed} done ({time.time()-t0:.0f}s)")
    pickle.dump(out, open(cache, "wb")); return out

H14 = H1[H1.year == 2014]
def split_2014(seed):
    strat = H14["race"] + "_" + H14["y"].astype(str)
    tr, te = train_test_split(H14.index, test_size=CFG["test_size"], stratify=strat, random_state=seed)
    return H14.loc[tr], H14.loc[te]
LOCAL_T = run_local("broward_2014", split_2014, CFG["seeds"])
LOCAL_B = run_local("georgia", lambda s: (G1[G1.nij_train == 1], G1[G1.nij_train == 0]), CFG["r_nij_seeds"])

# %% [markdown]
# ## 10. Point estimates: mean (SD) across seeds
#
# SD across seeds shows **training instability**; bootstrap CIs in §11 show **test-sample uncertainty**. They are reported separately.

# %%
TEST_LABEL = {"A": "A: Broward 2013 hold-out", "T": "T: Broward 2014", "B": "B: Georgia NIJ test", "B_full": "Georgia NIJ all (robustness)"}

def seed_metrics(res, male_only=False, thr05=False):
    rows = []
    for seed, s in res["seeds"].items():
        for m in MODELS:
            for k, (p, h) in s["pred"][m].items():
                tgt = s["A_test"] if k == "A" else res["targets"][k]
                mask = tgt["male"] == 1 if male_only else np.ones(len(p), bool)
                if thr05 and m != "EG": h = (p >= 0.5).astype(int)   # robustness: the design's original 0.5 cut-off
                rows.append({"seed": seed, "model": m, "test": k, **metrics(tgt["y"][mask], h[mask], p[mask], tgt["A"][mask])})
    return pd.DataFrame(rows)

SM1 = seed_metrics(R1)
KEY = ["eod", "fpr_gap_signed", "tpr_gap_signed", "eopp", "dpd", "accuracy", "bal_acc", "auc", "brier", "sel_Black", "sel_White", "ece_Black", "ece_White"]
summ = SM1.groupby(["test", "model"])[KEY].agg(["mean", "std"])
summ.to_csv(TAB / "table_3a_point_estimates_mean_sd.csv")
def fmt_mean_sd(df, cols):
    t = pd.DataFrame(index=df.index)
    for c in cols: t[c] = df[(c, "mean")].map("{:.3f}".format) + " (" + df[(c, "std")].map("{:.3f}".format) + ")"
    return t
fmt_mean_sd(summ, ["eod", "fpr_gap_signed", "accuracy", "bal_acc", "auc", "sel_Black", "sel_White"])

# %%
# Tuning decisions per seed (transparency: reviewers will ask)
tune = pd.DataFrame([{k: v for k, v in s["log"].items() if not isinstance(v, list)} for s in R1["seeds"].values()])
tune.to_csv(TAB / "table_S4_tuning_decisions.csv", index=False)
tune

# %% [markdown]
# ## 11. Bootstrap inference and the five pre-stated primary tests
#
# Percentile bootstrap (1,000 resamples, stratified by race × label) of each test set; each resample's statistic is the **mean over the 10 seeds**, so CIs describe the seed-averaged model. Model differences on the same test set are paired (same resamples). Source-vs-target differences use independent resamples of the two test sets. p-values invert the bootstrap distribution: one-sided p = (1 + #{draws on the wrong side of 0}) / (B + 1); two-sided p = 2 × smaller one-sided p. Holm correction across the five primary tests; Benjamini–Hochberg across secondary contrasts.
#
# Let G = EOD(LR) − EOD(ADV) be the **debiasing gain**. Primary tests:
# 1. **H1** (RQ1): ΔEOD_A = EOD_A(ADV) − EOD_A(LR) < 0.
# 2. **H2** (RQ2, place): Δplace = EOD_B(ADV) − EOD_A(ADV) > 0 **and** accuracy drop Acc_A(ADV) − Acc_B(ADV) > 0 (intersection–union test: p = max of the two one-sided p).
# 3. **H3** (RQ3, place): D_place = G_B − G_A < 0 (the gain shrinks after the change of jurisdiction).
# 4. **RQ2-T** (time): Δtime = EOD_T(ADV) − EOD_A(ADV) ≠ 0 (two-sided; the proposal gave no direction for time).
# 5. **RQ3-T** (time): D_time = G_T − G_A ≠ 0 (two-sided).

# %%
def strat_idx(y, A, B, rng):
    strata = pd.Series(A).astype(str).values + "_" + pd.Series(y).astype(str).values
    cols = []
    for s in np.unique(strata):
        mem = np.where(strata == s)[0]; cols.append(mem[rng.integers(0, len(mem), size=(B, len(mem)))])
    return np.concatenate(cols, axis=1)

def boot_core(y, A, h, p, idx):
    Y = y[idx]; Bk = A[idx] == "Black"; Hh = h[idx]; P = p[idx]
    pos = Y == 1; neg = ~pos
    def r(mask): return (Hh * mask).sum(1) / mask.sum(1)
    tB, tW, fB, fW = r(pos & Bk), r(pos & ~Bk), r(neg & Bk), r(neg & ~Bk)
    R = rankdata(P, axis=1); n1 = pos.sum(1); n0 = neg.sum(1)
    auc = ((R * pos).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return {"eod": np.maximum(abs(tB - tW), abs(fB - fW)), "fpr_gap_signed": fB - fW, "tpr_gap_signed": tB - tW,
            "accuracy": (Hh == Y).mean(1), "auc": auc}

def boot_regime(res, models=MODELS, tests=("A", "T", "B")):
    """Returns dict[(model, test, metric)] -> array (B,) of seed-averaged bootstrap statistics."""
    rng = np.random.default_rng(CFG["boot_seed"]); B = CFG["n_boot"]; acc = {}
    fixed_idx = {k: strat_idx(res["targets"][k]["y"], res["targets"][k]["A"], B, rng) for k in tests if k != "A"}
    seeds = list(res["seeds"])
    for seed in seeds:
        s = res["seeds"][seed]; idxA = strat_idx(s["A_test"]["y"], s["A_test"]["A"], B, rng)
        for k in tests:
            tgt = s["A_test"] if k == "A" else res["targets"][k]; idx = idxA if k == "A" else fixed_idx[k]
            for m in models:
                p, h = s["pred"][m][k]
                for met, v in boot_core(tgt["y"], tgt["A"], h, p, idx).items():
                    acc.setdefault((m, k, met), []).append(v)
    return {key: np.mean(v, axis=0) for key, v in acc.items()}

def point(SM, m, k, met):
    return SM[(SM.model == m) & (SM.test == k)][met].mean()

def p_one(draws, direction):  # H1: stat < 0  -> direction="<"
    bad = (draws >= 0).sum() if direction == "<" else (draws <= 0).sum()
    return (1 + bad) / (len(draws) + 1)
def p_two(draws): return min(1.0, 2 * min(p_one(draws, "<"), p_one(draws, ">")))
def ci(d): return np.percentile(d, [2.5, 97.5])

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
    return adj
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)[::-1]; adj = np.empty_like(p); run = 1
    for rank, i in enumerate(o):
        run = min(run, p[i] * n / (n - rank)); adj[i] = run
    return adj

BS1 = boot_regime(R1)

def primary_tests(SM, BS, target_place="B", target_time="T", model="ADV", label=""):
    g = lambda k: BS[("LR", k, "eod")] - BS[(model, k, "eod")]                    # gain draws
    gp = lambda k: point(SM, "LR", k, "eod") - point(SM, model, k, "eod")           # gain point
    rows = []
    d = BS[(model, "A", "eod")] - BS[("LR", "A", "eod")]
    rows.append(("H1 (RQ1): ΔEOD_A = EOD_A(adv) − EOD_A(LR) < 0", point(SM, model, "A", "eod") - point(SM, "LR", "A", "eod"), d, p_one(d, "<")))
    d1 = BS[(model, target_place, "eod")] - BS[(model, "A", "eod")]
    d2 = BS[(model, "A", "accuracy")] - BS[(model, target_place, "accuracy")]
    rows.append(("H2 (RQ2): Δplace = EOD_B(adv) − EOD_A(adv) > 0 and accuracy drop > 0",
                 point(SM, model, target_place, "eod") - point(SM, model, "A", "eod"), d1, max(p_one(d1, ">"), p_one(d2, ">"))))
    d = g(target_place) - g("A")
    rows.append(("H3 (RQ3): D_place = G_B − G_A < 0", gp(target_place) - gp("A"), d, p_one(d, "<")))
    d = BS[(model, target_time, "eod")] - BS[(model, "A", "eod")]
    rows.append(("RQ2-T: Δtime = EOD_T(adv) − EOD_A(adv) ≠ 0", point(SM, model, target_time, "eod") - point(SM, model, "A", "eod"), d, p_two(d)))
    d = g(target_time) - g("A")
    rows.append(("RQ3-T: D_time = G_T − G_A ≠ 0", gp(target_time) - gp("A"), d, p_two(d)))
    t = pd.DataFrame([{"test": r[0], "estimate": r[1], "ci_low": ci(r[2])[0], "ci_high": ci(r[2])[1], "p_raw": r[3]} for r in rows])
    t["p_holm"] = holm(t.p_raw.values); t["reject_at_0.05"] = t.p_holm < CFG["alpha_level"]; t.insert(0, "analysis", label)
    acc_drop = point(SM, model, "A", "accuracy") - point(SM, model, target_place, "accuracy")
    return t, acc_drop, ci(d2)

PT1, accdrop, accdrop_ci = primary_tests(SM1, BS1, label="Primary (one-year label)")
PT1.to_csv(TAB / "table_4_primary_tests.csv", index=False)
print(f"H2 accuracy-drop component (ADV, A − B): {accdrop:.3f}, 95% CI [{accdrop_ci[0]:.3f}, {accdrop_ci[1]:.3f}]")
PT1.round(4)

# %%
# Secondary contrasts (all models, all targets, EOD / FPR gap / accuracy / AUC), BH-FDR
sec = []
for m in MODELS:
    for k in ("T", "B"):
        for met in ("eod", "fpr_gap_signed", "accuracy", "auc"):
            d = BS1[(m, k, met)] - BS1[(m, "A", met)]
            sec.append({"model": m, "contrast": f"{met}: {k} − A", "estimate": point(SM1, m, k, met) - point(SM1, m, "A", met),
                        "ci_low": ci(d)[0], "ci_high": ci(d)[1], "p_raw": p_two(d)})
    if m != "LR":
        for k in ("A", "T", "B"):
            for met in ("eod", "accuracy", "auc"):
                d = BS1[(m, k, met)] - BS1[("LR", k, met)]
                sec.append({"model": m, "contrast": f"{met}: {m} − LR on {k}", "estimate": point(SM1, m, k, met) - point(SM1, "LR", k, met),
                            "ci_low": ci(d)[0], "ci_high": ci(d)[1], "p_raw": p_two(d)})
SEC = pd.DataFrame(sec); SEC["p_bh"] = bh(SEC.p_raw.values)
SEC.to_csv(TAB / "table_S5_secondary_contrasts.csv", index=False)

# Main results table with bootstrap CIs (Table 3)
rows = []
for k in ("A", "T", "B"):
    for m in MODELS:
        r = {"test": TEST_LABEL[k], "model": MODEL_LABEL[m]}
        for met in ("eod", "fpr_gap_signed", "accuracy", "auc"):
            lo, hi = ci(BS1[(m, k, met)]); r[met] = f"{point(SM1, m, k, met):.3f} [{lo:.3f}, {hi:.3f}]"
        r["bal_acc"] = f"{point(SM1, m, k, 'bal_acc'):.3f}"; r["brier"] = f"{point(SM1, m, k, 'brier'):.3f}"
        r["flag rate B / W"] = f"{point(SM1, m, k, 'sel_Black'):.3f} / {point(SM1, m, k, 'sel_White'):.3f}"
        r["base rate B / W"] = f"{point(SM1, m, k, 'base_Black'):.3f} / {point(SM1, m, k, 'base_White'):.3f}"
        rows.append(r)
T3 = pd.DataFrame(rows); T3.to_csv(TAB / "table_3_main_results_ci.csv", index=False)
T3

# %% [markdown]
# ## 12. Does the debiasing gain persist? Retention and the local-retraining reference

# %%
def local_metrics(loc):
    return pd.DataFrame([{"seed": s, "model": m, **metrics(v["y"], v["pred"][m][1], v["pred"][m][0], v["A"])}
                         for s, v in loc.items() for m in MODELS])
LM_T, LM_B = local_metrics(LOCAL_T), local_metrics(LOCAL_B)
ret = []
G = lambda k: BS1[("LR", k, "eod")] - BS1[("ADV", k, "eod")]
for k, lm in (("T", LM_T), ("B", LM_B)):
    gA, gK = point(SM1, "LR", "A", "eod") - point(SM1, "ADV", "A", "eod"), point(SM1, "LR", k, "eod") - point(SM1, "ADV", k, "eod")
    rho_d = G(k) / G("A")
    loc_gain = lm[lm.model == "LR"].eod.mean() - lm[lm.model == "ADV"].eod.mean()
    ret.append({"target": TEST_LABEL[k], "gain_source_G_A": gA, "gain_target_G_k": gK, "difference_G_k_minus_G_A": gK - gA,
                "diff_ci_low": ci(G(k) - G("A"))[0], "diff_ci_high": ci(G(k) - G("A"))[1],
                "retention_rho": gK / gA if gA != 0 else np.nan, "rho_ci_low": ci(rho_d)[0], "rho_ci_high": ci(rho_d)[1],
                "source_gain_ci_low": ci(G("A"))[0], "source_gain_ci_high": ci(G("A"))[1],
                "transferred_ADV_eod": point(SM1, "ADV", k, "eod"),
                "local_LR_eod": lm[lm.model == "LR"].eod.mean(), "local_ADV_eod": lm[lm.model == "ADV"].eod.mean(),
                "local_gain": loc_gain, "local_ADV_accuracy": lm[lm.model == "ADV"].accuracy.mean(),
                "transferred_ADV_accuracy": point(SM1, "ADV", k, "accuracy"), "n_local_seeds": lm.seed.nunique()})
T5 = pd.DataFrame(ret); T5.to_csv(TAB / "table_5_retention_local_retraining.csv", index=False)
print("Note: ρ is a ratio of two noisy differences; if the source-gain CI includes 0, ρ is unstable and the "
      "difference G_k − G_A is the quantity to interpret.")
T5.T

# %% [markdown]
# ## 12b. Separating score transfer from threshold transfer (selection-rate-matched rule)
#
# Under the frozen rule, a Broward-trained model can flag a very different share of a new population, because the score distribution shifts with the population. If almost everyone is flagged, both groups' error rates approach 1 and the gaps shrink mechanically. To separate this **threshold transfer** from the transfer of the **ranking** the model learned, every frozen model is also evaluated with a threshold that flags the same share of each test population as it flagged in its own training data (q_m, per model and seed). The rule uses only the unlabelled target scores, never target outcomes; it corresponds to an agency keeping the tool's flag rate constant. The design listed this as a robustness check ("threshold set to match the source selection rate"); it is reported here in full because the frozen-threshold result in Georgia turned out to be driven by saturation.

# %%
def rethreshold(res):
    out = {"name": res["name"] + "_selection_matched", "targets": res["targets"], "seeds": {}}
    for seed, s in res["seeds"].items():
        pred = {}
        for m in MODELS:
            q = s["train_flag"][m]; pred[m] = {}
            for k, (p, h) in s["pred"][m].items():
                t = np.quantile(p, 1 - q); pred[m][k] = (p, (p >= t).astype(int))
        out["seeds"][seed] = {**s, "pred": pred}
    return out

R1s = rethreshold(R1); SM1s = seed_metrics(R1s); BS1s = boot_regime(R1s)
PT1s, accdrop_s, accdrop_s_ci = primary_tests(SM1s, BS1s, label="Secondary: frozen scores, selection-rate-matched threshold")
PT1s.to_csv(TAB / "table_4b_tests_selection_matched.csv", index=False)
rows = []
for k in ("A", "T", "B"):
    for m in MODELS:
        r = {"test": TEST_LABEL[k], "model": MODEL_LABEL[m]}
        for lab, SM, BS in (("frozen", SM1, BS1), ("matched", SM1s, BS1s)):
            lo, hi = ci(BS[(m, k, "eod")]); r[f"EOD {lab}"] = f"{point(SM, m, k, 'eod'):.3f} [{lo:.3f}, {hi:.3f}]"
            r[f"flag rate {lab} (B/W)"] = f"{point(SM, m, k, 'sel_Black'):.2f}/{point(SM, m, k, 'sel_White'):.2f}"
            r[f"accuracy {lab}"] = f"{point(SM, m, k, 'accuracy'):.3f}"
        rows.append(r)
T3b = pd.DataFrame(rows); T3b.to_csv(TAB / "table_3b_frozen_vs_selection_matched.csv", index=False)
print(f"H2 accuracy-drop component (matched rule): {accdrop_s:.3f} [{accdrop_s_ci[0]:.3f}, {accdrop_s_ci[1]:.3f}]")
display(PT1s.round(4)); T3b

# %% [markdown]
# ## 13. Robustness checks
#
# (a) Proposal's **two-year label**: source Broward 2013 (two-year file), time target 2014 Q1 (the only 2014 quarter with complete two-year follow-up), place target Georgia (Year 1 or Year 2 arrest). (b) **Without the offence crosswalk** (age, sex, priors only). (c) **Male-only** evaluation. (d) The design's original **0.5 threshold** (LR, ADV, MLP; EG keeps its trained rule). (e) **Full Georgia file** instead of NIJ test rows (reported in the primary rows as `B_full`).

# %%
S2 = H2[H2.year == 2013]
R2 = run_regime("two_year_label", S2, {"T": H2[(H2.year == 2014) & (H2.quarter == 1)], "B": G2[G2.nij_train == 0]}, keep_grid=False)
R3 = run_regime("no_offence_features", S1, {"T": TARGETS_1["T"], "B": TARGETS_1["B"]}, use_offence=False, keep_grid=False)
SM2, SM3, SM1m, SM1t = seed_metrics(R2), seed_metrics(R3), seed_metrics(R1, male_only=True), seed_metrics(R1, thr05=True)
BS2, BS3 = boot_regime(R2), boot_regime(R3)
PT2, *_ = primary_tests(SM2, BS2, label="Robustness (a): two-year label, 2014 Q1")
PT3, *_ = primary_tests(SM3, BS3, label="Robustness (b): no offence features")
rob_tests = pd.concat([PT1, PT2, PT3]); rob_tests.to_csv(TAB / "table_6a_robustness_tests.csv", index=False)

rob = []
for lab, SM, tests in (("Primary (one-year)", SM1, ("A", "T", "B", "B_full")), ("(a) two-year label", SM2, ("A", "T", "B")),
                       ("(b) no offence features", SM3, ("A", "T", "B")), ("(c) male-only evaluation", SM1m, ("A", "T", "B")),
                       ("(d) threshold 0.5 (EG unchanged)", SM1t, ("A", "T", "B"))):
    for k in tests:
        for m in MODELS:
            x = SM[(SM.model == m) & (SM.test == k)]
            rob.append({"analysis": lab, "test": k, "model": m, "eod_mean": x.eod.mean(), "eod_sd": x.eod.std(),
                        "accuracy_mean": x.accuracy.mean(), "bal_acc_mean": x.bal_acc.mean(), "auc_mean": x.auc.mean(),
                        "flag_rate_Black": x.sel_Black.mean(), "flag_rate_White": x.sel_White.mean(),
                        "base_Black": x.base_Black.mean(), "base_White": x.base_White.mean()})
ROB = pd.DataFrame(rob); ROB.to_csv(TAB / "table_6b_robustness_point_estimates.csv", index=False)
display_cols = ["analysis", "test", "model", "eod_mean", "accuracy_mean", "auc_mean"]
display(rob_tests.round(4))
ROB[ROB.analysis.str.startswith("(d)")].round(3)

# %% [markdown]
# ## 14. Figures (300 dpi PNG + vector PDF)
#
# Colour encodes model (blue LR, orange EG, aqua ADV, grey MLP reference) or race (violet Black, amber White) and is always paired with a marker shape and a legend or direct label, so no figure depends on colour alone.

# %%
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "lines.linewidth": 2, "pdf.fonttype": 42})
MC = {"LR": "#257de0", "EG": "#f47230", "ADV": "#00b894", "MLP": "#8a8a8a"}
MK = {"LR": "o", "EG": "s", "ADV": "D", "MLP": "^"}
RC = {"Black": "#6a4ce2", "White": "#f2a600"}; RK = {"Black": "o", "White": "s"}
SHORT = {"A": "A: Broward\n2013 hold-out", "T": "T: Broward\n2014 (time)", "B": "B: Georgia\nNIJ (place)"}
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); plt.show()

# Figure 1: study design
fig, ax = plt.subplots(figsize=(7.6, 3.1)); ax.set_axis_off(); ax.set_xlim(0, 10.4); ax.set_ylim(0, 4.3)
def box(x, y, w, h, text, fc="#f4f4f4", ec="#666666", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, weight="bold" if bold else "normal", color="#191919")
box(0.05, 1.6, 2.45, 1.1, "Broward County, FL\n2013 screenings\n70 % train, tuned\nby 5-fold CV")
box(3.0, 1.6, 2.2, 1.1, "Train once, freeze\nLR · EG · ADV\n(+ MLP, α = 0)", fc="#e8f4ff", bold=True)
box(6.05, 3.05, 4.25, 0.95, "A   Broward 2013 hold-out (30 %)\nno shift  →  RQ1 / H1")
box(6.05, 1.70, 4.25, 0.95, "T   Broward 2014, all quarters\nshift in time (one year)  →  RQ2-T, RQ3-T")
box(6.05, 0.35, 4.25, 0.95, "B   Georgia NIJ parolees, released 2013–15\nshift in place  →  RQ2 / H2, RQ3 / H3")
for y in (3.52, 2.17, 0.82):
    ax.annotate("", xy=(6.0, y), xytext=(5.25, 2.15), arrowprops=dict(arrowstyle="->", color="#666666", lw=1.1, shrinkA=0, shrinkB=0))
ax.annotate("", xy=(2.95, 2.15), xytext=(2.55, 2.15), arrowprops=dict(arrowstyle="->", color="#666666", lw=1.1, shrinkA=0, shrinkB=0))
ax.text(5.2, 0.02, "Reference R: the same model families retrained locally on 2014 or Georgia data", ha="center", fontsize=7.2, color="#666666")
save(fig, "fig1_study_design")

# %%
# Figure 2: label-selection diagnostic
fig, ax = plt.subplots(figsize=(6.6, 3.2)); x = np.arange(len(diag))
series = [("two_year_label__two_year_file", "Two-year label, ProPublica two-year file", "#ec4647", "o"),
          ("one_year_label__two_year_file", "One-year label, two-year file", "#f2a600", "s"),
          ("one_year_label__all_screenings_file", "One-year label, all-screenings file (primary)", "#257de0", "D")]
for col, lab, c, mk in series:
    ax.plot(x, 100 * diag[col], color=c, marker=mk, markersize=6, label=lab)
ax.axvline(4.5, color="#999999", lw=1, ls="--"); ax.text(4.42, 52, "complete two-year\nfollow-up ends here", fontsize=7.5, color="#666666", va="center", ha="right",
                                                         bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_xticks(x); ax.set_xticklabels(diag.period, rotation=0); ax.set_ylabel("Rearrest rate (%)"); ax.set_ylim(0, 105)
ax.set_xlabel("COMPAS screening quarter (Black and White defendants)")
ax.legend(loc="upper left", frameon=False); save(fig, "fig2_label_selection_diagnostic")

# %%
# Figure 3: base rates by race across samples (one-year label)
fig, ax = plt.subplots(figsize=(5.6, 2.9)); names = ["Broward 2013 (source)", "Broward 2014 (time target)", "Georgia NIJ test (place target)"]
for j, g in enumerate(GROUPS):
    vals = [100 * SAMPLES[n][SAMPLES[n].race == g].y.mean() for n in names]
    xs = np.arange(3) + (j - 0.5) * 0.18
    ax.vlines(xs, 0, vals, color=RC[g], lw=2); ax.scatter(xs, vals, color=RC[g], marker=RK[g], s=40, zorder=3, label=g, edgecolor="white", linewidth=1)
    for xx, v in zip(xs, vals): ax.text(xx, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5, color="#191919")
ax.set_xticks(range(3)); ax.set_xticklabels(["Broward 2013\n(source)", "Broward 2014\n(time)", "Georgia NIJ\n(place)"])
ax.set_ylabel("One-year rearrest rate (%)"); ax.set_ylim(0, max(45, ax.get_ylim()[1])); ax.legend(frameon=False, loc="upper left")
save(fig, "fig3_base_rates")

# %%
# Figure 4: main result — EOD, accuracy, AUC with 95% bootstrap CIs
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True)
for ax, met, lab in zip(axes, ("eod", "accuracy", "auc"), ("Equalized-odds difference\n(lower = fairer)", "Accuracy", "AUC")):
    for i, m in enumerate(MODELS):
        xs = np.arange(3) + (i - 1.5) * 0.17
        est = [point(SM1, m, k, met) for k in ("A", "T", "B")]; cis = np.array([ci(BS1[(m, k, met)]) for k in ("A", "T", "B")])
        ax.errorbar(xs, est, yerr=[np.array(est) - cis[:, 0], cis[:, 1] - np.array(est)], fmt=MK[m], color=MC[m], ms=5.5,
                    elinewidth=1.2, capsize=0, label=MODEL_LABEL[m], mec="white", mew=0.8)
    ax.set_title(lab); ax.set_xticks(range(3)); ax.set_xticklabels(["A\n2013", "T\n2014", "B\nGeorgia"])
axes[0].set_ylim(bottom=0)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08)); fig.tight_layout()
save(fig, "fig4_main_results")

# %%
# Figure 5: TPR and FPR by race, per model
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.4), sharey="row")
for c, m in enumerate(["LR", "EG", "ADV"]):
    for r, rate in enumerate(("tpr", "fpr")):
        ax = axes[r, c]
        for j, g in enumerate(GROUPS):
            vals = [point(SM1, m, k, f"{rate}_{g}") for k in ("A", "T", "B")]
            ax.plot(np.arange(3), vals, color=RC[g], marker=RK[g], ms=5.5, label=g, mec="white", mew=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["A 2013", "T 2014", "B Georgia"])
        if r == 0: ax.set_title(MODEL_LABEL[m])
        if c == 0: ax.set_ylabel("True positive rate" if rate == "tpr" else "False positive rate")
axes[0, 0].legend(frameon=False); fig.tight_layout(); save(fig, "fig5_error_rates_by_race")

# %%
# Figure 6: fairness–accuracy trade-off curves (tuning-grid models, fitted on the 2013 fit split), mean over seeds
def grid_curve(res, kind, k):
    pts = {}
    for s in res["seeds"].values():
        tgt = s["A_test"] if k == "A" else res["targets"][k]
        for (knd, prm), preds in s["grid_pred"].items():
            if knd != kind: continue
            p, h = preds[k]; mm = metrics(tgt["y"], h, p, tgt["A"])
            pts.setdefault(prm, []).append((mm["accuracy"], mm["eod"]))
    return sorted((prm, *np.mean(v, axis=0)) for prm, v in pts.items() if prm is not None) if kind != "LR" else [(None, *np.mean(pts[None], axis=0))]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
for ax, k in zip(axes, ("A", "T", "B")):
    for kind in ("EG", "ADV"):
        cv = grid_curve(R1, kind, k); ax.plot([c[1] for c in cv], [c[2] for c in cv], color=MC[kind], marker=MK[kind], ms=5, label=MODEL_LABEL[kind], mec="white", mew=0.8)
    lr = grid_curve(R1, "LR", k)[0]; ax.scatter(lr[1], lr[2], color=MC["LR"], marker=MK["LR"], s=45, zorder=3, label=MODEL_LABEL["LR"], edgecolor="white")
    ax.set_title(SHORT[k].replace("\n", " ")); ax.set_xlabel("Accuracy")
axes[0].set_ylabel("Equalized-odds difference"); axes[0].set_ylim(bottom=0)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); save(fig, "fig6_tradeoff_curves")

# %%
# Figure 7: calibration by race (pooled over seeds), LR vs ADV
def reliability(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); i = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    return [(p[i == b].mean(), y[i == b].mean(), (i == b).sum()) for b in range(bins) if (i == b).sum() >= 20]
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), sharex=True, sharey=True)
for r, m in enumerate(("LR", "ADV")):
    for c, k in enumerate(("A", "T", "B")):
        ax = axes[r, c]; ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        for g in GROUPS:
            ys, ps = [], []
            for s in R1["seeds"].values():
                tgt = s["A_test"] if k == "A" else R1["targets"][k]; msk = tgt["A"] == g
                ys.append(tgt["y"][msk]); ps.append(s["pred"][m][k][0][msk])
            rel = reliability(np.concatenate(ys), np.concatenate(ps))
            ax.plot([q[0] for q in rel], [q[1] for q in rel], color=RC[g], marker=RK[g], ms=4.5, label=g, mec="white", mew=0.6)
        if r == 0: ax.set_title(SHORT[k].replace("\n", " "))
        if c == 0: ax.set_ylabel(f"{MODEL_LABEL[m]}\nobserved rearrest rate")
        if r == 1: ax.set_xlabel("Predicted probability")
axes[0, 0].legend(frameon=False, loc="upper left"); fig.tight_layout(); save(fig, "fig7_calibration")

# %%
# Figure 8: seed-to-seed spread of EOD (training instability)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for i, m in enumerate(MODELS):
    for j, k in enumerate(("A", "T", "B")):
        v = SM1[(SM1.model == m) & (SM1.test == k)].eod.values
        xs = j + (i - 1.5) * 0.18 + np.linspace(-0.04, 0.04, len(v))
        ax.scatter(xs, v, color=MC[m], marker=MK[m], s=16, alpha=0.9, label=MODEL_LABEL[m] if j == 0 else None, edgecolor="white", linewidth=0.5)
ax.set_xticks(range(3)); ax.set_xticklabels(["A: 2013 hold-out", "T: 2014", "B: Georgia"]); ax.set_ylabel("EOD per seed"); ax.set_ylim(bottom=0)
ax.legend(frameon=False, ncol=2, fontsize=7.5); save(fig, "fig8_seed_spread")

# %%
# Figure 9: debiasing gain G = EOD(LR) − EOD(ADV): source, transferred, and locally retrained
fig, ax = plt.subplots(figsize=(6.6, 3.0)); labs, est, lo, hi, kind = [], [], [], [], []
for k in ("A", "T", "B"):
    d = G(k); labs.append({"A": "Source\n2013 hold-out", "T": "Transferred\nto 2014", "B": "Transferred\nto Georgia"}[k])
    est.append(point(SM1, "LR", k, "eod") - point(SM1, "ADV", k, "eod")); lo.append(ci(d)[0]); hi.append(ci(d)[1]); kind.append("frozen")
for nm, lm in (("Retrained\non 2014", LM_T), ("Retrained\non Georgia", LM_B)):
    gs = lm[lm.model == "LR"].set_index("seed").eod - lm[lm.model == "ADV"].set_index("seed").eod
    labs.append(nm); est.append(gs.mean()); lo.append(gs.min()); hi.append(gs.max()); kind.append("local")
for i in range(len(labs)):
    c = MC["ADV"] if kind[i] == "frozen" else "#8a8a8a"
    ax.errorbar(i, est[i], yerr=[[est[i] - lo[i]], [hi[i] - est[i]]], fmt="D" if kind[i] == "frozen" else "^", color=c, ms=6, elinewidth=1.3, mec="white")
ax.axhline(0, color="#999999", lw=1); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=7.8)
ax.set_ylabel("Debiasing gain\nEOD(LR) − EOD(ADV)")
ax.set_xlim(-0.5, len(labs) - 0.5)
fig.text(0.5, -0.07, "◆ frozen Broward-2013 models (95 % bootstrap CI)     ▲ retrained locally (range across seeds)",
         ha="center", fontsize=7.4, color="#666666")
save(fig, "fig9_gain_retention")

# %%
# Figure 10: frozen vs selection-rate-matched threshold — flag rate and EOD
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
for i, m in enumerate(["LR", "EG", "ADV"]):
    for rule, SM, BS, mfc in (("frozen threshold", SM1, BS1, None), ("matched flag rate", SM1s, BS1s, "white")):
        xs = np.arange(3) + (i - 1) * 0.22 + (0.05 if mfc else -0.05)
        fl = [0.5 * (point(SM, m, k, "sel_Black") + point(SM, m, k, "sel_White")) for k in ("A", "T", "B")]
        est = [point(SM, m, k, "eod") for k in ("A", "T", "B")]; cis = np.array([ci(BS[(m, k, "eod")]) for k in ("A", "T", "B")])
        kw = dict(color=MC[m], marker=MK[m], ms=5.5, mfc=mfc or MC[m], mec=MC[m], lw=0)
        axes[0].plot(xs, fl, **kw, label=f"{m}, {rule}")
        axes[1].errorbar(xs, est, yerr=[np.array(est) - cis[:, 0], cis[:, 1] - np.array(est)], fmt=MK[m], color=MC[m],
                         mfc=mfc or MC[m], mec=MC[m], ms=5.5, elinewidth=1.1)
for ax, t in zip(axes, ("Share of population flagged", "Equalized-odds difference (95 % CI)")):
    ax.set_title(t); ax.set_xticks(range(3)); ax.set_xticklabels(["A 2013", "T 2014", "B Georgia"])
axes[0].set_ylim(0, 1); axes[1].set_ylim(bottom=0)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
fig.tight_layout(); save(fig, "fig10_threshold_vs_score_transfer")

# %% [markdown]
# ## 15. Automatic results digest (for drafting only — verify every number against the tables)

# %%
def fmt_ci(m, k, met): lo, hi = ci(BS1[(m, k, met)]); return f"{point(SM1, m, k, met):.3f} [{lo:.3f}, {hi:.3f}]"
lines = ["RESULTS DIGEST (one-year label; mean over 10 seeds; 95% bootstrap CI)"]
for k in ("A", "T", "B"):
    lines.append(f"\n{TEST_LABEL[k]}: base rate Black {point(SM1,'LR',k,'base_Black'):.3f}, White {point(SM1,'LR',k,'base_White'):.3f}")
    for m in MODELS:
        lines.append(f"  {MODEL_LABEL[m]:30s} EOD {fmt_ci(m,k,'eod')}  acc {fmt_ci(m,k,'accuracy')}  AUC {fmt_ci(m,k,'auc')}  "
                     f"bal.acc {point(SM1,m,k,'bal_acc'):.3f}  FPR B/W {point(SM1,m,k,'fpr_Black'):.3f}/{point(SM1,m,k,'fpr_White'):.3f}  "
                     f"TPR B/W {point(SM1,m,k,'tpr_Black'):.3f}/{point(SM1,m,k,'tpr_White'):.3f}")
lines.append("\nPrimary tests (Holm-adjusted):")
for _, r in PT1.iterrows():
    lines.append(f"  {r.test}: est {r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], p_raw={r.p_raw:.4f}, p_Holm={r.p_holm:.4f}, reject={r['reject_at_0.05']}")
lines.append(f"  H2 accuracy-drop component: {accdrop:+.3f} [{accdrop_ci[0]:+.3f}, {accdrop_ci[1]:+.3f}]")
lines.append("\nSecondary tests, selection-rate-matched threshold (Holm-adjusted):")
for _, r in PT1s.iterrows():
    lines.append(f"  {r.test}: est {r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], p_raw={r.p_raw:.4f}, p_Holm={r.p_holm:.4f}, reject={r['reject_at_0.05']}")
lines.append(f"  H2 accuracy-drop component (matched): {accdrop_s:+.3f} [{accdrop_s_ci[0]:+.3f}, {accdrop_s_ci[1]:+.3f}]")
for k in ("A", "T", "B"):
    lines.append(f"  {TEST_LABEL[k]} matched rule: " + "; ".join(f"{m} EOD {point(SM1s,m,k,'eod'):.3f}, flag {0.5*(point(SM1s,m,k,'sel_Black')+point(SM1s,m,k,'sel_White')):.2f}" for m in MODELS))
lines.append("\nRetention / local retraining:\n" + T5.round(3).T.to_string())
digest = "\n".join(lines); print(digest); (OUT / "results_digest.txt").write_text(digest)

# %% [markdown]
# ## 16. Reproducibility record and download

# %%
record = {"versions": VERSIONS, "CFG": CFG,
          "data_md5": {**{k: md5(DATA / k) for k in BROWARD_URLS}, NIJ_NAME: md5(NIJ_PATH)},
          "n_features": len(FEATURE_NAMES), "features": FEATURE_NAMES,
          "tables": sorted(p.name for p in TAB.glob("*.csv")), "figures": sorted(p.name for p in FIG.glob("*.png"))}
json.dump(record, open(OUT / "reproducibility_record.json", "w"), indent=2, default=str)
with zipfile.ZipFile("fairness_travel_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and "cache" not in p.parts: z.write(p)
print("Wrote fairness_travel_outputs.zip with", len(record["tables"]), "tables and", len(record["figures"]), "figures")
try:
    from google.colab import files; files.download("fairness_travel_outputs.zip")
except ImportError:
    pass
