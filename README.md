# Does Fairness Travel?

**Testing Adversarial Debiasing of Recidivism Prediction Across Jurisdictions and Time:
Evidence from Broward County COMPAS and Georgia NIJ Parole Data**

Proshan Sharma Prithu · Master's Program in Artificial Intelligence, Woosong University
Course: Principles of AI (Fall 2026) · Instructor: Tumennast Erdenebold

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Prithu5073/fairness-travel/blob/main/Fairness_Travel_Analysis.ipynb)

---

## What this study does

Three recidivism classifiers are trained **once** on Broward County (Florida) COMPAS screenings from 2013, then **frozen** and scored unchanged on three test sets:

| Condition | Test set | Shift |
|---|---|---|
| A | Broward 2013 hold-out (30 %) | none |
| T | Broward 2014 (all four quarters) | time (one year later) |
| B | Georgia NIJ parolees, test rows (released 2013–2015) | place (new jurisdiction) |

Models: logistic regression (LR), Fairlearn `ExponentiatedGradient` with an equalized-odds constraint (EG), and Fairlearn `AdversarialFairnessClassifier` with an equalized-odds adversary (ADV). An MLP without the adversary (α = 0) is included as an ablation. Locally retrained models on 2014 and Georgia data serve as a reference.

## Main results (one-year rearrest label; mean over 10 seeds; 95 % bootstrap CI)

| | Broward 2013 | Broward 2014 | Georgia |
|---|---|---|---|
| Equalized-odds difference, LR | 0.257 | 0.196 | 0.020 |
| Equalized-odds difference, ADV | 0.180 | 0.137 | 0.026 |
| Accuracy, ADV | 0.599 | 0.628 | 0.394 |

- **RQ1.** Adversarial debiasing reduced the in-place gap: ΔEOD = −0.076 [−0.098, −0.050], Holm-adjusted p = 0.005.
- **Time.** The debiasing gain largely persisted one year later: retention ρ = 0.76; the time contrasts were not significant.
- **Place.** The gain was lost in Georgia: D = −0.082 [−0.108, −0.054], Holm p = 0.005. The small Georgia gap under the frozen threshold reflects threshold saturation (about 85 % of parolees flagged), not equal treatment; a selection-rate-matched analysis confirms that the gain does not transfer.

Full numbers: [`outputs/results_digest.txt`](outputs/results_digest.txt) and the CSV files in [`outputs/tables/`](outputs/tables/).

## Independent replication

The unchanged notebook was re-run from a fresh Google Colab runtime on 30 November 2026 with different library versions (scikit-learn 1.6.1, PyTorch 2.14.1). Every hypothesis verdict was the same; logistic-regression and exponentiated-gradient results were identical, and neural-network results differed only in the third decimal. See [`replication/colab_2026-11-30/REPLICATION.md`](replication/colab_2026-11-30/REPLICATION.md).

## Repository contents

| Path | What it is |
|---|---|
| `Fairness_Travel_Analysis.ipynb` | The analysis notebook (clean; run this in Google Colab) |
| `Fairness_Travel_Analysis_executed.ipynb` | The same notebook after a full run, with every output and figure embedded |
| `fairness_travel.py` | The identical code as a single Python script |
| `outputs/figures/` | Figures 1–10 (PNG, 300 dpi, and vector PDF) |
| `outputs/tables/` | Tables 2–6 and supplementary tables S1–S5 (CSV) |
| `outputs/analysis_plan.json` | The pre-specified analysis settings |
| `outputs/reproducibility_record.json` | Library versions, data checksums, list of outputs |
| `docs/DECISIONS_LOG.md` | Every analysis decision and its justification |
| `replication/` | Independent Colab re-run: its results digest and a comparison with the original run |
| `requirements.txt` | Library versions used for the reported run |

## How to reproduce

**Google Colab (recommended)**
1. Click the *Open in Colab* badge above, or upload `Fairness_Travel_Analysis.ipynb` to Colab.
2. `Runtime → Run all`.
3. When prompted, upload `nij-challenge2021_full_dataset.csv` (see *Data* below). The two Broward files download automatically, and their MD5 checksums are verified.
4. A full run takes about 60–90 minutes on a CPU runtime. Outputs are saved to `outputs/` and downloaded as `fairness_travel_outputs.zip`.

**Locally**
```bash
pip install -r requirements.txt
# put nij-challenge2021_full_dataset.csv in data/
python fairness_travel.py
```

The pipeline is fully seeded, so a rerun reproduces `outputs/results_digest.txt`. Differences in the last digit can occur with other library versions.

## Data (not included in this repository)

- **Broward County COMPAS**: ProPublica, `compas-analysis` repository, https://github.com/propublica/compas-analysis. Files used: `compas-scores.csv` (primary one-year label) and `compas-scores-two-years.csv` (two-year label, robustness check). Downloaded automatically by the notebook.
- **Georgia**: National Institute of Justice (2021), *Recidivism Forecasting Challenge*, https://nij.ojp.gov/funding/recidivism-forecasting-challenge. File used: `nij-challenge2021_full_dataset.csv`. Download it from NIJ; it is not redistributed here.

Both datasets are public and de-identified. No attempt is made to re-identify any person. Race is used only to audit fairness and is never a model input.

## Integrity notes

- All analysis settings were fixed in the `CFG` cell before any model was scored on a target data set; all tuning uses Broward 2013 training data only.
- Every reported number is produced by this code.
- AI assistance (coding and analysis support) was used in building this pipeline and is disclosed in the accompanying manuscript.
