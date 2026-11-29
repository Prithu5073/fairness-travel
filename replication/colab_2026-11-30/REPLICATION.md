# Independent replication in Google Colab (30 November 2026)

The unchanged notebook (`Fairness_Travel_Analysis.ipynb`) was run from a fresh Google Colab CPU runtime under the author's Google account, using the public Broward files (downloaded by the notebook, MD5-verified) and the NIJ file (MD5 `3f5cd7885118bc519a1d8218551ed59d`, identical to the original). The run started at about 01:40 KST and finished at 04:16 KST without errors. The executed notebook, with every output and figure, is included here as `Fairness_Travel_Analysis_colab_run.ipynb`. It was exported directly from the Colab session; the only edit is that the author's student ID was removed from the title cell. `results_digest_colab.txt` is the digest that run printed.

## Software versions

| Library | Original run (`outputs/`) | Colab replication |
|---|---|---|
| Python | 3.13 | 3.13 |
| numpy | 2.5.3 | 2.4.6 |
| pandas | 3.0.5 | 2.2.3 |
| scikit-learn | 1.9.1 | 1.6.1 |
| fairlearn | 0.15.0 | 0.15.0 |
| torch (CPU) | 2.15.0 | 2.14.1 |
| matplotlib | 3.11.2 | 3.10.0 |

## Primary tests: original vs replication

| Test | Original estimate [95 % CI], Holm p | Colab estimate [95 % CI], Holm p | Same verdict |
|---|---|---|---|
| H1: ΔEOD in Broward 2013 < 0 | −0.076 [−0.098, −0.050], 0.005 | −0.073 [−0.096, −0.049], 0.005 | Yes (supported) |
| H2: Δplace > 0 and accuracy drop | −0.154 [−0.186, −0.137], 1.000 | −0.158 [−0.189, −0.140], 1.000 | Yes (not supported) |
| H3: gain lost in Georgia | −0.082 [−0.108, −0.054], 0.005 | −0.079 [−0.105, −0.052], 0.005 | Yes (supported) |
| RQ2-T: Δtime ≠ 0 | −0.043 [−0.095, +0.013], 0.312 | −0.046 [−0.096, +0.010], 0.276 | Yes (not significant) |
| RQ3-T: D_time ≠ 0 | −0.018 [−0.049, +0.022], 0.803 | −0.015 [−0.047, +0.024], 0.907 | Yes (not significant) |

The selection-rate-matched secondary tests also give the same verdicts in both runs.

## Interpretation

- All results from logistic regression and exponentiated gradient (scikit-learn and Fairlearn reductions) are **identical** to three decimals, and all tuning choices for every seed match the original run.
- Results involving the PyTorch networks (adversarial debiasing and the α = 0 MLP) differ in the third decimal (e.g., ADV EOD on Broward 2013: 0.180 vs 0.183). This is expected floating-point variation across PyTorch versions and CPUs; neural-network training is not bit-reproducible across platforms even with fixed seeds.
- The largest difference is in the Georgia local-retraining reference (local ADV EOD 0.031 vs 0.043), which uses only 5 seeds; it is a reference point, not a tested hypothesis.
- **No conclusion changes.** The manuscript reports the original run (`outputs/`); this replication is reported as a reproducibility check.
