# Multi-Subject Subject-Independent Sleep-EDF Empirical Validation

## 1. Motivation & Dataset Selection

The baseline sleep-staging benchmark in `scripts/run_sleep_eeg.py` evaluates `GaussianHMM` on a **single subject and single night** (`subject=0, recording=1`) using **in-sample Hungarian state-to-stage alignment**. While useful as an end-to-end verification check, single-night in-sample alignment cannot measure cross-subject generalization because:
1. Both the HMM parameters and the feature standardization are fitted on the evaluated night itself.
2. Optimizing the Hungarian permutation against the evaluated night's clinician labels leaks label information into the reported score.

### Why PhysioNet Sleep-EDF over an Open Behavioural Reversal-Learning Dataset?

Before implementing this study, we compared two candidate real-data validations across the portfolio:
1. **PhysioNet Sleep-EDF Expanded (`regime-hmm-engine`):**
   - Already supported by `src/hmm_engine/neuro_pipeline.py` with reproducible programmatic access via MNE (`mne.datasets.sleep_physionet.age.fetch_data`) and SHA-1 integrity verification.
   - Publicly licensed under **ODC-By 1.0** with permanent PhysioNet DOI (`10.13026/C2X676`) and peer-reviewed reference (Kemp et al., 2000, DOI `10.1109/10.867928`).
   - Provides clinician-scored 5-stage AASM ground truth across dozens of independent subjects, directly addressing the main empirical limitation of `regime-hmm-engine` without altering the underlying statistical model.
2. **Open human probabilistic reversal-learning datasets (`reversal-learning-models`):**
   - Public human PRL datasets (e.g., OpenNeuro `ds004295` reward/punishment EEG reversal learning, or OSF two-armed bandit datasets) typically employ criteria-based reversals (reversing after $k$ consecutive correct responses rather than a Markov hazard $h$), asymmetric reward/punishment blocks, or strong choice perseveration/lapse dynamics.
   - Fitting the current minimalist 2- or 3-parameter `RW` / `Bayes` models directly to those tasks without adding stickiness, asymmetric learning rates, and lapse terms would conflate model misspecification with cognitive-mechanism comparison.

Accordingly, extending `regime-hmm-engine` to a **10-subject, subject-independent 5-fold cross-validation** on PhysioNet Sleep-EDF provides the cleanest, highest-integrity real-data validation.

---

## 2. Dataset Provenance & Access

- **Dataset:** PhysioNet Sleep-EDF Database Expanded (`sleep-cassette` subset, night 1 per subject)
- **Original Publication:** B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, and J. J. L. Oberyé (2000), *"Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG,"* *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194. DOI: [10.1109/10.867928](https://doi.org/10.1109/10.867928)
- **Dataset DOI:** [10.13026/C2X676](https://doi.org/10.13026/C2X676) (Goldberger et al., 2000, PhysioNet v1.0.0)
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0)
- **Cohort:** 10 independent subjects (`subjects = 0..9`, night `1` only, `EEG Fpz-Cz` channel, 30-second AASM epochs with 30-minute `wake_margin=60` trimming before first and after last sleep epoch).

---

## 3. Leakage-Free Experimental Protocol

Implemented in `scripts/run_sleep_eeg_multisubject.py` using exact multi-sequence Baum–Welch (`GaussianHMM.fit_sequences` in `src/hmm_engine/core.py`):

1. **Subject-Independent 5-Fold Cross-Validation:** The 10 subjects are partitioned into 5 disjoint folds (8 training subjects, 2 held-out test subjects per fold). Every subject is evaluated strictly out-of-fold; no epoch from a test subject ever enters training, scaling, or state-to-stage mapping.
2. **Zero Artificial Boundary Transitions:** `GaussianHMM.fit_sequences` runs the forward–backward E-step independently on each training night and aggregates initial posteriors (`log_gamma[0]`), transition counts (`log_xi_sum`), and emission responsibilities in log space—preventing spurious end-of-night-to-start-of-next-subject transitions.
3. **Preprocessing & Normalization Control:**
   - **Primary (`train_global`):** Mean and standard deviation of the 5 log relative band powers (`delta, theta, alpha, sigma, beta`) are computed strictly on the 8 training subjects and applied frozen to the 2 held-out test subjects.
   - **Unsupervised Ablation (`per_night_unsupervised`):** Each recording is z-scored using only its own unlabelled EEG band powers (zero label usage) to isolate the impact of inter-subject baseline spectral shift (electrode impedance / individual EEG amplitude offsets).
4. **Zero-Leakage State Alignment:** For unsupervised models (`GaussianHMM` and `GMM`), the Hungarian bijection (`align_states_hungarian`) is solved **strictly on the training fold's clinician labels** and applied frozen (`apply_state_mapping`) to unseen test subjects.
5. **Baselines on Identical Folds:**
   - **Majority-Class:** Always predicts the training fold's modal AASM stage.
   - **Unsupervised Full-Covariance GMM (`K=5`):** Same 5 spectral features, `reg_covar=1e-3`, `n_init=5`, and frozen training-fold Hungarian map, **without** Markov transition dynamics (directly isolating the value of temporal HMM modelling).
   - **Supervised Multinomial Logistic Regression:** Linear discriminative reference trained on the exact same 5 spectral features and training labels (without temporal smoothing).

---

## 4. Empirical Results

All results below were generated by:

```bash
python scripts/run_sleep_eeg_multisubject.py --subjects 0 1 2 3 4 5 6 7 8 9 --n-folds 5 --n-init 3 --max-iters 150 --tol 1e-4 --workers 5 --seed 42
```

Artifacts: `artifacts/sleep_multisubject_metrics.json`, `artifacts/sleep_multisubject_per_subject.csv`, and `artifacts/sleep_multisubject_summary.png`.

### 4.1 Cohort & Class Imbalance (`N = 10` subjects, `9,913` total 30-second epochs)

| AASM Stage | Wake | N1 | N2 | N3 | REM | Total |
|---|---:|---:|---:|---:|---:|---:|
| Epoch Count | 1,760 | 764 | 4,312 | 1,483 | 1,594 | **9,913** |
| Share (%) | 17.75% | **7.71%** | **43.50%** | 14.96% | 16.08% | 100.00% |

Subjects contribute between `672` epochs (subject 5) and `1,235` epochs (subject 4). All 5 folds converged cleanly in Baum–Welch EM (`13`–`74` iterations in `train_global`; `21`–`44` iterations in `per_night_unsupervised`).

### 4.2 Primary Protocol: Strict Train-Fold Standardization (`train_global`, zero leakage)

| Model | Pooled Acc | Balanced Acc | Macro-F1 | Cohen's $\kappa$ | Per-Subject Macro-F1 (Mean ± SD / Median [IQR] / Min–Max) | Per-Subject $\kappa$ (Mean ± SD / Median [IQR]) |
|---|---:|---:|---:|---:|---|---|
| Majority-Class | 0.435 | 0.200 | 0.121 | 0.000 | 0.119 ± 0.023 / 0.131 [0.032] / 0.075–0.139 | 0.000 ± 0.000 / 0.000 [0.000] |
| GMM (`K=5`, unsup., no transitions) | 0.469 | 0.465 | 0.437 | 0.324 | 0.425 ± 0.107 / 0.426 [0.183] / 0.276–0.560 | 0.318 ± 0.120 / 0.320 [0.193] |
| **GaussianHMM (`K=5`, unsup.)** | **0.543** | **0.529** | **0.500** | **0.413** | **0.484 ± 0.124 / 0.495 [0.159] / 0.327–0.692** | **0.409 ± 0.156 / 0.404 [0.195]** |
| Logistic Regression (supervised, 5 features) | 0.729 | 0.636 | 0.629 | 0.625 | 0.618 ± 0.070 / 0.626 [0.090] / 0.522–0.748 | 0.626 ± 0.080 / 0.641 [0.103] |

### 4.3 Class-Specific Performance (`train_global`, Pooled Out-of-Fold)

| AASM Stage (Support) | GMM P / R / F1 | **GaussianHMM P / R / F1** | LogReg (Sup.) P / R / F1 |
|---|---|---|---|
| Wake (`1,760`) | 0.224 / 0.345 / 0.272 | **0.481 / 0.568 / 0.521** | 0.698 / 0.762 / 0.728 |
| N1 (`764`) | 0.215 / 0.276 / 0.242 | **0.172 / 0.297 / 0.218** | 0.345 / 0.151 / 0.210 |
| N2 (`4,312`) | 0.866 / 0.441 / 0.584 | **0.870 / 0.514 / 0.646** | 0.831 / 0.823 / 0.827 |
| N3 (`1,483`) | 0.503 / 0.705 / 0.587 | **0.598 / 0.736 / 0.660** | 0.727 / 0.717 / 0.722 |
| REM (`1,594`) | 0.456 / 0.558 / 0.502 | **0.395 / 0.533 / 0.454** | 0.602 / 0.726 / 0.659 |

### 4.4 Unsupervised Per-Night Z-Scoring Ablation (`per_night_unsupervised`, zero label leakage)

Normalizing each night using only its own unlabelled EEG spectrum removes inter-subject electrode/impedance baseline offsets:

| Model | Pooled Acc | Balanced Acc | Macro-F1 | Cohen's $\kappa$ | Per-Subject Macro-F1 (Mean ± SD) | Per-Subject $\kappa$ (Mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|
| Majority-Class | 0.435 | 0.200 | 0.121 | 0.000 | 0.119 ± 0.023 | 0.000 ± 0.000 |
| GMM (`K=5`, unsup.) | 0.481 | 0.453 | 0.439 | 0.332 | 0.431 ± 0.104 | 0.345 ± 0.145 |
| **GaussianHMM (`K=5`, unsup.)** | **0.543** | **0.542** | **0.534** | **0.431** | **0.515 ± 0.075** | **0.434 ± 0.105** |
| Logistic Regression (supervised) | 0.735 | 0.643 | 0.644 | 0.632 | 0.631 ± 0.068 | 0.639 ± 0.083 |

### 4.5 Scientific Interpretation

1. **Temporal Markov dynamics materially improve unsupervised staging:** On identical features, splits, and frozen train-fold Hungarian mappings, multi-sequence `GaussianHMM` outperforms the static full-covariance `GMM` by **`+0.074` accuracy, `+0.064` balanced accuracy, `+0.063` macro-F1, and `+0.089` Cohen's $\kappa$** under `train_global` (and **`+0.095` macro-F1, `+0.099` $\kappa$** under `per_night_unsupervised`).
2. **Inter-subject spectral shift drives variance:** Unsupervised per-night z-scoring cuts HMM per-subject Macro-F1 SD from `0.124` to `0.075` (and $\kappa$ SD from `0.156` to `0.105`), lifting Wake F1 (`0.521 -> 0.693`), N3 F1 (`0.660 -> 0.781`, exceeding linear LogReg's `0.718`), and REM F1 (`0.454 -> 0.608`). However, under per-night z-scoring the unsupervised HMM allocates an extra cluster inside dominant `N2` (`1,984` N2 epochs absorbed into the N1-mapped state), illustrating a classic limitation of unsupervised likelihood maximization under severe class imbalance (`N1 = 7.7%`).
3. **Honest ceiling relative to supervised models:** Unsupervised `GaussianHMM` remains well below supervised Logistic Regression (`Macro-F1 0.500 vs. 0.629`, `κ 0.413 vs. 0.625` in `train_global`), and all single-channel `Fpz-Cz` models exhibit poor `N1` F1 (`0.21`–`0.24`) and substantial REM/Wake confusion (`31%` of HMM REM epochs predicted as Wake) due to the absence of EOG and EMG channels.

![Multi-subject Sleep-EDF summary](../artifacts/sleep_multisubject_summary.png)

---

## 5. Limitations & Class Imbalance

- **Severe Class Imbalance:** AASM stage `N1` (light transitional sleep) typically comprises a small fraction of total epochs and shares overlapping theta/alpha spectral energy with `Wake` and `REM`, making `N1` systematically difficult for any 5-feature unsupervised model.
- **Single-Channel EEG (`Fpz-Cz`) Only:** Clinical AASM scoring relies heavily on electrooculography (EOG, rapid eye movements) and chin electromyography (EMG, muscle atonia) to separate `REM` from `N1` and `Wake`. Using a single frontal-central EEG channel imposes an intrinsic information ceiling on all four models compared here.
- **Gaussian Emission Assumption:** Log relative band powers exhibit skewness and movement artifacts that violate exact multivariate normality, contributing to inter-subject variance under global scaling.
- **Reproducibility:** Run `python scripts/run_sleep_eeg_multisubject.py --seed 42` to reproduce all metrics, per-subject CSV tables, and `artifacts/sleep_multisubject_summary.png`.
