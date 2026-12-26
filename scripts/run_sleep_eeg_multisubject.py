#!/usr/bin/env python
"""Subject-independent multi-subject validation on PhysioNet Sleep-EDF Expanded.

Dataset provenance
------------------
* Source: PhysioNet Sleep-EDF Database Expanded (sleep-cassette subset, night 1
  per subject), fetched via ``mne.datasets.sleep_physionet.age.fetch_data``.
* Original paper: Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C.,
  & Oberye, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback
  loop: the slow-wave microcontinuity of the EEG. IEEE Transactions on
  Biomedical Engineering, 47(9), 1185-1194. DOI: 10.1109/10.867928.
* PhysioNet DOI: 10.13026/C2X676 (Goldberger et al., 2000).
* Licence: Open Data Commons Attribution License v1.0 (ODC-By 1.0).

Leakage-free evaluation protocol
--------------------------------
1. Subjects are partitioned into subject-independent cross-validation folds
   (default: 5-fold CV over 10 subjects, or Leave-One-Subject-Out if fewer than
   10 subjects are supplied). No subject ever appears in both train and test.
2. Primary normalisation (``train_global``): feature mean and standard deviation
   are estimated strictly on the training-fold subjects' raw log relative band
   powers and applied frozen to held-out test subjects.
3. Secondary ablation (``per_night_unsupervised``): each recording is z-scored
   using only its own unlabelled EEG spectrum (zero label usage) to quantify
   cross-subject baseline spectral shift.
4. For unsupervised models (``GaussianHMM`` and full-covariance ``GMM``), the
   Hungarian state-to-stage mapping is fitted strictly on the training subjects'
   ground-truth AASM labels and applied frozen to unseen test subjects.
5. Baselines evaluated on the identical splits: Majority-Class, Unsupervised
   full-covariance GMM (K=5, no Markov transitions), and Supervised Multinomial
   Logistic Regression on the same 5 spectral features.

Outputs (saved without overwriting the single-night baseline artifacts):
  - artifacts/sleep_multisubject_metrics.json
  - artifacts/sleep_multisubject_per_subject.csv
  - artifacts/sleep_multisubject_summary.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

from hmm_engine import (
    GaussianHMM,
    align_states_hungarian,
    apply_state_mapping,
    calculate_detailed_classification_metrics,
    confusion_matrix,
)
from hmm_engine.neuro_pipeline import (
    EPOCH_SECONDS,
    STAGE_NAMES,
    compute_bandpower_features,
    fetch_sleep_edf,
    load_epoched_eeg,
)

ALL_STAGES = [0, 1, 2, 3, 4]
STAGE_ORDER_NAMES = [STAGE_NAMES[s] for s in ALL_STAGES]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="Sleep-EDF subject IDs (default: 0..9, one night per subject)",
    )
    p.add_argument("--recording", type=int, default=1, help="Night index (1 or 2)")
    p.add_argument("--data-path", default=None, help="MNE data directory (default: ~/mne_data)")
    p.add_argument("--n-folds", type=int, default=5, help="Subject-independent CV folds")
    p.add_argument("--k", type=int, default=5, help="Hidden states / mixture components")
    p.add_argument("--n-init", type=int, default=5, help="EM restarts for HMM and GMM")
    p.add_argument("--max-iters", type=int, default=200)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--reg-covar", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wake-margin", type=int, default=60)
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes across CV folds")
    p.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    return p.parse_args(argv)


def load_subject_features(
    subjects: Sequence[int],
    recording: int = 1,
    data_path: str | None = None,
    wake_margin: int | None = 60,
) -> List[Dict[str, object]]:
    """Fetch and extract un-standardised raw log relative band powers per subject."""
    records: List[Dict[str, object]] = []
    for subj in subjects:
        psg_path, hyp_path = fetch_sleep_edf(subject=int(subj), recording=int(recording), data_path=data_path)
        epochs, labels, sfreq = load_epoched_eeg(psg_path, hyp_path, wake_margin_epochs=wake_margin)
        X_raw = compute_bandpower_features(epochs, sfreq)
        records.append(
            {
                "subject": int(subj),
                "recording": int(recording),
                "n_epochs": int(X_raw.shape[0]),
                "X_raw": X_raw.astype(np.float64),
                "y": labels.astype(np.int64),
            }
        )
    return records


def make_subject_folds(n_subjects: int, n_folds: int) -> List[Tuple[List[int], List[int]]]:
    """Deterministic contiguous subject-independent CV splits."""
    if n_subjects < 2:
        raise ValueError("Need at least 2 subjects for subject-independent cross-validation.")
    effective_folds = min(int(n_folds), n_subjects)
    indices = np.arange(n_subjects, dtype=int)
    chunks = np.array_split(indices, effective_folds)
    folds: List[Tuple[List[int], List[int]]] = []
    for f in range(effective_folds):
        test_idx = chunks[f].tolist()
        train_idx = [i for i in range(n_subjects) if i not in set(test_idx)]
        folds.append((train_idx, test_idx))
    return folds


def standardize_fold(
    train_raw: Sequence[np.ndarray],
    test_raw: Sequence[np.ndarray],
    mode: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Standardize features without label or test-set leakage."""
    if mode == "train_global":
        stacked = np.vstack(train_raw)
        mu = stacked.mean(axis=0, keepdims=True)
        sd = np.maximum(stacked.std(axis=0, ddof=1, keepdims=True), 1e-8)
        X_train = [(x - mu) / sd for x in train_raw]
        X_test = [(x - mu) / sd for x in test_raw]
        return X_train, X_test
    if mode == "per_night_unsupervised":
        def _znorm(x: np.ndarray) -> np.ndarray:
            mu = x.mean(axis=0, keepdims=True)
            sd = np.maximum(x.std(axis=0, ddof=1, keepdims=True), 1e-8)
            return (x - mu) / sd
        return [_znorm(x) for x in train_raw], [_znorm(x) for x in test_raw]
    raise ValueError(f"Unknown standardization mode: {mode}")


def _summarize_scalar_distribution(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _run_single_fold(task: Dict[str, object]) -> Tuple[int, Dict[str, Dict[int, np.ndarray]], Dict[str, object]]:
    import torch

    torch.set_num_threads(1)
    fold_id = int(task["fold_id"])
    train_idx = task["train_idx"]
    test_idx = task["test_idx"]
    train_raw = task["train_raw"]
    test_raw = task["test_raw"]
    y_train_list = task["y_train_list"]
    train_subjects = task["train_subjects"]
    test_subjects = task["test_subjects"]
    norm_mode = str(task["norm_mode"])
    k = int(task["k"])
    n_init = int(task["n_init"])
    max_iters = int(task["max_iters"])
    tol = float(task["tol"])
    reg_covar = float(task["reg_covar"])
    seed = int(task["seed"])

    y_train_cat = np.concatenate(y_train_list)
    X_train_list, X_test_list = standardize_fold(train_raw, test_raw, mode=norm_mode)
    X_train_cat = np.vstack(X_train_list)

    fold_preds: Dict[str, Dict[int, np.ndarray]] = {
        "majority_class": {},
        "gmm_unsupervised": {},
        "hmm_unsupervised": {},
        "logreg_supervised": {},
    }

    # 1. Majority-class baseline (training fold mode)
    vals, counts = np.unique(y_train_cat, return_counts=True)
    maj_stage = int(vals[int(np.argmax(counts))])
    for idx, x_te in zip(test_idx, X_test_list):
        fold_preds["majority_class"][idx] = np.full(x_te.shape[0], maj_stage, dtype=np.int64)

    # 2. Unsupervised full-covariance GMM (no temporal dynamics, train-only Hungarian map)
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        reg_covar=reg_covar,
        n_init=n_init,
        max_iter=max_iters,
        random_state=seed + fold_id,
    )
    gmm.fit(X_train_cat)
    gmm_train_pred = gmm.predict(X_train_cat)
    _, gmm_map = align_states_hungarian(y_train_cat, gmm_train_pred)
    for idx, x_te in zip(test_idx, X_test_list):
        raw_pred = gmm.predict(x_te)
        fold_preds["gmm_unsupervised"][idx] = apply_state_mapping(raw_pred, gmm_map, default_label=maj_stage)

    # 3. Unsupervised Multi-Sequence GaussianHMM (train-only Hungarian map)
    hmm = GaussianHMM(
        n_states=k,
        reg_covar=reg_covar,
        init="kmeans",
        n_init=n_init,
        seed=seed + fold_id,
    )
    hmm.fit_sequences(X_train_list, max_iters=max_iters, tol=tol)
    hmm_train_pred = np.concatenate([hmm.decode_viterbi(x).cpu().numpy() for x in X_train_list])
    _, hmm_map = align_states_hungarian(y_train_cat, hmm_train_pred)
    for idx, x_te in zip(test_idx, X_test_list):
        raw_pred = hmm.decode_viterbi(x_te).cpu().numpy()
        fold_preds["hmm_unsupervised"][idx] = apply_state_mapping(raw_pred, hmm_map, default_label=maj_stage)

    # 4. Supervised Multinomial Logistic Regression on the same 5 features
    clf = LogisticRegression(max_iter=1000, random_state=seed + fold_id)
    clf.fit(X_train_cat, y_train_cat)
    for idx, x_te in zip(test_idx, X_test_list):
        fold_preds["logreg_supervised"][idx] = clf.predict(x_te).astype(np.int64)

    diag = {
        "fold": fold_id,
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "hmm_n_iter": int(hmm.n_iter_),
        "hmm_converged": bool(hmm.converged_),
        "hmm_train_loglik": float(hmm.log_likelihood_),
        "hmm_train_mapping": {int(st): STAGE_NAMES[int(lbl)] for st, lbl in sorted(hmm_map.items())},
        "gmm_train_mapping": {int(st): STAGE_NAMES[int(lbl)] for st, lbl in sorted(gmm_map.items())},
    }
    return fold_id, fold_preds, diag


def evaluate_subject_independent_cv(
    records: Sequence[Dict[str, object]],
    *,
    norm_mode: str = "train_global",
    n_folds: int = 5,
    k: int = 5,
    n_init: int = 5,
    max_iters: int = 200,
    tol: float = 1e-5,
    reg_covar: float = 1e-3,
    seed: int = 42,
    workers: int = 1,
) -> Dict[str, object]:
    """Run leakage-free subject-independent CV across HMM and three baselines."""
    folds = make_subject_folds(len(records), n_folds)
    model_names = ["majority_class", "gmm_unsupervised", "hmm_unsupervised", "logreg_supervised"]
    oof_preds: Dict[str, Dict[int, np.ndarray]] = {m: {} for m in model_names}
    fold_diagnostics: List[Dict[str, object]] = []

    tasks = []
    for fold_id, (train_idx, test_idx) in enumerate(folds):
        tasks.append(
            {
                "fold_id": fold_id,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_raw": [records[i]["X_raw"] for i in train_idx],
                "test_raw": [records[i]["X_raw"] for i in test_idx],
                "y_train_list": [records[i]["y"] for i in train_idx],
                "train_subjects": [int(records[i]["subject"]) for i in train_idx],
                "test_subjects": [int(records[i]["subject"]) for i in test_idx],
                "norm_mode": norm_mode,
                "k": k,
                "n_init": n_init,
                "max_iters": max_iters,
                "tol": tol,
                "reg_covar": reg_covar,
                "seed": seed,
            }
        )

    if int(workers) > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as pool:
            results = list(pool.map(_run_single_fold, tasks))
    else:
        results = [_run_single_fold(t) for t in tasks]

    for _, fold_preds, diag in sorted(results, key=lambda item: item[0]):
        for m in model_names:
            oof_preds[m].update(fold_preds[m])
        fold_diagnostics.append(diag)

    y_all = np.concatenate([r["y"] for r in records])
    model_summaries: Dict[str, object] = {}
    per_subject_rows: List[Dict[str, object]] = []

    for m in model_names:
        y_pred_all = np.concatenate([oof_preds[m][i] for i in range(len(records))])
        pooled = calculate_detailed_classification_metrics(
            y_all, y_pred_all, labels=ALL_STAGES, label_names=STAGE_NAMES
        )
        cm, _ = confusion_matrix(y_all, y_pred_all, labels=ALL_STAGES)

        subj_acc, subj_bal, subj_mf1, subj_kap = [], [], [], []
        for i, rec in enumerate(records):
            sm = calculate_detailed_classification_metrics(
                rec["y"], oof_preds[m][i], labels=ALL_STAGES, label_names=STAGE_NAMES
            )
            subj_acc.append(sm["accuracy"])
            subj_bal.append(sm["balanced_accuracy"])
            subj_mf1.append(sm["macro_f1"])
            subj_kap.append(sm["cohen_kappa"])
            per_subject_rows.append(
                {
                    "normalization": norm_mode,
                    "model": m,
                    "subject": int(rec["subject"]),
                    "n_epochs": int(rec["n_epochs"]),
                    "accuracy": float(sm["accuracy"]),
                    "balanced_accuracy": float(sm["balanced_accuracy"]),
                    "macro_f1": float(sm["macro_f1"]),
                    "cohen_kappa": float(sm["cohen_kappa"]),
                }
            )

        model_summaries[m] = {
            "pooled": pooled,
            "confusion_matrix_rows_true_cols_pred": cm.tolist(),
            "per_subject_summary": {
                "accuracy": _summarize_scalar_distribution(subj_acc),
                "balanced_accuracy": _summarize_scalar_distribution(subj_bal),
                "macro_f1": _summarize_scalar_distribution(subj_mf1),
                "cohen_kappa": _summarize_scalar_distribution(subj_kap),
            },
        }

    return {
        "normalization": norm_mode,
        "n_folds": len(folds),
        "folds": fold_diagnostics,
        "models": model_summaries,
        "per_subject_rows": per_subject_rows,
    }


def plot_validation_summary(
    primary: Dict[str, object],
    per_night: Dict[str, object],
    out_path: Path,
) -> None:
    """Create a 3-panel summary figure for the subject-independent Sleep-EDF study."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), layout="constrained")

    model_order = [
        ("majority_class", "Majority\nClass"),
        ("gmm_unsupervised", "GMM\n(Unsup.)"),
        ("hmm_unsupervised", "HMM\n(Unsup.)"),
        ("logreg_supervised", "LogReg\n(Sup.)"),
    ]
    metrics_spec = [
        ("macro_f1", "Macro-F1", "#0072B2"),
        ("balanced_accuracy", "Balanced Acc.", "#009E73"),
        ("cohen_kappa", "Cohen's $\\kappa$", "#D55E00"),
    ]

    # Panel A: Primary (train_global) per-subject mean +/- SD across models
    x = np.arange(len(model_order))
    w = 0.25
    for idx, (mkey, mlbl, col) in enumerate(metrics_spec):
        means = [primary["models"][m]["per_subject_summary"][mkey]["mean"] for m, _ in model_order]
        stds = [primary["models"][m]["per_subject_summary"][mkey]["std"] for m, _ in model_order]
        axes[0].bar(x + (idx - 1) * w, means, width=w, yerr=stds, capsize=3, color=col, alpha=0.88, label=mlbl)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in model_order], fontsize=8.5)
    axes[0].set_ylim(-0.05, 0.90)
    axes[0].axhline(0.0, color="#333333", lw=0.8)
    axes[0].set_ylabel("Subject-independent score (mean $\\pm$ SD)")
    axes[0].set_title("A. Subject-Independent CV (Train-Fold Z-Score)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Class-specific pooled F1 (Wake, N1, N2, N3, REM)
    xs = np.arange(len(STAGE_ORDER_NAMES))
    wb = 0.20
    comp_models = [
        ("gmm_unsupervised", primary, "GMM (train-z)", "#E69F00"),
        ("hmm_unsupervised", primary, "HMM (train-z)", "#0072B2"),
        ("hmm_unsupervised", per_night, "HMM (per-night-z)", "#56B4E9"),
        ("logreg_supervised", primary, "LogReg (train-z)", "#009E73"),
    ]
    for idx, (mkey, res_obj, lbl, col) in enumerate(comp_models):
        f1s = [res_obj["models"][mkey]["pooled"]["per_class"][st]["f1"] for st in STAGE_ORDER_NAMES]
        axes[1].bar(xs + (idx - 1.5) * wb, f1s, width=wb, color=col, alpha=0.90, label=lbl)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(STAGE_ORDER_NAMES, fontsize=9.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("Pooled out-of-fold F1")
    axes[1].set_title("B. Class-Specific F1 by AASM Stage", fontweight="bold")
    axes[1].legend(loc="upper right", frameon=False, fontsize=7.6)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Row-normalized pooled out-of-fold confusion matrix for HMM (train_global)
    cm = np.asarray(primary["models"]["hmm_unsupervised"]["confusion_matrix_rows_true_cols_pred"], dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums
    im = axes[2].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    axes[2].set_xticks(range(5))
    axes[2].set_yticks(range(5))
    axes[2].set_xticklabels(STAGE_ORDER_NAMES, fontsize=8.5)
    axes[2].set_yticklabels(STAGE_ORDER_NAMES, fontsize=8.5)
    axes[2].set_xlabel("Predicted AASM Stage (Frozen Train Map)")
    axes[2].set_ylabel("Clinician AASM Stage")
    axes[2].set_title("C. HMM Out-of-Fold Recall Matrix (Train-Fold Z-Score)", fontweight="bold")
    for r in range(5):
        for c in range(5):
            val = cm_norm[r, c]
            axes[2].text(
                c,
                r,
                f"{val:.2f}\n({int(cm[r, c])})",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white" if val > 0.55 else "black",
            )
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03, label="Row proportion")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main(argv=None) -> Dict[str, object]:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PhysioNet Sleep-EDF subjects {args.subjects} (night {args.recording}) ...")
    records = load_subject_features(
        subjects=args.subjects,
        recording=args.recording,
        data_path=args.data_path,
        wake_margin=args.wake_margin,
    )
    total_epochs = sum(int(r["n_epochs"]) for r in records)
    y_all = np.concatenate([r["y"] for r in records])
    class_counts = {STAGE_NAMES[s]: int((y_all == s).sum()) for s in ALL_STAGES}
    class_shares = {k: round(v / total_epochs, 4) for k, v in class_counts.items()}
    print(f"Loaded {len(records)} subjects, {total_epochs} total 30s epochs. Class counts: {class_counts}", flush=True)

    t0 = time.perf_counter()
    print(f"Running primary subject-independent CV (train_global z-scoring, workers={args.workers}) ...", flush=True)
    res_primary = evaluate_subject_independent_cv(
        records,
        norm_mode="train_global",
        n_folds=args.n_folds,
        k=args.k,
        n_init=args.n_init,
        max_iters=args.max_iters,
        tol=args.tol,
        reg_covar=args.reg_covar,
        seed=args.seed,
        workers=args.workers,
    )
    print(f"  Primary CV finished in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    print(f"Running unsupervised per-night z-scoring ablation (workers={args.workers}) ...", flush=True)
    res_per_night = evaluate_subject_independent_cv(
        records,
        norm_mode="per_night_unsupervised",
        n_folds=args.n_folds,
        k=args.k,
        n_init=args.n_init,
        max_iters=args.max_iters,
        tol=args.tol,
        reg_covar=args.reg_covar,
        seed=args.seed,
        workers=args.workers,
    )
    print(f"  Per-night ablation finished in {time.perf_counter() - t1:.1f}s", flush=True)

    csv_path = out_dir / "sleep_multisubject_per_subject.csv"
    all_rows = res_primary["per_subject_rows"] + res_per_night["per_subject_rows"]
    fieldnames = [
        "normalization",
        "model",
        "subject",
        "n_epochs",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
    ]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    fig_path = out_dir / "sleep_multisubject_summary.png"
    plot_validation_summary(res_primary, res_per_night, fig_path)

    payload = {
        "dataset": {
            "name": "PhysioNet Sleep-EDF Database Expanded (sleep-cassette)",
            "citation": "Kemp et al. (2000), IEEE Trans. Biomed. Eng. 47(9):1185-1194",
            "paper_doi": "10.1109/10.867928",
            "dataset_doi": "10.13026/C2X676",
            "licence": "ODC-By 1.0",
            "channel": "EEG Fpz-Cz",
            "epoch_seconds": EPOCH_SECONDS,
            "wake_margin_epochs": args.wake_margin,
            "subjects": [int(r["subject"]) for r in records],
            "recording": int(args.recording),
            "n_subjects": len(records),
            "total_epochs": int(total_epochs),
            "epochs_per_subject": {int(r["subject"]): int(r["n_epochs"]) for r in records},
            "class_counts": class_counts,
            "class_proportions": class_shares,
        },
        "config": {
            "n_folds": args.n_folds,
            "k": args.k,
            "n_init": args.n_init,
            "max_iters": args.max_iters,
            "tol": args.tol,
            "reg_covar": args.reg_covar,
            "seed": args.seed,
        },
        "primary_train_global": {k: v for k, v in res_primary.items() if k != "per_subject_rows"},
        "ablation_per_night_unsupervised": {k: v for k, v in res_per_night.items() if k != "per_subject_rows"},
    }
    json_path = out_dir / "sleep_multisubject_metrics.json"
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    for label, res in [("PRIMARY (train_global)", res_primary), ("ABLATION (per_night_unsupervised)", res_per_night)]:
        print(f"\n=== {label} ===")
        print("| Model | Pooled Acc | Balanced Acc | Macro-F1 | Kappa | Per-Subj Macro-F1 (mean +/- SD) | Per-Subj Kappa (mean +/- SD) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for m in ("majority_class", "gmm_unsupervised", "hmm_unsupervised", "logreg_supervised"):
            p = res["models"][m]["pooled"]
            ps = res["models"][m]["per_subject_summary"]
            print(
                f"| {m} | {p['accuracy']:.3f} | {p['balanced_accuracy']:.3f} | "
                f"{p['macro_f1']:.3f} | {p['cohen_kappa']:.3f} | "
                f"{ps['macro_f1']['mean']:.3f} +/- {ps['macro_f1']['std']:.3f} | "
                f"{ps['cohen_kappa']['mean']:.3f} +/- {ps['cohen_kappa']['std']:.3f} |"
            )
    print(f"\nSaved JSON   -> {json_path}")
    print(f"Saved CSV    -> {csv_path}")
    print(f"Saved Figure -> {fig_path}")
    return payload


if __name__ == "__main__":
    main()
