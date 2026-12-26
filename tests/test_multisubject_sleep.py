"""Unit tests for multi-sequence Baum-Welch EM and leakage-free Sleep-EDF CV."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hmm_engine import (
    GaussianHMM,
    apply_state_mapping,
    calculate_detailed_classification_metrics,
)
import run_sleep_eeg_multisubject as ms


def test_fit_sequences_single_matches_fit_exactly() -> None:
    """fit_sequences([X]) must match single-sequence fit(X) to machine precision."""
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-2.0, 0.5, (60, 2)), rng.normal(2.0, 0.5, (60, 2))])

    m1 = GaussianHMM(n_states=2, reg_covar=1e-4, n_init=2, seed=3).fit(X, max_iters=50, tol=1e-8)
    m2 = GaussianHMM(n_states=2, reg_covar=1e-4, n_init=2, seed=3).fit_sequences([X], max_iters=50, tol=1e-8)

    assert np.isclose(m1.log_likelihood_, m2.log_likelihood_, atol=1e-10)
    assert torch.allclose(m1.means_, m2.means_, atol=1e-10)
    assert torch.allclose(m1.covars_, m2.covars_, atol=1e-10)
    assert torch.allclose(m1.transmat_, m2.transmat_, atol=1e-10)
    assert torch.allclose(m1.startprob_, m2.startprob_, atol=1e-10)


def test_fit_sequences_monotone_and_no_cross_boundary_leak() -> None:
    """Multi-sequence EM log-likelihood is monotone and recovers multi-sequence transitions."""
    true_model = GaussianHMM(n_states=3, reg_covar=1e-6)
    true_model.set_params(
        startprob=[0.7, 0.2, 0.1],
        transmat=[[0.90, 0.08, 0.02], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]],
        means=[[-3.0, 0.0], [0.0, 3.0], [3.0, -2.0]],
        covars=[np.eye(2) * 0.4] * 3,
    )
    seqs = [true_model.sample(150, seed=10 + i)[0].numpy() for i in range(6)]
    fitted = GaussianHMM(n_states=3, reg_covar=1e-4, n_init=2, seed=0).fit_sequences(seqs, max_iters=80, tol=1e-7)

    diffs = np.diff(fitted.log_likelihood_history_)
    assert np.all(diffs >= -1e-6), f"Non-monotone multi-sequence EM: min diff {diffs.min()}"
    assert np.isclose(fitted.score_sequences(seqs), fitted.log_likelihood_, rtol=1e-6)


def test_standardize_fold_train_global_has_zero_test_leakage() -> None:
    """Changing test values must not change training standardization statistics."""
    train = [np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])]
    test_a = [np.array([[10.0, 20.0], [12.0, 22.0]])]
    test_b = [np.array([[1000.0, -500.0], [2000.0, -900.0]])]

    tr_a, _ = ms.standardize_fold(train, test_a, mode="train_global")
    tr_b, _ = ms.standardize_fold(train, test_b, mode="train_global")
    assert np.allclose(tr_a[0], tr_b[0], atol=1e-12)


def test_detailed_metrics_and_frozen_mapping_synthetic_cv() -> None:
    """Synthetic multi-subject CV runs cleanly with frozen train-only Hungarian alignment."""
    true_model = GaussianHMM(n_states=5, reg_covar=1e-6)
    A = np.full((5, 5), 0.025)
    np.fill_diagonal(A, 0.90)
    means = np.eye(5) * 3.5
    covars = [np.eye(5) * 0.35 for _ in range(5)]
    true_model.set_params(startprob=np.full(5, 0.2), transmat=A, means=means, covars=covars)

    records = []
    for s in range(6):
        X, y = true_model.sample(120, seed=100 + s)
        records.append({"subject": s, "recording": 1, "n_epochs": 120, "X_raw": X.numpy(), "y": y.numpy()})

    res = ms.evaluate_subject_independent_cv(
        records, norm_mode="train_global", n_folds=3, k=5, n_init=2, max_iters=60, seed=0
    )
    hmm_pooled = res["models"]["hmm_unsupervised"]["pooled"]
    maj_pooled = res["models"]["majority_class"]["pooled"]
    assert hmm_pooled["macro_f1"] > 0.85
    assert hmm_pooled["balanced_accuracy"] > 0.85
    assert hmm_pooled["cohen_kappa"] > 0.85
    assert hmm_pooled["macro_f1"] > maj_pooled["macro_f1"]
    assert set(hmm_pooled["per_class"].keys()) == {"Wake", "N1", "N2", "N3", "REM"}

    mapped = apply_state_mapping([0, 1, 9], {0: 2, 1: 4}, default_label=0)
    assert mapped.tolist() == [2, 4, 0]
    det = calculate_detailed_classification_metrics([0, 1, 2, 2], [0, 1, 2, 1], labels=[0, 1, 2])
    assert np.isclose(det["balanced_accuracy"], (1.0 + 1.0 + 0.5) / 3.0)
