"""Core correctness tests for the log-space Gaussian HMM."""

import itertools

import numpy as np
import pytest
import torch

from hmm_engine import GaussianHMM


def _sticky_two_state_truth() -> GaussianHMM:
    """Ground-truth 2-state, 2-D HMM with sticky transitions (A_ii = 0.95)."""
    return GaussianHMM(n_states=2).set_params(
        startprob=[0.5, 0.5],
        transmat=[[0.95, 0.05], [0.05, 0.95]],
        means=[[-2.0, -1.0], [2.0, 1.5]],
        covars=[[[1.0, 0.3], [0.3, 1.0]], [[1.5, -0.4], [-0.4, 0.8]]],
    )


def _three_state_truth() -> GaussianHMM:
    """Overlapping 3-state HMM: a harder, slower-converging EM problem."""
    return GaussianHMM(n_states=3).set_params(
        startprob=[1 / 3, 1 / 3, 1 / 3],
        transmat=[[0.90, 0.07, 0.03], [0.05, 0.90, 0.05], [0.03, 0.07, 0.90]],
        means=[[-1.0, 0.0], [0.0, 1.0], [1.0, -0.5]],
        covars=[
            [[1.0, 0.2], [0.2, 1.0]],
            [[0.8, -0.3], [-0.3, 1.2]],
            [[1.2, 0.0], [0.0, 0.7]],
        ],
    )


def test_monotonic_log_likelihood():
    """Baum-Welch must never decrease the log-likelihood: LL_i >= LL_{i-1} - 1e-5."""
    for truth, k in ((_sticky_two_state_truth(), 2), (_three_state_truth(), 3)):
        X, _ = truth.sample(1200, seed=3)
        model = GaussianHMM(n_states=k, init="kmeans", seed=1)
        model.fit(X, max_iters=40, tol=0.0)  # tol=0 -> run all 40 iterations
        ll = np.asarray(model.log_likelihood_history_)
        assert len(ll) == 41
        diffs = np.diff(ll)
        assert np.all(diffs >= -1e-5), f"LL decreased: min step {diffs.min():.3e}"
        assert ll[-1] > ll[0]


def test_synthetic_recovery():
    """EM recovers the transition matrix and the emission means of a sticky 2-state HMM."""
    truth = _sticky_two_state_truth()
    X, _ = truth.sample(3000, seed=7)

    model = GaussianHMM(n_states=2, init="kmeans", n_init=2, seed=0)
    model.fit(X, max_iters=200, tol=1e-8)

    # Resolve label switching by sorting states on the first mean coordinate.
    order = torch.argsort(model.means_[:, 0])
    means = model.means_[order].numpy()
    A = model.transmat_[order][:, order].numpy()

    np.testing.assert_allclose(means, truth.means_.numpy(), atol=0.2)
    np.testing.assert_allclose(A, truth.transmat_.numpy(), atol=0.03)
    # The fitted model should be at least as good as the generating model.
    assert model.score(X) >= truth.score(X) - 1e-6


def test_causality():
    """Filtered posteriors at t ignore x_{t+1}; smoothed posteriors do not."""
    truth = _sticky_two_state_truth()
    X, _ = truth.sample(300, seed=11)
    model = GaussianHMM(n_states=2, init="kmeans", seed=0).fit(X, max_iters=100, tol=1e-8)

    t = 150
    mu0, mu1 = model.means_[0], model.means_[1]
    # Make x_t genuinely ambiguous (midpoint of the two regimes) so that the posterior at t
    # is not saturated, then compare two futures: x_{t+1} looks like regime 0 vs regime 1.
    X_a = X.clone()
    X_a[t] = 0.5 * (mu0 + mu1)
    X_a[t + 1] = mu0
    X_b = X_a.clone()
    X_b[t + 1] = mu1

    causal_a = model.predict_proba(X_a, causal=True)
    causal_b = model.predict_proba(X_b, causal=True)
    smooth_a = model.predict_proba(X_a, causal=False)
    smooth_b = model.predict_proba(X_b, causal=False)

    # Strictly no look-ahead: every filtered row up to and including t is unchanged.
    assert (causal_a[: t + 1] - causal_b[: t + 1]).abs().max().item() < 1e-12
    # Row t+1 itself must react to its own observation.
    assert (causal_a[t + 1] - causal_b[t + 1]).abs().max().item() > 1e-3
    # Smoothing uses the future: the posterior at t moves when x_{t+1} changes.
    assert (smooth_a[t] - smooth_b[t]).abs().max().item() > 1e-3


def test_posteriors_are_distributions():
    truth = _sticky_two_state_truth()
    X, _ = truth.sample(400, seed=5)
    for causal in (True, False):
        P = truth.predict_proba(X, causal=causal)
        assert P.dtype == torch.float64
        assert torch.all(P >= 0)
        assert (P.sum(dim=1) - 1.0).abs().max().item() < 1e-10
    # At the final time step filtering and smoothing coincide.
    Pc = truth.predict_proba(X, causal=True)
    Ps = truth.predict_proba(X, causal=False)
    assert (Pc[-1] - Ps[-1]).abs().max().item() < 1e-9


def test_forward_matches_brute_force_and_viterbi_is_optimal():
    """Check the log-space recursions against exhaustive enumeration on a short sequence."""
    truth = _sticky_two_state_truth()
    X, _ = truth.sample(8, seed=2)
    log_b = truth._log_emission(X)
    T, K = log_b.shape

    scores = []
    paths = list(itertools.product(range(K), repeat=T))
    for path in paths:
        lp = truth.log_startprob_[path[0]] + log_b[0, path[0]]
        for t in range(1, T):
            lp = lp + truth.log_transmat_[path[t - 1], path[t]] + log_b[t, path[t]]
        scores.append(lp)
    scores = torch.stack(scores)

    assert abs(float(torch.logsumexp(scores, dim=0)) - truth.score(X)) < 1e-10
    assert tuple(truth.decode_viterbi(X).tolist()) == paths[int(scores.argmax())]


def test_covariances_stay_positive_definite_on_degenerate_data():
    """Collinear features must not break the Cholesky thanks to reg_covar."""
    g = torch.Generator().manual_seed(0)
    a = torch.randn(400, 1, generator=g, dtype=torch.float64)
    X = torch.cat([a, 2.0 * a, a + 1e-9], dim=1)  # rank-1 data in 3-D
    model = GaussianHMM(n_states=2, reg_covar=1e-4).fit(X, max_iters=20, tol=1e-8)
    eig = torch.linalg.eigvalsh(model.covars_)
    assert torch.all(eig > 0)
    assert np.isfinite(model.log_likelihood_)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        GaussianHMM(n_states=0)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).fit(torch.tensor([[float("nan"), 0.0], [0.0, 1.0], [1.0, 2.0]]))
    with pytest.raises(RuntimeError):
        GaussianHMM(n_states=2).predict_proba(torch.zeros(5, 2))


def test_set_params_rejects_negative_and_nonfinite():
    valid_pi = [0.5, 0.5]
    valid_A = [[0.9, 0.1], [0.1, 0.9]]
    valid_mu = [[-1.0, 0.0], [1.0, 0.0]]
    valid_cov = [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]

    # Negative startprob / transmat
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params([-0.1, 1.1], valid_A, valid_mu, valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, [[-0.1, 1.1], [0.2, 0.8]], valid_mu, valid_cov)

    # Non-finite values in each parameter tensor
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params([float("nan"), 0.5], valid_A, valid_mu, valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, [[float("inf"), 0.0], [0.1, 0.9]], valid_mu, valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, valid_A, [[float("nan"), 0.0], [1.0, 0.0]], valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(
            valid_pi, valid_A, valid_mu, [[[float("inf"), 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]
        )

    # Bad probability sums & zero features
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params([0.4, 0.4], valid_A, valid_mu, valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, [[0.5, 0.4], [0.1, 0.9]], valid_mu, valid_cov)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, valid_A, np.empty((2, 0)), np.empty((2, 0, 0)))


def test_empty_inputs_and_device_preservation():
    model = _sticky_two_state_truth()
    empty_t = torch.empty((0, 2), dtype=torch.float64)
    empty_d = torch.empty((5, 0), dtype=torch.float64)

    for bad_x in (empty_t, empty_d):
        with pytest.raises(ValueError):
            GaussianHMM(n_states=2).fit(bad_x)
        with pytest.raises(ValueError):
            model.score(bad_x)
        with pytest.raises(ValueError):
            model.predict_proba(bad_x)
        with pytest.raises(ValueError):
            model.decode_viterbi(bad_x)

    with pytest.raises(ValueError):
        model.sample(0)
    with pytest.raises(ValueError):
        model.sample(-5)

    X, _ = model.sample(20, seed=1)
    path = model.decode_viterbi(X)
    assert path.device == model.device
    assert path.shape == (20,)


def test_fit_and_sample_seed_reproducibility():
    truth = _sticky_two_state_truth()
    X1, z1 = truth.sample(300, seed=99)
    X2, z2 = truth.sample(300, seed=99)
    assert torch.equal(X1, X2)
    assert torch.equal(z1, z2)

    m1 = GaussianHMM(n_states=2, init="kmeans", n_init=2, seed=42).fit(X1, max_iters=50, tol=1e-7)
    m2 = GaussianHMM(n_states=2, init="kmeans", n_init=2, seed=42).fit(X1, max_iters=50, tol=1e-7)
    assert m1.log_likelihood_ == m2.log_likelihood_
    assert torch.equal(m1.means_, m2.means_)
    assert torch.equal(m1.covars_, m2.covars_)
    assert torch.equal(m1.log_transmat_, m2.log_transmat_)
    assert torch.equal(m1.log_startprob_, m2.log_startprob_)


def test_m_step_rare_state_transition_not_distorted_by_floor():
    """Expected transition counts must be normalised before applying transition_floor."""
    model = GaussianHMM(n_states=2, transition_floor=1e-12)
    X = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
    # State 0 has tiny total expected count N_0 ~ 1e-10, with 99.9% self-transition and 0.1% switch.
    log_gamma = torch.log(torch.tensor([[1e-10, 1.0 - 1e-10], [1e-10, 1.0 - 1e-10], [1e-10, 1.0 - 1e-10]], dtype=torch.float64))
    log_xi_sum = torch.log(torch.tensor([[9.99e-11, 1.0e-13], [1e-10, 2.0]], dtype=torch.float64))
    model.n_features_ = 2
    model._m_step(X, log_gamma, log_xi_sum)
    # Row 0 should preserve the 0.999 / 0.001 ratio rather than distorting it via count-space clamping.
    np.testing.assert_allclose(model.transmat_[0].numpy(), [0.999, 0.001], atol=1e-6)


def test_set_params_rejects_non_psd_and_preserves_exact_covars():
    valid_pi = [0.5, 0.5]
    valid_A = [[0.9, 0.1], [0.1, 0.9]]
    valid_mu = [[-1.0, 0.0], [1.0, 0.0]]
    non_psd = [[[-5.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]
    asymmetric = [[[1.0, 0.5], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]

    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, valid_A, valid_mu, non_psd)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).set_params(valid_pi, valid_A, valid_mu, asymmetric)

    exact_cov = [[[1.0, 0.25], [0.25, 2.0]], [[0.5, -0.1], [-0.1, 1.5]]]
    model = GaussianHMM(n_states=2, reg_covar=1e-2).set_params(valid_pi, valid_A, valid_mu, exact_cov)
    np.testing.assert_allclose(model.covars_.numpy(), exact_cov, atol=1e-14)


def test_quantile_init_k1_t1_and_unseeded_sample():
    truth = _sticky_two_state_truth()
    X, _ = truth.sample(300, seed=5)

    # Quantile init works (PC1 and explicit feature) and does not run redundant restarts
    mq = GaussianHMM(n_states=2, init="quantile", n_init=3).fit(X, max_iters=30)
    assert len(mq.all_run_log_likelihoods_) == 1
    assert np.isfinite(mq.log_likelihood_)

    mq_f = GaussianHMM(n_states=2, init="quantile", init_feature=1).fit(X, max_iters=30)
    assert np.isfinite(mq_f.log_likelihood_)

    # K=1 recovers sample mean
    m1 = GaussianHMM(n_states=1, reg_covar=1e-9).fit(X, max_iters=10)
    np.testing.assert_allclose(m1.means_[0].numpy(), X.mean(dim=0).numpy(), atol=1e-8)

    # T=1 single-step inference and Viterbi
    p1 = truth.predict_proba(X[:1], causal=True)
    assert p1.shape == (1, 2)
    assert truth.decode_viterbi(X[:1]).shape == (1,)

    # Refitting on a different feature dimension succeeds
    m1.fit(X[:, :1], max_iters=10)
    assert m1.n_features_ == 1

    # Unseeded sample draws should not be hardcoded to seed=0
    s1, _ = truth.sample(50, seed=None)
    s2, _ = truth.sample(50, seed=None)
    assert not torch.equal(s1, s2)

    # Non-finite reg_covar rejected
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2, reg_covar=float("nan"))
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2, reg_covar=float("inf"))
