import numpy as np
import pytest

from erc import erc_weights, risk_contributions


def random_cov(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    vols = rng.uniform(0.05, 0.6, size=n)
    C = A @ A.T + 0.5 * np.eye(n)            # symmetric positive definite
    d = np.sqrt(np.diag(C))
    corr = C / np.outer(d, d)
    return corr * np.outer(vols, vols)


@pytest.mark.parametrize("seed", range(10))
def test_risk_contributions_are_equal(seed):
    cov = random_cov(5, seed)
    w = erc_weights(cov)
    rc = risk_contributions(w, cov)
    assert np.isclose(w.sum(), 1.0)
    assert (w > 0).all()
    np.testing.assert_allclose(rc, rc.mean(), rtol=1e-8)


def test_rc_sums_to_portfolio_variance():
    cov = random_cov(4, 0)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(risk_contributions(w, cov).sum(), w @ cov @ w)


def test_uncorrelated_assets_get_inverse_vol_weights():
    vols = np.array([0.1, 0.2, 0.4])
    w = erc_weights(np.diag(vols ** 2))
    expected = (1 / vols) / (1 / vols).sum()
    np.testing.assert_allclose(w, expected, rtol=1e-10)


def test_identical_assets_get_equal_weights():
    cov = np.full((4, 4), 0.02) + np.eye(4) * 0.02
    np.testing.assert_allclose(erc_weights(cov), 0.25, rtol=1e-10)


def test_scale_invariant():
    cov = random_cov(5, 3)
    np.testing.assert_allclose(erc_weights(cov), erc_weights(cov * 252), rtol=1e-8)


def test_risk_budget():
    cov = random_cov(3, 1)
    b = np.array([0.5, 0.3, 0.2])
    w = erc_weights(cov, budget=b)
    rc = risk_contributions(w, cov)
    np.testing.assert_allclose(rc / rc.sum(), b, rtol=1e-8)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        erc_weights(np.array([[1.0, 0.5], [0.4, 1.0]]))   # not symmetric
    with pytest.raises(ValueError):
        erc_weights(np.array([[0.0, 0.0], [0.0, 1.0]]))   # zero variance
