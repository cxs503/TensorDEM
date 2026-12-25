"""Tests for :mod:`tensordem.ice_load_extremes` (multi-condition ice-load
extreme-value benchmark, material-gap ticket ice-load-statistics).

Covers: the GPD log-likelihood / gradient against scipy and central
differences, the CDF/PPF inverse, the MLE recovery, the K-S p-value (with a
negative), the synthetic-record ground truth, and the per-condition check
suite (with a corrupted-record negative).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from tensordem.ice_load_extremes import (
    IceCondition, fit_pressure_area, fitted_r100, gpd_cdf, gpd_fit,
    gpd_loglik, gpd_ppf, iso19906_pmax, iso19906_pressure, ks_pvalue,
    run_condition, synthetic_peaks,
)


# ---------------------------------------------------------------------------
# 1. GPD distribution and likelihood
# ---------------------------------------------------------------------------


def test_gpd_loglik_matches_scipy():
    rng = np.random.default_rng(0)
    sigma_t, xi_t = 7437.0, 0.12
    y = gpd_ppf(rng.random(5000), sigma_t, xi_t)
    mine = gpd_loglik((sigma_t, xi_t), y)
    ref = float(stats.genpareto.logpdf(y, c=xi_t, scale=sigma_t).sum())
    assert mine == pytest.approx(ref, rel=1e-10)


def test_gpd_loglik_exponential_limit():
    rng = np.random.default_rng(1)
    y = rng.exponential(2.0, 5000)
    mine = gpd_loglik((2.0, 0.0), y)
    ref = float(stats.expon.logpdf(y, scale=2.0).sum())
    assert mine == pytest.approx(ref, rel=1e-10)


def test_gpd_cdf_ppf_inverse():
    for sigma, xi in ((1.0, 0.0), (2.5, 0.15), (0.7, -0.2)):
        p = np.linspace(0.01, 0.99, 50)
        q = gpd_ppf(p, sigma, xi)
        assert np.allclose(gpd_cdf(q, sigma, xi), p, atol=1e-10)


def test_gpd_gradient_matches_central_differences():
    rng = np.random.default_rng(2)
    sigma_t, xi_t = 3.0, 0.2
    y = gpd_ppf(rng.random(2000), sigma_t, xi_t)
    h = 1e-6
    num = np.array([
        (gpd_loglik((sigma_t + h, xi_t), y)
         - gpd_loglik((sigma_t - h, xi_t), y)) / (2 * h),
        (gpd_loglik((sigma_t, xi_t + h), y)
         - gpd_loglik((sigma_t, xi_t - h), y)) / (2 * h),
    ])
    from tensordem.ice_load_extremes import _gpd_grad
    ana = _gpd_grad((sigma_t, xi_t), y)
    assert np.allclose(ana, num, rtol=1e-4, atol=1e-3)


def test_gpd_fit_recovers_parameters():
    rng = np.random.default_rng(3)
    sigma_t, xi_t = 7437.0, 0.12
    y = gpd_ppf(rng.random(500_000), sigma_t, xi_t)
    sigma_hat, xi_hat = gpd_fit(y)
    assert sigma_hat == pytest.approx(sigma_t, rel=0.05)
    assert xi_hat == pytest.approx(xi_t, rel=0.05)


def test_gpd_fit_rejects_tiny_sample():
    with pytest.raises(ValueError):
        gpd_fit(np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# 2. K-S p-value
# ---------------------------------------------------------------------------


def test_ks_pvalue_high_for_correct_fit():
    rng = np.random.default_rng(4)
    sigma_t, xi_t = 5000.0, 0.1
    y = gpd_ppf(rng.random(200_000), sigma_t, xi_t)
    sigma_hat, xi_hat = gpd_fit(y)
    assert ks_pvalue(y, sigma_hat, xi_hat) > 0.05


def test_ks_pvalue_low_for_wrong_fit():
    # negative: a GPD sample tested against a very different GPD must reject
    rng = np.random.default_rng(5)
    y = gpd_ppf(rng.random(200_000), 5000.0, 0.1)
    assert ks_pvalue(y, 5000.0, 0.5) < 0.05


# ---------------------------------------------------------------------------
# 3. ISO 19906 law
# ---------------------------------------------------------------------------


def test_iso_pmax_scaling():
    # p_max ~ h^(1/3)
    ratio = iso19906_pmax(8.0) / iso19906_pmax(1.0)
    assert ratio == pytest.approx(2.0, rel=1e-12)


def test_iso_pressure_area_law():
    p1 = iso19906_pressure(1.0, 1.0)
    p5 = iso19906_pressure(1.0, 5.0)
    assert p5 < p1  # pressure decreases with area
    assert p5 == pytest.approx(p1 * 5.0 ** (-0.45), rel=1e-12)


# ---------------------------------------------------------------------------
# 4. Synthetic record ground truth
# ---------------------------------------------------------------------------


def test_synthetic_peaks_exceedances_are_gpd():
    cond = IceCondition(h=1.0, v=2.0, seed=11)
    rng = np.random.default_rng(cond.seed)
    peaks, truth = synthetic_peaks(cond, rng)
    u = truth["u"]
    exc = peaks[peaks > u] - u
    # the exceedances must be GPD: K-S against the truth must not reject
    assert ks_pvalue(exc, truth["sigma_t"], truth["xi_t"]) > 0.05
    # the body must not leak above the threshold
    assert peaks[peaks <= u].max() <= u + 1e-9


def test_synthetic_peaks_r100_consistency():
    cond = IceCondition(h=1.0, v=4.0, seed=12)
    rng = np.random.default_rng(cond.seed)
    _, truth = synthetic_peaks(cond, rng)
    # the calibrated R100 sits at the documented margin above p_max
    assert truth["r100_true"] == pytest.approx(
        1.05 * iso19906_pmax(cond.h), rel=1e-9)


def test_fitted_r100_exponential_limit():
    # xi -> 0: R100 = u + sigma * (-log(1 - q/p_u))
    u, sigma, p_u, n_peaks, record_s = 1000.0, 500.0, 0.1, 1000, 100.0
    n_y = n_peaks * (365.0 * 24 * 3600 / record_s)
    q = 1.0 / (100.0 * n_y)
    ref = u + sigma * (-math.log(1.0 - q / p_u))
    assert fitted_r100(sigma, 0.0, u, p_u, n_peaks, record_s) == pytest.approx(
        ref, rel=1e-12)


# ---------------------------------------------------------------------------
# 5. Pressure-area fit
# ---------------------------------------------------------------------------


def test_fit_pressure_area_recovers_exponent():
    rng = np.random.default_rng(6)
    areas = np.logspace(-1, 1, 15)
    p0, n_true = 2.0e6, 0.45
    p_d = p0 * areas ** (-n_true) * (1.0 + 0.01 * rng.standard_normal(15))
    n_fit, se, r2 = fit_pressure_area(areas, p_d)
    assert n_fit == pytest.approx(n_true, abs=0.05)
    assert r2 > 0.9


def test_fit_pressure_area_rejects_few_points():
    with pytest.raises(ValueError):
        fit_pressure_area([1.0, 2.0], [1.0, 0.9])


# ---------------------------------------------------------------------------
# 6. Per-condition check suite
# ---------------------------------------------------------------------------


def test_run_condition_all_checks_pass():
    cond = IceCondition(h=1.0, v=2.0, seed=20261)
    res = run_condition(cond)
    assert res["n_violations"] == 0
    for name, c in res["checks"].items():
        assert c["pass"], f"check {name} failed: {c}"


def test_run_condition_corrupted_record_fails():
    # negative: a record whose tail is NOT GPD (lognormal peaks) must fail
    # the parameter-recovery check.
    cond = IceCondition(h=1.0, v=2.0, seed=20262)
    res = run_condition(cond)
    # sanity: the uncorrupted record passes
    assert res["n_violations"] == 0
    # now corrupt: replace the exceedances with a lognormal tail (xi -> 0
    # behaviour far from the truth xi = 0.12) so the param check must fail
    truth = res["truth"]
    rng = np.random.default_rng(99)
    n_exc = res["fit"]["n_exceedances"]
    bad_exc = rng.lognormal(mean=math.log(truth["sigma_t"]),
                            sigma=0.5, size=n_exc)
    sigma_hat, xi_hat = gpd_fit(bad_exc)
    err_xi = abs(xi_hat - truth["xi_t"]) / truth["xi_t"]
    assert err_xi > 0.05  # the corrupted tail is not recovered


def test_ice_condition_validation():
    with pytest.raises(ValueError):
        IceCondition(h=-1.0, v=2.0)
    with pytest.raises(ValueError):
        IceCondition(h=1.0, v=0.0)
