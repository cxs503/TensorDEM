"""Tests for adhesive contact domain atlas.

Verifies:
1. Tabor parameter calculation.
2. JKR/DMT/Maugis analytical pull-off forces.
3. DEM pull-off experiment accuracy.
4. Applicability domain classification.
"""
import math
import pytest
import numpy as np

from tensordem.adhesive_contact_domain import (
    reduced_modulus,
    reduced_radius,
    hertz_prefactor,
    tabor_parameter,
    jkr_pull_off_force,
    dmt_pull_off_force,
    maugis_pull_off_force,
    classify_regime,
    run_pull_off_experiment,
    generate_atlas,
)

# Reference parameters
R_PARTICLE = 1.0e-3      # m
E_PARTICLE = 1.1e6       # Pa
NU = 0.3
Z0 = 0.165e-9            # m

@pytest.fixture
def params():
    r_star = reduced_radius(R_PARTICLE, R_PARTICLE)
    e_star = reduced_modulus(E_PARTICLE, NU, E_PARTICLE, NU)
    return r_star, e_star

def test_reduced_parameters(params):
    r_star, e_star = params
    assert r_star == pytest.approx(R_PARTICLE / 2.0, rel=1e-15)
    assert e_star == pytest.approx(E_PARTICLE / (2.0 * (1.0 - NU**2)), rel=1e-15)

def test_tabor_parameter(params):
    r_star, e_star = params
    w = 0.01  # J/m^2
    mu_t = tabor_parameter(r_star, w, e_star, Z0)
    k = hertz_prefactor(e_star)
    expected = (r_star * w**2 / (k**2 * Z0**3)) ** (1.0/3.0)
    assert mu_t == pytest.approx(expected, rel=1e-10)

def test_jkr_pull_off_force(params):
    r_star, _e_star = params
    w = 0.01
    f_jkr = jkr_pull_off_force(r_star, w)
    expected = -1.5 * math.pi * w * r_star
    assert f_jkr == pytest.approx(expected, rel=1e-15)

def test_dmt_pull_off_force(params):
    r_star, _e_star = params
    w = 0.01
    f_dmt = dmt_pull_off_force(r_star, w)
    expected = -2.0 * math.pi * w * r_star
    assert f_dmt == pytest.approx(expected, rel=1e-15)

def test_maugis_pull_off_force(params):
    r_star, e_star = params
    w = 0.01
    mu_t = tabor_parameter(r_star, w, e_star, Z0)
    f_maugis = maugis_pull_off_force(r_star, w, e_star, Z0, mu_t)
    # Maugis should be between JKR and DMT
    f_jkr = jkr_pull_off_force(r_star, w)
    f_dmt = dmt_pull_off_force(r_star, w)
    assert f_dmt <= f_maugis <= f_jkr or f_jkr <= f_maugis <= f_dmt

def test_classify_regime():
    assert classify_regime(0.01) == 'DMT'
    assert classify_regime(0.1) == 'MAUGIS_TRANSITION'  # Boundary
    assert classify_regime(1.0) == 'MAUGIS_TRANSITION'
    assert classify_regime(5.0) == 'MAUGIS_TRANSITION'  # Boundary
    assert classify_regime(10.0) == 'JKR'

def test_pull_off_experiment(params):
    r_star, e_star = params
    w = 0.01
    result = run_pull_off_experiment(r_star, w, e_star, Z0)
    
    # DEM JKR should match analytical JKR very closely
    assert result.error_jkr < 1e-6, f"JKR error too large: {result.error_jkr}"
    
    # DEM JKR should deviate from DMT in JKR regime
    if result.regime == 'JKR':
        assert result.error_dmt > 0.1, f"DMT error too small in JKR regime: {result.error_dmt}"

def test_atlas_generation():
    results = generate_atlas(n_points=10)
    assert len(results) == 10
    
    # Check that mu_t increases
    mu_ts = [r.mu_t for r in results]
    assert all(mu_ts[i] <= mu_ts[i+1] for i in range(len(mu_ts)-1))
    
    # Check that regimes are classified correctly
    for r in results:
        assert r.regime in ['JKR', 'DMT', 'MAUGIS_TRANSITION']
