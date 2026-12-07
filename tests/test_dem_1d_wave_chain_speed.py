"""Regression test for the DEM-1D-WAVE-CHAIN-SPEED benchmark fix.

The 1-D linear-spring chain benchmark measures the long-wavelength sound speed
``c = d sqrt(k_n/m)`` of a chain of ``N`` identical spheres as the *crest arrival
time* at the far end of a velocity impulse.  Round 1 (m30631) failed on both
quantities:

* the *displacement* crest carried a ``1/omega`` weighting that biased the
  measured speed ~5.6% below ``c`` even at ``N = 128``;
* the *infinite-chain* plane-wave prediction (sum over the full Brillouin zone)
  located a spurious crest at ~7.6% of the true arrival time -- the correct
  reference for a finite free-free chain is the discrete normal-mode expansion.

This test locks in the corrected measurement (far-end *velocity* global crest)
and the corrected prediction (finite-chain normal modes):

* ``ratio = predicted / measured`` must be ~1.0 (the prediction is built from the
  exact chain dispersion and must reproduce the solver's crest);
* the measured speed at ``N = 128`` must be within the 5% tolerance of ``c``;
* the speed must converge monotonically toward ``c`` as ``N`` grows (the
  finite-size correction ``c (1 - 1/N)`` shrinks with ``N``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.chain_waves import (
    crest_arrival_time,
    far_end_velocity,
    gaussian_velocity_profile,
    long_wavelength_speed,
    particle_mass,
    recommended_dt_1d,
    run_chain_1d,
)

RADIUS = 0.001
DENSITY = 2500.0
K_N = 100000.0
PACKET_WIDTH = 3.0
RUN_FRAC = 1.6
N_SIZES = [16, 32, 64, 128]


def _run_one(n: int) -> tuple[float, float, float]:
    """Run the chain at size ``n``; return (measured speed, predicted/measured ratio, rel error)."""
    mass = particle_mass(RADIUS, DENSITY)
    d = 2.0 * RADIUS
    c_ref = long_wavelength_speed(K_N, mass, d)
    dt = recommended_dt_1d(K_N, mass)
    travel = (n - 1) * d / c_ref
    t_end = RUN_FRAC * travel
    v0 = gaussian_velocity_profile(n, centre=0.0, width=PACKET_WIDTH, amplitude=1.0)
    sim = run_chain_1d(n, radius=RADIUS, density=DENSITY, k_n=K_N,
                       v0=v0, dt=dt, t_end=t_end)
    t_arr = crest_arrival_time(sim["time"], sim["v_far"])
    c_meas = (n - 1) * d / t_arr
    t_pred_grid = np.linspace(0.0, t_end, 20000, dtype=np.float64)
    v_pred = far_end_velocity(t_pred_grid, n=n, radius=RADIUS, density=DENSITY,
                              k_n=K_N, v0=v0)
    t_pred = crest_arrival_time(t_pred_grid, v_pred)
    ratio = t_pred / t_arr
    return c_meas, ratio, abs(c_meas - c_ref) / abs(c_ref)


def test_finite_chain_prediction_reproduces_the_solver_crest():
    """The normal-mode prediction (exact dispersion) must match the solver's crest."""
    for n in N_SIZES:
        _, ratio, _ = _run_one(n)
        assert ratio == pytest.approx(1.0, rel=5e-3), (
            f"predicted/measured arrival ratio {ratio:.4f} at N={n} must be ~1.0")


def test_long_wavelength_speed_within_tolerance_at_n128():
    """Headline (N=128): measured crest speed within 5% of c = d sqrt(k_n/m)."""
    c_meas, _, rel_err = _run_one(128)
    mass = particle_mass(RADIUS, DENSITY)
    d = 2.0 * RADIUS
    c_ref = long_wavelength_speed(K_N, mass, d)
    assert rel_err <= 0.05, (
        f"measured speed {c_meas:.3f} m/s vs c_ref {c_ref:.3f} m/s "
        f"(rel_err {rel_err*100:.2f}%) must be within 5%")


def test_speed_converges_monotonically_toward_c():
    """The finite-size correction c (1-1/N) shrinks: speed must increase with N."""
    speeds = [_run_one(n)[0] for n in N_SIZES]
    assert all(b > a for a, b in zip(speeds, speeds[1:])), (
        f"crest speed must converge monotonically toward c, got {speeds}")
    # The largest-N value must be the closest to c.
    mass = particle_mass(RADIUS, DENSITY)
    d = 2.0 * RADIUS
    c_ref = long_wavelength_speed(K_N, mass, d)
    errs = [abs(s - c_ref) / c_ref for s in speeds]
    assert errs[-1] == min(errs)


def test_finite_size_correction_matches_c_times_one_minus_one_over_n():
    """The measured crest speed is c (1 - 1/(2N)) to leading order (m=1 half-period)."""
    # For a smooth packet the crest sits at t ~ pi/omega_1 = N d / c, so
    # c_meas ~ c (N-1)/N.  Check the N=128 value against this leading term.
    c_meas, _, _ = _run_one(128)
    mass = particle_mass(RADIUS, DENSITY)
    d = 2.0 * RADIUS
    c_ref = long_wavelength_speed(K_N, mass, d)
    leading = c_ref * (128 - 1) / 128
    assert c_meas == pytest.approx(leading, rel=2e-2), (
        f"c_meas {c_meas:.3f} should sit near c (1-1/N) = {leading:.3f}")
