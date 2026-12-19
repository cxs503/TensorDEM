"""Regression tests for the H1 vibrating-bed benchmark diagnostics."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dem_vibrating_bed_v2_diagnostics",
    ROOT / "benchmarks/DEM-VIBRATING-BED-CONVECTION-V2/diagnostics.py",
)
assert SPEC is not None and SPEC.loader is not None
diag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diag)


def test_hex_bed_is_deterministic_and_fits_requested_rows():
    pos, radii = diag.hex_bed(0.033, 0.0004, 28)
    pos2, radii2 = diag.hex_bed(0.033, 0.0004, 28)
    assert len(pos) == 1134
    assert np.array_equal(pos, pos2)
    assert np.array_equal(radii, radii2)
    assert np.all(pos[:, 0] >= radii)
    assert np.all(pos[:, 0] <= 0.033 - radii)
    assert np.all(pos[:, 1] >= radii)
    assert np.all(pos[:, 1] <= 0.020 - radii)


def test_reference_reproduces_yamada_katsuragi_equation_seven():
    ref = diag.literature_reference(
        width=0.033,
        bed_height=0.020,
        diameter=0.0008,
        frequency_hz=50.0,
        gamma=4.0,
    )
    amplitude = 4.0 * 9.81 / (2.0 * math.pi * 50.0) ** 2
    shaking = (2.0 * math.pi * 50.0 * amplitude) ** 2 / (9.81 * 0.0008)
    system_size = math.sqrt(0.0165 * 0.020) / 0.0008
    expected = 3.6e-3 * shaking**0.47 * system_size**0.82 * math.sqrt(9.81 * 0.0008)
    assert math.isclose(ref["v_conv_ref_m_per_s"], expected, rel_tol=1.0e-14)
    assert math.isclose(ref["shaking_parameter_S"], 1.9879216230626673, rel_tol=1.0e-14)


def test_solid_body_rotation_yields_one_ccw_roll():
    width, height = 0.033, 0.026
    x = np.linspace(0.0, width, 67)
    y = np.linspace(0.0, height, 41)
    xx, yy = np.meshgrid(x, y)
    omega = 1.0
    field = {
        "x": x,
        "y": y,
        "u": -omega * (yy - 0.6 * 0.020),
        "v": omega * (xx - 0.5 * width),
    }
    psi, _vorticity = diag.streamfunction(field)
    rolls = diag.detect_rolls(field, psi)
    assert len(rolls) == 1
    assert rolls[0]["direction"] == "CCW"
    assert rolls[0]["circulation_m2_per_s"] > 0.0


def test_sidewall_metric_matches_solid_body_rotation():
    width, height, diameter = 0.033, 0.020, 0.0008
    rng = np.random.default_rng(7)
    pos = np.column_stack(
        [
            rng.uniform(0.0, width, 4000),
            rng.uniform(0.0, 1.3 * height, 4000),
        ]
    )
    omega = 0.2
    vel = np.column_stack(
        [
            -omega * (pos[:, 1] - 0.6 * height),
            omega * (pos[:, 0] - 0.5 * width),
        ]
    )
    profile = diag.sidewall_profile(
        pos,
        vel,
        width=width,
        bed_height=height,
        diameter=diameter,
    )
    # At the right wall v_y = omega*width/2; the left wall has the same
    # magnitude with opposite sign.  The finite wall band slightly reduces it.
    assert 0.85 * omega * width / 2.0 <= profile["v_conv"] <= omega * width / 2.0


def test_stationarity_summary_detects_drift():
    steady = diag.summarize_series(np.linspace(1.0, 1.1, 100), max_cv=0.3, max_half_change=0.2)
    drift = diag.summarize_series(np.linspace(1.0, 3.0, 100), max_cv=0.3, max_half_change=0.2)
    assert steady["stationary"]
    assert not drift["stationary"]


def test_integer_period_displacement_cancels_periodic_vibration():
    period = 0.02
    cycles = np.arange(20, dtype=float)
    drift = np.array([0.003, -0.001])
    periodic = np.column_stack(
        [
            0.0004 * np.sin(2.0 * math.pi * cycles),
            0.0002 * np.cos(2.0 * math.pi * cycles),
        ]
    )
    pos = cycles[:, None, None] * period * drift[None, None, :] + periodic[:, None, :]
    velocity = diag.period_displacement_velocity(pos, period)
    assert velocity.shape == (19, 1, 2)
    assert np.allclose(velocity[:, 0, :], drift[None, :], rtol=0.0, atol=1.0e-15)
