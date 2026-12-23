"""Tests for the direct Kozeny-constant measurement (campaign p9051w2-n05).

Covers:
* the analytic inversion C = phi^3 d^2 / (k_int (1-phi)^2) -- round-trip
  against the K-C forward map and input validation;
* a tiny end-to-end smoke run of the full pipeline (DEM packing -> voxelise
  -> pore-scale D3Q19 Stokes flow -> inverted C) to pin the wiring.

The *accuracy* gate (|C - 180|/180 <= 0.15 at five porosities) is the
benchmark ``DEM-KOZENY-DIRECT-MEASURE`` itself; it is too heavy for the test
suite and is judged from its verdict.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensordem.kozeny_direct import (  # noqa: E402
    KOZENY_CONSTANT_CLASSICAL,
    KozenyDirectConfig,
    kozeny_constant,
    kozeny_constant_from_kc,
    measure_kozeny_constant,
)


# ---------------------------------------------------------------------------
# analytic inversion
# ---------------------------------------------------------------------------


def test_inversion_roundtrip() -> None:
    """C(phi, d, k_KC(phi, d, C0)) == C0 for a grid of (phi, d, C0)."""
    for phi in (0.30, 0.36, 0.40, 0.44, 0.50):
        for d in (1.0e-4, 1.0e-3, 5.0e-3):
            for C0 in (100.0, 180.0, 360.0):
                k = kozeny_constant_from_kc(phi, d, C0)
                C_back = kozeny_constant(phi, d, k)
                assert C_back == pytest.approx(C0, rel=1e-12)


def test_classical_value_is_180() -> None:
    """The yardstick is the classical Kozeny constant C = 180 (k0 = 5)."""
    assert KOZENY_CONSTANT_CLASSICAL == 180.0


def test_inversion_known_value() -> None:
    """K-C at C=180, phi=0.4, d=1 mm inverts back to exactly 180."""
    k = kozeny_constant_from_kc(0.4, 1.0e-3, 180.0)
    assert kozeny_constant(0.4, 1.0e-3, k) == pytest.approx(180.0, rel=1e-12)


def test_inversion_input_validation() -> None:
    with pytest.raises(ValueError):
        kozeny_constant(1.2, 1.0e-3, 1.0e-9)
    with pytest.raises(ValueError):
        kozeny_constant(0.4, -1.0e-3, 1.0e-9)
    with pytest.raises(ValueError):
        kozeny_constant(0.4, 1.0e-3, 0.0)
    with pytest.raises(ValueError):
        kozeny_constant_from_kc(0.0, 1.0e-3, 180.0)
    with pytest.raises(ValueError):
        kozeny_constant_from_kc(0.4, 1.0e-3, 0.0)


def test_kc_forward_monotonic_in_phi() -> None:
    """K-C permeability increases with porosity (sanity of the yardstick)."""
    ks = [kozeny_constant_from_kc(phi, 1.0e-3, 180.0) for phi in (0.32, 0.40, 0.48)]
    assert ks[0] < ks[1] < ks[2]


# ---------------------------------------------------------------------------
# end-to-end smoke (tiny packing, coarse lattice, few steps)
# ---------------------------------------------------------------------------


def test_pipeline_smoke_tiny_packing() -> None:
    """Full pipeline runs and inverts to a positive, finite C.

    Deliberately tiny (10 particles, 6 cells/d, 400 steps): this pins the
    wiring (packing -> voxelise -> LBM -> inversion), not the accuracy.  The
    accuracy gate lives in the benchmark DEM-KOZENY-DIRECT-MEASURE.
    """
    cfg = KozenyDirectConfig(
        n_particles=10, d_lat=6, max_steps=400, seed=11
    )
    r = measure_kozeny_constant(0.45, cfg)
    assert r["C_measured"] > 0.0
    assert r["k_int_m2"] > 0.0
    assert r["L_lat"] >= 4
    # lattice porosity must track the target porosity (voxelisation sanity)
    assert abs(r["porosity_lattice"] - 0.45) < 0.10
    # the inverted C must be consistent with the measured k by construction
    from tensordem.kozeny_direct import kozeny_constant as inv

    assert r["C_measured"] == pytest.approx(
        inv(r["porosity"], r["d_phys_m"], r["k_int_m2"]), rel=1e-12
    )


def test_config_defaults() -> None:
    cfg = KozenyDirectConfig()
    assert cfg.C_classical == KOZENY_CONSTANT_CLASSICAL
    assert cfg.blending == "simple"
    assert cfg.tau0 == 0.8
