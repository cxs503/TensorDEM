"""Regression tests for the m30613 pre-consolidation phase (direct-shear cell).

Context
-------
``BENCH-DEM-DIRECT-SHEAR-CALIB-INVERSE`` (m30559, R2) failed the inverse
calibration: no ``mu_p`` on the ladder reproduces the registered target
``mu_macro = 0.50`` at 4000 Pa for *both* seeds with G1..G4 satisfied.  The
measured macroscopic friction was seed-sensitive (0.489 vs 0.352 for the same
``mu_p = 0.5`` on the two benchmark seeds) and the gravity-settled bed
(packing ~0.51) is *contractive* under shear, so the bulk friction is not
mobilised and the platen-interface measurement dominates.

The m30613 fix adds an optional **pre-consolidation** phase to the device: the
bed is pressed once to a higher normal stress (``pre_consol_stress``, e.g. 2x
the test stress) before the test consolidation -- the standard pre-compaction
step of physical direct-shear practice.  Two actuator modes are provided:
``"servo"`` (load-controlled, the historical m30613 candidate) and ``"fixed"``
(constant-rate press, deterministic -- no servo feedback, so the compaction
is bit-reproducible across environments).

Each test below fails on the pre-m30613 device (``pre_consol_stress`` /
``pre_consol_mode`` are not ``ShearCellCase`` fields) and passes on the fixed
device.
"""

from __future__ import annotations

import pytest

from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

# Small, fast geometry (same material as the benchmark, ~1/8 the particles).
GEOM = dict(box_width=0.030, box_depth=0.024, fill_height=0.030)


def _case(pre_consol, mode="fixed", **over):
    return ShearCellCase(
        mu=0.5,
        mu_rolling=0.05,
        seed=6107,
        consol_time=0.01,
        settle_max_time=0.02,
        settle_time=0.005,
        shear_strain_target=0.2,
        shear_strain_max=0.6,
        normal_stress=4000.0,
        stationarity_tol=0.15,
        stationarity_stop=True,
        stationarity_check_every=200,
        tangential_damping_match_normal=True,
        wall_spin_friction=True,
        sample_mode="block",
        pre_consol_stress=pre_consol,
        pre_consol_mode=mode,
        **GEOM,
        **over,
    )


def test_pre_consolidation_is_a_valid_device_field():
    """``pre_consol_stress`` / ``pre_consol_mode`` are ``ShearCellCase`` fields.

    Fails on the pre-m30613 device (the fields do not exist).
    """
    c = _case(pre_consol=8000.0)
    assert c.pre_consol_stress == 8000.0
    assert c.pre_consol_time >= 0.0
    assert c.pre_consol_mode in ("servo", "fixed")
    assert c.pre_consol_rate > 0.0


def test_fixed_rate_pre_consolidation_is_deterministic():
    """The fixed-rate press is bit-reproducible (same seed -> same mu_macro).

    The servo mode is a feedback loop whose final bed state is not
    reproducible across environments (measured 0.500 vs 0.397 for the same
    seed on the benchmark device); the fixed-rate mode presses the platen at
    a constant ``pre_consol_rate`` for ``pre_consol_time`` with no feedback,
    so two runs with the same seed must give the same ``mu_macro``.
    """
    c = _case(pre_consol=8000.0, mode="fixed")
    bed = prepare_bed(c)
    out1 = simulate_shear_cell(c, bed=bed)
    out2 = simulate_shear_cell(c, bed=bed)
    assert out1["mu_macro"] == pytest.approx(out2["mu_macro"], rel=1e-9), (
        "fixed-rate pre-consolidation must be bit-reproducible: "
        "%.6f vs %.6f" % (out1["mu_macro"], out2["mu_macro"]))
    assert out1["valid"], out1["invalid_reason"]
    assert out2["valid"], out2["invalid_reason"]


def test_pre_consolidation_does_not_crash_the_device():
    """Both pre-consol modes run the full protocol without a detached platen.

    The pre-consolidation is an extra compaction phase; it must not break the
    stress-servo platen (G1 validity) or the stationarity bookkeeping.
    """
    for mode in ("servo", "fixed"):
        c = _case(pre_consol=8000.0, mode=mode)
        bed = prepare_bed(c)
        out = simulate_shear_cell(c, bed=bed)
        assert out["valid"], "%s mode: %s" % (mode, out["invalid_reason"])
        assert out["mu_macro"] == out["mu_macro"]  # not NaN
