"""Ice-structure contact model validation (campaign P9069W2-N04).

Quantitative validation of the TensorDEM ice-structure contact model on three
independent pillars, each with a machine-checkable criterion:

* **C1 Hertz analytical anchor** -- single sphere-on-plane force-displacement
  law against the closed-form Hertz solution at 5 points, error < 3 %.
* **C2 multi-block pile angle** -- 2-D DEM box-filling angle of repose against
  the experimental band 25 deg .. 30 deg, 3 seeds, error < 10 %.
* **C3 ice-ice contact calibration** -- straight-ahead DEM ice resistance
  calibrated (k_n, mu) against the Lindqvist (1989) reference, error < 15 %,
  closing capability ``ice.resistance.dem_straight_ahead``.

Supporting criteria: C4 parameter sensitivity (k_n / mu trends), C5 negative
control (E < 0 -> VALIDATION_ERROR), C6 reference provenance (SHA-256), C7
idempotency (fixed seed -> bit-identical), C8 capability registration.

All quantities SI: m, kg, s, N, Pa.
"""
from __future__ import annotations

from .hertz_anchor import (
    HertzAnchorResult,
    hertz_sphere_plane_force,
    run_hertz_anchor,
    ValidationError,
)
from .pile_angle import PileAngleResult, run_pile_angle
from .straight_ahead import (
    StraightAheadResult,
    calibrate_straight_ahead,
    run_straight_ahead,
)
from .run_validation import run_full_validation

__all__ = [
    "HertzAnchorResult",
    "hertz_sphere_plane_force",
    "run_hertz_anchor",
    "ValidationError",
    "PileAngleResult",
    "run_pile_angle",
    "StraightAheadResult",
    "run_straight_ahead",
    "calibrate_straight_ahead",
    "run_full_validation",
]
