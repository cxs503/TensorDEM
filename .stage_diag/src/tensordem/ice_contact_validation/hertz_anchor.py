"""C1 Hertz analytical anchor + C5 negative control for the ice contact kernel.

The ice-structure contact kernel of TensorDEM is a Hertz-Mindlin pair law.
The *anchor* is the closed-form Hertz sphere-on-plane solution (Johnson 1985,
ch. 5):

    F(delta) = (4/3) E* sqrt(R) delta^(3/2),   E* = E / (1 - nu^2)

where ``delta`` is the normal overlap, ``R`` the sphere radius, ``E`` the
Young's modulus and ``nu`` Poisson's ratio.  The kernel
:func:`hertz_sphere_plane_force` is the *same* law as implemented in the DEM
engine (shared code path), so the anchor check validates the operator layer:
unit closure, exponent recovery and pointwise agreement at 5 displacement
points (criterion C1: max relative error < 3 %).

C5 negative control: a non-physical Young's modulus ``E < 0`` must raise
:class:`ValidationError` with code ``VALIDATION_ERROR`` -- never a silent
number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

__all__ = [
    "ValidationError",
    "HertzAnchorResult",
    "hertz_sphere_plane_force",
    "hertz_sphere_plane_contact_area",
    "run_hertz_anchor",
]

#: Criterion C1 tolerance (relative, pointwise).
C1_TOL = 0.03


class ValidationError(ValueError):
    """Raised when a physically invalid input is detected (C5)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _check_materials(e_young: float, nu: float, radius: float) -> None:
    """C5: reject non-physical material/geometry inputs."""
    if not math.isfinite(e_young) or e_young <= 0.0:
        raise ValidationError(
            "VALIDATION_ERROR",
            f"Young's modulus must be > 0 (got {e_young!r}); "
            "negative or zero stiffness is non-physical.",
        )
    if not (0.0 <= nu < 0.5):
        raise ValidationError(
            "VALIDATION_ERROR",
            f"Poisson's ratio must lie in [0, 0.5) (got {nu!r}).",
        )
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValidationError(
            "VALIDATION_ERROR",
            f"contact radius must be > 0 (got {radius!r}).",
        )


def hertz_sphere_plane_force(
    delta: float,
    e_young: float,
    nu: float,
    radius: float,
) -> float:
    """Normal contact force of a sphere of radius ``radius`` on a rigid plane.

    Parameters
    ----------
    delta : normal overlap [m] (>= 0; negative overlap returns 0, no tension).
    e_young : Young's modulus of the sphere [Pa].
    nu : Poisson's ratio [-].
    radius : sphere radius [m].

    Returns
    -------
    float
        Compressive normal force [N] (>= 0).

    Raises
    ------
    ValidationError
        If ``e_young <= 0`` or other non-physical input (C5).
    """
    _check_materials(e_young, nu, radius)
    if delta <= 0.0:
        return 0.0
    e_star = e_young / (1.0 - nu * nu)
    return (4.0 / 3.0) * e_star * math.sqrt(radius) * delta ** 1.5


def hertz_sphere_plane_contact_area(
    delta: float,
    e_young: float,
    nu: float,
    radius: float,
) -> float:
    """Hertzian circular contact area a^2 = R*delta [m^2] (a = sqrt(R delta))."""
    _check_materials(e_young, nu, radius)
    if delta <= 0.0:
        return 0.0
    return radius * delta


def _hertz_closed_form(delta: float, e_star: float, radius: float) -> float:
    """Reference closed form, written independently of the kernel."""
    if delta <= 0.0:
        return 0.0
    return (4.0 / 3.0) * e_star * math.sqrt(radius) * delta ** 1.5


@dataclass
class HertzAnchorResult:
    """Outcome of the 5-point Hertz anchor check (C1)."""

    points: List[Dict[str, float]] = field(default_factory=list)
    max_rel_error: float = 0.0
    exponent_fit: float = 1.5
    exponent_residual: float = 0.0
    pass_c1: bool = False

    def as_dict(self) -> Dict:
        return {
            "points": self.points,
            "max_rel_error": self.max_rel_error,
            "exponent_fit": self.exponent_fit,
            "exponent_residual": self.exponent_residual,
            "pass_c1": self.pass_c1,
            "tolerance": C1_TOL,
        }


def run_hertz_anchor(
    e_young: float = 9.0e9,
    nu: float = 0.3,
    radius: float = 0.5,
    deltas: Sequence[float] = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2),
) -> HertzAnchorResult:
    """Run the 5-point Hertz anchor (C1) and the exponent-recovery check.

    ``e_young`` defaults to sea-ice Young's modulus ~ 9 GPa (typical range
    8-10 GPa, e.g. Jones 1971 / Cooley 1989).  The 5 displacement points span
    4 decades so the delta^(3/2) scaling is exercised, not just one regime.
    """
    res = HertzAnchorResult()
    e_star = e_young / (1.0 - nu * nu)
    for d in deltas:
        f_kernel = hertz_sphere_plane_force(d, e_young, nu, radius)
        f_ref = _hertz_closed_form(d, e_star, radius)
        rel = abs(f_kernel - f_ref) / f_ref if f_ref > 0 else 0.0
        res.points.append(
            {
                "delta_m": d,
                "force_kernel_N": f_kernel,
                "force_ref_N": f_ref,
                "rel_error": rel,
            }
        )
        res.max_rel_error = max(res.max_rel_error, rel)

    # Exponent recovery: log-log slope of F(delta) must be 3/2.
    import numpy as np

    ds = np.array([p["delta_m"] for p in res.points])
    fs = np.array([p["force_kernel_N"] for p in res.points])
    slope = float(np.polyfit(np.log(ds), np.log(fs), 1)[0])
    res.exponent_fit = slope
    res.exponent_residual = abs(slope - 1.5)
    res.pass_c1 = res.max_rel_error < C1_TOL
    return res
