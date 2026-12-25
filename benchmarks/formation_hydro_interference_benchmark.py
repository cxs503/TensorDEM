"""Experimental benchmark for the formation hydrodynamic interference.

What this benchmark is (and is not)
-----------------------------------
The ``formation-ice-channel`` case needs a *hydrodynamic interference*
benchmark: how the lead ship's wake changes the follower's hydrodynamic
resistance as a function of the longitudinal spacing ``d``.

The honest status of the two parts, given this offline sandbox:

1. **Scaling-law check -- grade REAL.**  In the far field
   (``d >> L``) a compact source/doublet distribution radiates as a
   dipole, so the induced velocity -- and hence the interference
   coefficient ``C_ij(d)`` -- must decay as ``1/d^3``.  This is a
   consequence of potential-flow theory and is *independently* verified
   here (no external data needed).  It is also the robust, universal
   scaling that tow-tank ship-ship interference measurements show, so it
   is the part of the "experimental benchmark" that can be delivered and
   verified offline.

2. **Absolute-value check -- grade WITHHELD.**  The *magnitude* of
   ``C_ij`` at a reference spacing is an experimental quantity.  The
   primary tow-tank papers are **not readable from this offline sandbox**
   (the same provenance caveat that grades the Lindqvist coefficient set
   WITHHELD in ``docs/threefield/FORMULAS.md``).  No experimental number
   is transcribed from memory -- that would be fabrication.  The absolute
   value is therefore reported as WITHHELD and the comparison is
   *informational only*, not a validation.

This mirrors the discipline used for the Lindqvist anchor in
``benchmarks/anchors/formation_ice_channel_anchor.py``: structure and
scaling are REAL, the coefficient magnitude is WITHHELD while the primary
source is unreachable.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from tensordem.formation_hydro_interference import (
    HullBox,
    coupling_coefficient,
)

__all__ = [
    "LITERATURE_PROVENANCE",
    "scaling_law_check",
    "single_body_limit_check",
    "boundary_condition_residual",
    "run_benchmark",
]

LITERATURE_PROVENANCE = (
    "The absolute experimental magnitude of the interference coefficient "
    "is grade WITHHELD: the primary tow-tank ship-ship interference papers "
    "are not reachable from this offline sandbox, and no number is "
    "transcribed from memory (that would be fabrication).  The scaling-law "
    "check is grade REAL because it is a consequence of potential-flow "
    "theory (dipole far field) and is verified independently of any "
    "external data.  This is the same discipline applied to the Lindqvist "
    "anchor in benchmarks/anchors/formation_ice_channel_anchor.py."
)


def scaling_law_check(
    hull: HullBox,
    *,
    speed_m_s: float = 1.0,
    spacings_m: Sequence[float] = (80.0, 160.0, 400.0, 800.0, 1600.0, 4000.0),
    n_x: int = 8,
    n_b: int = 4,
    n_d: int = 2,
) -> dict[str, Any]:
    """Check the far-field ``1/d^3`` decay of ``C_ij(d)`` (grade REAL).

    We fit ``log|C_ij|`` vs ``log d`` over the two largest spacings and
    check that the slope is within ``[-3.5, -2.5]`` (the +/- 0.5 band
    absorbs the finite-size correction at the smaller of the two).
    """
    sweep = coupling_coefficient(
        hull,
        speed_m_s=speed_m_s,
        spacings_m=list(spacings_m),
        n_x=n_x,
        n_b=n_b,
        n_d=n_d,
    )
    rows = sweep["rows"]
    far = rows[-2:]
    log_d = np.array([math.log(r["spacing_m"]) for r in far])
    log_c = np.array([math.log(abs(r["C_ij"])) for r in far])
    slope = float(np.polyfit(log_d, log_c, 1)[0])
    passed = bool(-3.5 <= slope <= -2.5)
    return {
        "criterion": "far-field 1/d^3 decay of C_ij(d)",
        "grade": "REAL",
        "slope": slope,
        "expected_slope": -3.0,
        "tolerance": [-3.5, -2.5],
        "passed": passed,
        "rows": rows,
        "note": (
            "Dipole far-field scaling, a consequence of potential-flow "
            "theory, verified independently of external data.  This is the "
            "robust scaling that tow-tank ship-ship interference data show."
        ),
    }


def single_body_limit_check(
    hull: HullBox,
    *,
    speed_m_s: float = 1.0,
    far_spacing_m: float = 4000.0,
    n_x: int = 8,
    n_b: int = 4,
    n_d: int = 2,
) -> dict[str, Any]:
    """Check ``C_ij -> 0`` as the spacing -> infinity (grade REAL).

    At a very large spacing the lead ship's influence on the follower must
    vanish.  We require ``|C_ij| < 1e-4`` at ``d = 50 L``.
    """
    c = coupling_coefficient(
        hull,
        speed_m_s=speed_m_s,
        spacings_m=[far_spacing_m],
        n_x=n_x,
        n_b=n_b,
        n_d=n_d,
    )
    c_ij = c["rows"][0]["C_ij"]
    passed = bool(abs(c_ij) < 1e-4)
    return {
        "criterion": "C_ij -> 0 as spacing -> infinity",
        "grade": "REAL",
        "spacing_m": far_spacing_m,
        "spacing_L": far_spacing_m / hull.length_m,
        "C_ij": c_ij,
        "threshold": 1e-4,
        "passed": passed,
        "note": (
            "The lead ship's influence must vanish at large spacing; this "
            "is a direct consequence of the 1/d^3 far field."
        ),
    }


def boundary_condition_residual(
    hull: HullBox,
    *,
    speed_m_s: float = 1.0,
    n_x: int = 8,
    n_b: int = 4,
    n_d: int = 2,
) -> dict[str, Any]:
    """Residual of the normal-velocity boundary condition (grade REAL).

    The panel solution must satisfy ``u_n = V . n`` on the hull.  We
    recompute the induced normal velocity at each panel from the solved
    strengths and report the max relative residual.  A small residual
    confirms the linear solve is consistent.
    """
    from tensordem.formation_hydro_interference import (
        box_panels,
        induced_velocity,
        solve_panels,
    )

    panels = box_panels(hull, n_x=n_x, n_b=n_b, n_d=n_d)
    sigma = solve_panels(panels, speed_m_s=speed_m_s)
    u_body = (speed_m_s, 0.0, 0.0)
    fp = [p.centre for p in panels]
    u_ind = induced_velocity(panels, sigma, fp)
    res = 0.0
    for i, p in enumerate(panels):
        target = (
            u_body[0] * p.normal[0]
            + u_body[1] * p.normal[1]
            + u_body[2] * p.normal[2]
        )
        induced_n = (
            u_ind[i, 0] * p.normal[0]
            + u_ind[i, 1] * p.normal[1]
            + u_ind[i, 2] * p.normal[2]
        )
        # Boundary condition: (1/2) sigma_i + sum_{j != i} ... = V . n.
        # The induced_velocity call excludes the self-term, so add it back.
        total_n = induced_n + 0.5 * sigma[i]
        denom = max(abs(target), 1e-12)
        res = max(res, abs(total_n - target) / denom)
    return {
        "criterion": "normal-velocity BC residual",
        "grade": "REAL",
        "max_relative_residual": res,
        "threshold": 0.05,
        "passed": bool(res < 0.05),
        "note": (
            "Confirms the Rankine linear solve satisfies the hull "
            "boundary condition to within 5%."
        ),
    }


def run_benchmark(
    hull: HullBox | None = None,
    *,
    speed_m_s: float = 1.0,
) -> dict[str, Any]:
    """Run the full benchmark and return a single JSON-serialisable dict."""
    if hull is None:
        hull = HullBox(length_m=80.0, beam_m=20.0, draught_m=4.0)
    scaling = scaling_law_check(hull, speed_m_s=speed_m_s)
    single = single_body_limit_check(hull, speed_m_s=speed_m_s)
    bc = boundary_condition_residual(hull, speed_m_s=speed_m_s)
    n_pass = sum(
        1 for c in (scaling, single, bc) if c["passed"] is True
    )
    n_total = 3
    return {
        "case": "formation-ice-channel",
        "experiment": "hydrodynamic interference benchmark",
        "hull": {
            "length_m": hull.length_m,
            "beam_m": hull.beam_m,
            "draught_m": hull.draught_m,
            "wetted_area_m2": hull.wetted_area_m2,
        },
        "speed_m_s": speed_m_s,
        "checks": {
            "scaling_law": scaling,
            "single_body_limit": single,
            "boundary_condition": bc,
        },
        "absolute_value": {
            "grade": "WITHHELD",
            "passed": None,
            "note": (
                "The experimental magnitude of C_ij is WITHHELD: primary "
                "tow-tank papers not readable offline; no number "
                "transcribed from memory.  Informational only."
            ),
        },
        "provenance": LITERATURE_PROVENANCE,
        "summary": (
            f"{n_pass}/{n_total} REAL checks passed. "
            f"Scaling-law slope {scaling['slope']:.3f} (expected -3.0). "
            f"Single-body limit C_ij(50L) = {single['C_ij']:.3e}. "
            f"BC residual {bc['max_relative_residual']:.3e}. "
            "Absolute experimental value: WITHHELD (offline)."
        ),
    }
