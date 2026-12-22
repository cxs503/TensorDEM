"""Grid Convergence Index (GCI) study for the broken-ice direct-navigation case.

Implements the Roache / ASME V&V 20-2009 three-level refinement protocol on
the three resolution axes of the DEM broken-ice channel:

* particle diameter -- mean floe diameter (2 * mean_floe_radius_m)
* time step         -- time_step_s
* domain width      -- domain_width_m

Each axis is refined with a *constant* ratio ``r`` (>= 1.3, Roache minimum)
across three levels.  For the three solutions ``f1`` (finest), ``f2``,
``f3`` (coarsest) the standard formulas apply:

    p        = ln((f3 - f2) / (f2 - f1)) / ln(r)          observed order
    GCI_21   = C_s * |f2 - f1| / (|f1| * (r**p - 1))      fine bracket
    GCI_32   = C_s * |f3 - f2| / (|f2| * (r**p - 1))      asymptotic bracket
    C_s      = 1.25 for p >= 1, else 3.0

The overall verdict is ``CONVERGED`` only if every axis brackets its solution
within the tolerance (default 3 %); otherwise the study reports, per axis,
the additional refinement factor needed to reach the tolerance under the
asymptotic error model ``e(h) = C h**p``.

The numerical uncertainty of a level is the quadrature of the systematic
bracket (GCI_21) and the random component (2 * SEM of the steady-window
resistance, ~95 % coverage):

    U = sqrt(GCI_21**2 + (2 * SEM)**2)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

#: Default convergence tolerance (fraction of the fine-level value).
DEFAULT_TOLERANCE = 0.03

#: Safety factor C_s of the GCI bracket (Roache 1997).
CS_ASYMPTOTIC = 1.25
CS_NONASYMPTOTIC = 3.0


@dataclass(frozen=True)
class AxisLevel:
    """One resolution level of one refinement axis."""

    label: str
    value: float            # resolution parameter (diameter / dt / width)
    resistance_kN: float    # steady-window mean ice resistance
    sem_kN: float           # standard error of that mean
    steps: int
    wall_time_s: float
    spec: dict[str, Any] = field(default_factory=dict)


def observed_order(f1: float, f2: float, f3: float, r: float) -> float | None:
    """Observed order of convergence for a constant refinement ratio.

    Returns ``None`` when the three values do not form a monotone
    asymptotic sequence (sign flip or a zero denominator), in which case
    no order can be claimed -- the honest answer, not a fitted number.
    """
    if r <= 1.0:
        raise ValueError("refinement ratio must exceed 1")
    if f2 - f1 == 0.0:
        return None
    num = (f3 - f2) / (f2 - f1)
    if num <= 0.0:
        return None
    return math.log(num) / math.log(r)


def gci_bracket(f1: float, f2: float, f3: float, r: float) -> dict[str, Any]:
    """Roache GCI bracket for three constant-ratio solutions.

    ``f1`` finest, ``f2`` medium, ``f3`` coarsest.  All fractions are
    relative to the fine-level magnitude.
    """
    p = observed_order(f1, f2, f3, r)
    if p is None:
        return {
            "order": None,
            "gci_fine": None,
            "gci_asymptotic": None,
            "regime": "non_monotone",
            "note": ("(f3-f2)/(f2-f1) <= 0 or f2 == f1: no asymptotic order "
                     "can be claimed; the axis is NOT_CONVERGED by default."),
        }
    if p <= 0.0:
        # negative observed order: the sequence is monotone but the
        # increments shrink the wrong way -- no asymptotic power law, so no
        # GCI can be claimed (honest: a negative GCI is meaningless).
        return {
            "order": p,
            "gci_fine": None,
            "gci_asymptotic": None,
            "regime": "non_asymptotic",
            "safety_factor": None,
            "note": ("observed order p <= 0: monotone but non-asymptotic "
                     "sequence; no GCI bracket is claimed and the axis is "
                     "NOT_CONVERGED by default."),
        }
    cs = CS_ASYMPTOTIC if p >= 1.0 else CS_NONASYMPTOTIC
    denom = r ** p - 1.0
    gci_fine = cs * abs(f2 - f1) / (abs(f1) * denom) if f1 != 0.0 else float("inf")
    gci_asym = cs * abs(f3 - f2) / (abs(f2) * denom) if f2 != 0.0 else float("inf")
    regime = "asymptotic" if p >= 1.0 else "pre_asymptotic"
    return {
        "order": p,
        "gci_fine": gci_fine,
        "gci_asymptotic": gci_asym,
        "regime": regime,
        "safety_factor": cs,
        "note": "",
    }


def refinement_factor_needed(f1: float, f2: float, f3: float, r: float,
                             tolerance: float) -> float | None:
    """Extra refinement factor on the *fine* level to reach ``tolerance``.

    Under the asymptotic model ``e(h) = C h**p`` with
    ``C = (f2 - f1) / (r**p - 1)`` the fine-level error estimate is
    ``e1 = C * h1**p``; the factor ``h1 / h_target`` is returned.  ``None``
    when no asymptotic order exists (then the factor is not estimable and
    the axis must be re-studied, not extrapolated).
    """
    p = observed_order(f1, f2, f3, r)
    if p is None or p <= 0.0:
        return None
    c = (f2 - f1) / (r ** p - 1.0)
    # relative fine-level error estimate (h1 = 1 in normalised units)
    e1 = abs(c) / abs(f1) if f1 != 0.0 else float("inf")
    if e1 >= 1.0:
        # the asymptotic model predicts an error larger than the value
        # itself: the regime is not asymptotic, the factor is not estimable
        return None
    if e1 <= tolerance:
        return 1.0
    return (e1 / tolerance) ** (1.0 / p)


def axis_gci(levels: list[AxisLevel], r: float,
             tolerance: float = DEFAULT_TOLERANCE) -> dict[str, Any]:
    """Full per-axis GCI record.  ``levels`` ordered fine -> coarse."""
    if len(levels) != 3:
        raise ValueError("exactly three levels are required")
    f1, f2, f3 = (lv.resistance_kN for lv in levels)
    bracket = gci_bracket(f1, f2, f3, r)
    factor = refinement_factor_needed(f1, f2, f3, r, tolerance)
    converged = (bracket["gci_fine"] is not None
                 and bracket["gci_fine"] <= tolerance
                 and (bracket["order"] or 0.0) > 0.0)
    # uncertainty of the fine level: systematic + random in quadrature
    sem = levels[0].sem_kN
    gci_f = bracket["gci_fine"] or 0.0
    uncertainty = math.hypot(gci_f, 2.0 * sem / abs(f1) if f1 else 0.0)
    # honest spread diagnostic: (max - min) / |mean| across the three levels
    vals = [lv.resistance_kN for lv in levels]
    mean_v = sum(vals) / 3.0
    spread = (max(vals) - min(vals)) / abs(mean_v) if mean_v else float("inf")
    return {
        "levels": [
            {"label": lv.label, "value": lv.value,
             "resistance_kN": lv.resistance_kN, "sem_kN": lv.sem_kN,
             "steps": lv.steps, "wall_time_s": lv.wall_time_s}
            for lv in levels
        ],
        "refinement_ratio": r,
        "order": bracket["order"],
        "gci_fine": bracket["gci_fine"],
        "gci_asymptotic": bracket["gci_asymptotic"],
        "regime": bracket["regime"],
        "safety_factor": bracket.get("safety_factor"),
        "note": bracket["note"],
        "converged": converged,
        "tolerance": tolerance,
        "refinement_factor_needed": factor,
        "uncertainty_fine": uncertainty,
        "level_spread": spread,
    }


def study_verdict(axes: dict[str, dict[str, Any]],
                  tolerance: float = DEFAULT_TOLERANCE) -> dict[str, Any]:
    """Overall convergence verdict from the per-axis GCI records."""
    names = sorted(axes)
    all_converged = all(axes[n]["converged"] for n in names)
    factors = {n: axes[n]["refinement_factor_needed"] for n in names
               if not axes[n]["converged"]}
    return {
        "verdict": "CONVERGED" if all_converged else "NOT_CONVERGED",
        "tolerance": tolerance,
        "axes": {n: {"converged": axes[n]["converged"],
                     "gci_fine": axes[n]["gci_fine"],
                     "order": axes[n]["order"],
                     "refinement_factor_needed": axes[n]["refinement_factor_needed"]}
                 for n in names},
        "max_refinement_factor": (max((f for f in factors.values() if f), default=1.0)
                                  if not all_converged else 1.0),
    }
