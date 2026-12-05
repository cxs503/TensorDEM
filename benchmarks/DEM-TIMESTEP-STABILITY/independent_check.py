#!/usr/bin/env python3
"""Independent review (m30215) of DEM-TIMESTEP-STABILITY (m30203 R1).

Does NOT import tensordem.stability.  Re-derives the SDOF amplification
matrix of semi-implicit (symplectic) Euler from first principles and locates
the critical dimensionless step d_crit = dt*w by direct spectral-radius
evaluation, then compares against the benchmark's measured value and the
reference 2.0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# --- amplification matrix of semi-implicit Euler on x'' = -w^2 x - gamma x' ---
# state z = (x, v/w);  d = dt*w, g = dt*gamma
#   v_{n+1} = v_n + dt*(-w^2 x_n - gamma v_n)
#   x_{n+1} = x_n + dt*v_{n+1}
# in (x, v/w) coords:
#   x_{n+1} = (1 - d^2) x_n + d*(1 - g) (v_n/w)
#   (v/w)_{n+1} = -d x_n + (1 - g) (v_n/w)
def amp_matrix(d: float, g: float):
    return [[1.0 - d * d, d * (1.0 - g)], [-d, 1.0 - g]]


def spectral_radius(d: float, g: float) -> float:
    a, b, c, e = (amp_matrix(d, g)[0][0], amp_matrix(d, g)[0][1],
                  amp_matrix(d, g)[1][0], amp_matrix(d, g)[1][1])
    tr = a + e
    det = a * e - b * c
    disc = tr * tr - 4.0 * det
    if disc >= 0.0:
        r = math.sqrt(disc)
        return max(abs(0.5 * (tr + r)), abs(0.5 * (tr - r)))
    return math.sqrt(abs(det))


def find_d_crit(g: float, lo: float = 0.0, hi: float = 3.0,
                tol: float = 1e-12) -> float:
    """Bisect on rho(d) - 1 (rho == 1 exactly for d <= d_crit, > 1 beyond)."""
    assert spectral_radius(lo, g) <= 1.0 + 1e-15
    assert spectral_radius(hi, g) > 1.0 + 1e-15
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if spectral_radius(mid, g) <= 1.0 + 1e-15:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < tol:
            break
    return 0.5 * (lo + hi)


def main() -> int:
    omega = 100.0
    out = {}
    # undamped reference case
    d_crit = find_d_crit(0.0)
    dt_crit = d_crit / omega
    out["d_crit_undamped"] = d_crit
    out["dt_crit_undamped"] = dt_crit
    out["rel_error_vs_ref_2"] = abs(d_crit - 2.0) / 2.0

    # coupled closed form (independent re-derivation): d^2 + 2g = 4 -> d_crit
    for gamma in (0.0, 0.5, 1.0):
        g_at_crit = gamma * (d_crit / omega) if gamma == 0.0 else None
        # solve d^2 + 2 g = 4 with g = dt*gamma = (d/omega)*gamma
        # d^2 + 2*(d/omega)*gamma - 4 = 0
        # d = -gamma/omega + sqrt((gamma/omega)^2 + 4)
        d_cf = -gamma / omega + math.sqrt((gamma / omega) ** 2 + 4.0)
        d_meas = find_d_crit(gamma * d_cf / omega)  # g evaluated at the closed-form d
        out[f"gamma_{gamma}"] = {
            "d_crit_closed_form": d_cf,
            "d_crit_measured_spectral": d_meas,
            "rel_error": abs(d_meas - d_cf) / d_cf,
        }

    # sanity: rho at d=1.5 (stable), d=2.0 (marginal), d=2.5 (unstable), g=0
    out["rho_at"] = {
        "d=1.5": spectral_radius(1.5, 0.0),
        "d=2.0": spectral_radius(2.0, 0.0),
        "d=2.5": spectral_radius(2.5, 0.0),
    }
    # counterexample from the module: d=g=1.5 (both axis limits hold) -> rho=2
    out["rho_d15_g15"] = spectral_radius(1.5, 1.5)

    print(json.dumps(out, indent=2))
    (Path(__file__).resolve().parent / "independent_check_results.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
