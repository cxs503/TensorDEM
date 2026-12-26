#!/usr/bin/env python3
"""Reference verification for DEM-ICE-PLATE-WINKLER (four independent routes).

The design sheet of this case quotes

    w(r) = P / (4 k D) * K0(r / l),      l = (4 D / k)**(1/4)

with ``w(l) = 1.2726e-7 m`` and ``w(l/2)/w(l) = K0(0.5)/K0(1) = 2.19565``.
That formula cannot be a deflection: ``P/(4 k D)`` has units ``m**2/N`` (it is
not a length), ``K0`` is the Green's function of the *second-order* operator
``lap - 1/l**2`` (a tensioned membrane / tensioned foundation), not of the
plate operator ``D lap**2 + k``, and ``(4D/k)**(1/4)`` is Hetenyi's *beam*
characteristic length.  The plate-on-Winkler-foundation solution is the Kelvin
function ``kei`` (Timoshenko & Woinowsky-Krieger 1959, Sec. 26; Hetenyi 1946;
Kerr 1979) with ``l = (D/k)**(1/4)``:

    w(r) = -(P l**2 / (2 pi D)) kei(r / l),      l = (D / k)**(1/4)

This script recomputes the reference by four routes that share no code with
each other and writes ``ref_check.json``:

R1  closed form, ``scipy.special.kelvin``  (tensordem.plate_on_foundation)
R2  Hankel-transform patch route of the same module (different code path)
R3  independent Hankel quadrature written from the PDE here
R4  independent axisymmetric finite-difference solve of ``D lap^2 w + k w = q``

Run:  ``python benchmarks/DEM-ICE-PLATE-WINKLER/ref_check.py``
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import j0, j1, k0, kelvin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from tensordem import plate_on_foundation as pof  # noqa: E402

# ----------------------------------------------------------------- case inputs
E_ICE = 9.0e9          # Pa
NU = 0.3
H = 0.1                 # m
RHO_W = 1025.0          # kg/m^3
G = 9.81                # m/s^2
P_LOAD = 10000.0        # N
A_OVER_L = 0.05         # patch radius / characteristic length


def derived() -> dict:
    D = pof.plate_rigidity(E_ICE, H, NU)
    k = pof.foundation_modulus(RHO_W, G)
    l = pof.characteristic_length(D, k)          # (D/k)^(1/4), plate convention
    l_beam = (4.0 * D / k) ** 0.25               # design sheet's convention
    return {"D": D, "k": k, "l": l, "l_design_sheet": l_beam, "a": A_OVER_L * l}


# ------------------------------------------------------------------- R1 / R2
def route_module(radii: np.ndarray, d: dict) -> dict:
    """R1 (Kelvin closed form, point load) and R2 (module Hankel patch route)."""
    point = pof.point_load_deflection(radii, load=P_LOAD, rigidity=d["D"], modulus=d["k"])
    patch = pof.patch_load_deflection(radii, load=P_LOAD, radius=d["a"],
                                      rigidity=d["D"], modulus=d["k"])
    return {"point": point, "patch": patch}


# ------------------------------------------------------------------------- R3
def route_own_hankel(radii: np.ndarray, d: dict) -> np.ndarray:
    """``w(r) = P/(pi a) * int_0^inf J1(a s) J0(r s) / (D s^4 + k) ds``.

    Written here from the PDE ``D lap^2 w + k w = q`` and its Hankel transform;
    the substitution ``s = l tan(theta)`` maps the infinite interval to a finite
    one and is *not* the substitution used by the module (which uses
    ``u = sqrt(s)``).
    """
    D, k, a, l = d["D"], d["k"], d["a"], d["l"]
    eps, out = a / l, []
    for r in np.atleast_1d(radii):
        rho = float(r) / l
        # s = s'/l with D s^4 + k = k (1 + s'^4): the integral is rescaled by
        # 1/(k l) only for conditioning, the substitution s' = tan(theta) is
        # what makes it independent of the module's u = sqrt(s') change.
        def integrand(theta: float) -> float:
            sp = math.tan(theta)
            return j1(eps * sp) * j0(rho * sp) / (1.0 + sp ** 4) / math.cos(theta) ** 2
        val, _ = quad(integrand, 0.0, 0.5 * math.pi - 1e-13, limit=4000,
                      epsabs=1e-14, epsrel=1e-12)
        out.append(P_LOAD / (math.pi * a * k * l) * val)
    return np.array(out)


# ------------------------------------------------------------------------- R4
def route_axisymmetric_fd(d: dict, *, r_max_over_l: float = 12.0,
                          n_per_l: int = 400, square_patch: bool = False) -> np.ndarray:
    """Axisymmetric finite differences for ``D lap^2 w + k w = q(r)``.

    Unknowns are ``w`` and ``y = lap w`` on ``r_i = i dr``.  The axisymmetric
    Laplacian is second-order central with the exact origin limit
    ``lap w(0) = 4 (w_1 - w_0) / dr^2``.  The far boundary is ``w = y = 0`` at
    ``r = r_max`` (12 characteristic lengths away, so the choice is irrelevant).
    Returns ``(r, w)``.
    """
    D, k, l, a = d["D"], d["k"], d["l"], d["a"]
    r_max = r_max_over_l * l
    n = int(round(r_max_over_l * n_per_l))
    dr = r_max / n
    r = np.arange(n + 1) * dr
    if square_patch:
        # equal-area square inscribed in the same disc (diagnostic only)
        half = 0.5 * math.sqrt(math.pi) * a
        q = np.where(np.abs(r) <= half, P_LOAD / (math.pi * a * a), 0.0)
    else:
        q = np.where(r <= a, P_LOAD / (math.pi * a * a), 0.0)
    # integrate the load so the discrete pressure carries exactly P
    weights = np.full(n + 1, dr)
    weights[0] = 0.5 * dr
    weights[-1] = 0.5 * dr
    area_w = 2.0 * math.pi * r * weights
    q = q * P_LOAD / float(np.sum(q * area_w))

    m = 2 * (n + 1)                       # interleaved unknowns: 2i -> w_i, 2i+1 -> y_i
    ab = np.zeros((7, m))
    rhs = np.zeros(m)

    def put(row: int, col: int, val: float) -> None:
        ab[3 + row - col, col] += val     # banded storage, 3 upper/lower diagonals

    def wcol(i: int) -> int:
        return 2 * i

    def ycol(i: int) -> int:
        return 2 * i + 1

    # --- y = lap w   (rows 2i+1)
    put(ycol(0), ycol(0), 1.0)
    put(ycol(0), wcol(0), 4.0 / dr ** 2)
    put(ycol(0), wcol(1), -4.0 / dr ** 2)
    for i in range(1, n):
        put(ycol(i), ycol(i), 1.0)
        put(ycol(i), wcol(i - 1), -1.0 / dr ** 2 + 1.0 / (2.0 * r[i] * dr))
        put(ycol(i), wcol(i), 2.0 / dr ** 2)
        put(ycol(i), wcol(i + 1), -1.0 / dr ** 2 - 1.0 / (2.0 * r[i] * dr))
    put(ycol(n), ycol(n), 1.0)            # y = 0 at the far edge

    # --- lap y = (q - k w) / D   (rows 2i)
    put(wcol(0), wcol(0), k / D)
    put(wcol(0), ycol(0), -4.0 / dr ** 2)
    put(wcol(0), ycol(1), 4.0 / dr ** 2)
    rhs[wcol(0)] = q[0] / D
    for i in range(1, n):
        put(wcol(i), wcol(i), k / D)
        put(wcol(i), ycol(i - 1), 1.0 / dr ** 2 - 1.0 / (2.0 * r[i] * dr))
        put(wcol(i), ycol(i), -2.0 / dr ** 2)
        put(wcol(i), ycol(i + 1), 1.0 / dr ** 2 + 1.0 / (2.0 * r[i] * dr))
        rhs[wcol(i)] = q[i] / D
    put(wcol(n), wcol(n), 1.0)            # w = 0 at the far edge

    sol = solve_banded((3, 3), ab, rhs)
    return r, sol[0::2]


def main() -> dict:
    d = derived()
    l = d["l"]
    radii = np.array([0.0, 0.5 * l, l, 2.0 * l, 0.5 * d["l_design_sheet"],
                      d["l_design_sheet"]])
    mod = route_module(radii, d)
    own = route_own_hankel(radii, d)

    fd_rows = {}
    for n_per_l in (200, 400, 800):
        r, w = route_axisymmetric_fd(d, n_per_l=n_per_l)
        fd_rows[f"n_per_l={n_per_l}"] = np.interp(radii, r, w)
    r_sq, w_sq = route_axisymmetric_fd(d, n_per_l=400, square_patch=True)
    fd_sq = np.interp(radii, r_sq, w_sq)

    kei = kelvin(np.array([0.5, 1.0]))[1].imag
    out = {
        "case": "DEM-ICE-PLATE-WINKLER",
        "inputs": {"E_ice_Pa": E_ICE, "nu": NU, "h_m": H, "rho_water": RHO_W,
                   "g": G, "P_N": P_LOAD, "a_over_l": A_OVER_L},
        "derived": {"D_Nm": d["D"], "k_N_per_m3": d["k"],
                    "l_plate_m": l, "l_design_sheet_m": d["l_design_sheet"],
                    "patch_radius_m": d["a"],
                    "kei_half": float(kei[0]), "kei_one": float(kei[1]),
                    "K0_half": float(k0(0.5)), "K0_one": float(k0(1.0))},
        "radii_m": [float(x) for x in radii],
        "routes": {
            "R1_kelvin_point_closed_form": [float(x) for x in mod["point"]],
            "R2_module_hankel_patch": [float(x) for x in mod["patch"]],
            "R3_own_hankel_patch": [float(x) for x in own],
            "R4_axisymmetric_fd_patch": {k2: [float(x) for x in v]
                                         for k2, v in fd_rows.items()},
            "R4b_axisymmetric_fd_square_patch": [float(x) for x in fd_sq],
        },
        "design_sheet": {
            "formula": "w(r) = P/(4 k D) * K0(r/l), l = (4D/k)^(1/4)",
            "w_at_r_l_claimed_m": 1.2726e-07,
            "w_at_r_l_recomputed_m": float(P_LOAD * k0(1.0) / (4.0 * d["k"] * d["D"])),
            "shape_ratio_claimed": 2.19565,
            "shape_ratio_recomputed": float(k0(0.5) / k0(1.0)),
            "prefactor_units": "P/(4 k D) -> m^2/N (not a length)",
        },
    }

    # spread of the four routes at the probe radii
    stack = np.vstack([mod["point"], mod["patch"], own, fd_rows["n_per_l=400"]])
    out["spread_relative"] = [float(x) for x in
                              (stack.max(axis=0) - stack.min(axis=0)) / np.abs(stack.mean(axis=0))]
    w_l = float(mod["patch"][2])
    w_half = float(mod["patch"][1])
    out["reference"] = {
        "w_at_r_l": w_l,
        "w_at_r_half_l": w_half,
        "shape_ratio_w_half_over_w_l": w_half / w_l,
        "w_at_r_design_l": float(mod["patch"][5]),
        "w_at_r_half_design_l": float(mod["patch"][4]),
        "shape_ratio_at_design_radii": float(mod["patch"][4] / mod["patch"][5]),
        "w_centre": float(mod["patch"][0]),
    }
    path = HERE / "ref_check.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k2: out[k2] for k2 in
                      ("derived", "radii_m", "routes", "spread_relative",
                       "reference", "design_sheet")}, indent=2))
    print(f"written {path}")
    return out


if __name__ == "__main__":
    main()
