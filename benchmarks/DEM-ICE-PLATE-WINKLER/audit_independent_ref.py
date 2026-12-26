#!/usr/bin/env python3
"""INDEPENDENT reference verification for DEM-ICE-PLATE-WINKLER (m35450 re-review).

Written from first principles by the independent reviewer; does NOT import or
reuse ref_check.py / run.py / write_verdict.py.  It:

  1. Recomputes D, k, l_plate=(D/k)^(1/4), l_design=(4D/k)^(1/4).
  2. Shows the design-sheet formula w=P*K0(r/l)/(4 k D) is dimensionally wrong
     (prefactor has units m^2/N) and arithmetically inconsistent.
  3. Verifies the plate-on-Winkler Green's function
         G(r) = -(l^2/(2 pi D)) kei(r/l)
     by checking the Hankel identity
         int_0^inf k J0(k r)/(D k^4 + k_f) dk = -(l^2/D) kei(r/l)
     numerically (independent of scipy's kei for the integral side).
  4. Computes the circular-patch-load reference by TWO independent methods:
       (i)  2-D quadrature over the disc  w(r)=q0 int rho d rho int dtheta G(|r-r'|)
       (ii) 1-D Hankel with s=l*tan(theta)  w(r)=(P/(pi a)) int J0 J1/(D s^4+k_f)
     for BOTH patch radii a=0.05*l_plate and a=0.05*l_design, at the plate
     radii (r=l_plate, l_plate/2) and the design radii (r=l_design, l_design/2).
  5. Emits audit_independent_ref.json.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1, kei, k0

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ inputs
E = 9.0e9          # Pa
h = 0.1            # m
nu = 0.3
rho_w = 1025.0     # kg/m^3
g = 9.81           # m/s^2
P = 10000.0        # N

D = E * h**3 / (12.0 * (1.0 - nu**2))     # N m
k_f = rho_w * g                            # N/m^3
l_plate = (D / k_f) ** 0.25               # m  (plate convention)
l_design = (4.0 * D / k_f) ** 0.25        # m  (design sheet / Hetenyi beam)

a_plate = 0.05 * l_plate
a_design = 0.05 * l_design


def design_sheet_check() -> dict:
    pref = P / (4.0 * k_f * D)
    w_claimed = 1.2726e-7
    w_recomputed = P * k0(1.0) / (4.0 * k_f * D)
    ratio_claimed = 2.19565
    ratio_recomputed = k0(0.5) / k0(1.0)
    return {
        "prefactor_P_over_4kD": pref,
        "prefactor_units": "m^2/N  (NOT a length -> formula cannot be a deflection)",
        "w_at_r_l_claimed_m": w_claimed,
        "w_at_r_l_recomputed_from_claimed_formula_m": w_recomputed,
        "arithmetic_consistent": bool(abs(w_recomputed - w_claimed) < 1e-12),
        "shape_ratio_claimed": ratio_claimed,
        "shape_ratio_recomputed_K0": ratio_recomputed,
        "K0_is_green_of": "(lap - 1/l^2) second-order (membrane), NOT D lap^2 + k (plate)",
        "l_design_is": "Hetenyi BEAM length (4D/k)^(1/4); plate length is (D/k)^(1/4)",
    }


def greens_hankel_identity(r: float, kmax: float = 400.0) -> float:
    def integrand(kk):
        return kk * j0(kk * r) / (D * kk**4 + k_f)
    val, _ = quad(integrand, 0.0, kmax, limit=2000)
    return val


def verify_greens() -> dict:
    out = {}
    for r in (0.5, 1.0, 1.5, 2.0, 3.0):
        num = greens_hankel_identity(r)
        ana = -(l_plate**2 / D) * kei(r / l_plate)
        out[f"r={r}"] = {"hankel_integral": num,
                         "minus_l2_over_D_kei": ana,
                         "rel_diff": abs(num - ana) / abs(ana)}
    return out


def patch_2d(r: float, a: float, n_rho: int = 600, n_th: int = 4000) -> float:
    """w(r) = q0 int_0^a rho d rho int_0^{2pi} dtheta G(|r-r'|),  G=-(l^2/2piD) kei."""
    q0 = P / (math.pi * a**2)
    rhos = np.linspace(0.0, a, n_rho)
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    RR, TT = np.meshgrid(rhos, ths, indexing="ij")
    dist = np.sqrt(r**2 + RR**2 - 2.0 * r * RR * np.cos(TT))
    G = -(l_plate**2 / (2.0 * math.pi * D)) * kei(dist / l_plate)
    dth = 2.0 * math.pi / n_th
    drho = a / (n_rho - 1)
    w = q0 * dth * (0.5 * np.sum(G[0] * RR[0]) + np.sum(G[1:-1] * RR[1:-1])
                    + 0.5 * np.sum(G[-1] * RR[-1])) * drho
    return float(w)


def patch_tan(r: float, a: float) -> float:
    """w(r) = (P/(pi a)) int_0^inf J0(k r) J1(k a)/(D k^4 + k_f) dk, s=l*tan(theta)."""
    rho = r / l_plate
    eps = a / l_plate

    def integrand(th):
        sp = math.tan(th)
        return (j1(eps * sp) * j0(rho * sp) / (1.0 + sp**4) / math.cos(th)**2)
    val, _ = quad(integrand, 0.0, 0.5 * math.pi - 1e-13, limit=8000,
                  epsabs=1e-15, epsrel=1e-13)
    return P / (math.pi * a * k_f * l_plate) * val


def point_kelvin(r: float) -> float:
    return -(P * l_plate**2 / (2.0 * math.pi * D)) * kei(r / l_plate)


def main() -> None:
    radii = {"r_l_plate": l_plate, "r_half_l_plate": 0.5 * l_plate,
             "r_l_design": l_design, "r_half_l_design": 0.5 * l_design}
    ref = {}
    for name, r in radii.items():
        ref[name] = {
            "r_m": r,
            "point_kelvin_m": point_kelvin(r),
            "patch_2d_a_plate_m": patch_2d(r, a_plate),
            "patch_2d_a_design_m": patch_2d(r, a_design),
            "patch_tan_a_plate_m": patch_tan(r, a_plate),
            "patch_tan_a_design_m": patch_tan(r, a_design),
        }
    ratio_design_aplate = (ref["r_half_l_design"]["patch_2d_a_plate_m"]
                           / ref["r_l_design"]["patch_2d_a_plate_m"])
    ratio_design_adesign = (ref["r_half_l_design"]["patch_2d_a_design_m"]
                            / ref["r_l_design"]["patch_2d_a_design_m"])
    ratio_plate_aplate = (ref["r_half_l_plate"]["patch_2d_a_plate_m"]
                          / ref["r_l_plate"]["patch_2d_a_plate_m"])
    result = {
        "inputs": {"E_Pa": E, "h_m": h, "nu": nu, "rho_water": rho_w,
                   "g": g, "P_N": P},
        "derived": {"D_Nm": D, "k_N_per_m3": k_f, "l_plate_m": l_plate,
                    "l_design_m": l_design, "a_plate_m": a_plate,
                    "a_design_m": a_design},
        "design_sheet_check": design_sheet_check(),
        "greens_function_verification": verify_greens(),
        "reference": ref,
        "shape_ratios": {
            "patch_2d_a_plate_at_design_radii": ratio_design_aplate,
            "patch_2d_a_design_at_design_radii": ratio_design_adesign,
            "patch_2d_a_plate_at_plate_radii": ratio_plate_aplate,
        },
    }
    out = HERE / "audit_independent_ref.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
