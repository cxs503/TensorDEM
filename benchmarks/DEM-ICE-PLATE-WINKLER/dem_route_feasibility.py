#!/usr/bin/env python3
"""Why the bonded-particle route of DEM-ICE-PLATE-WINKLER cannot pass.

Two independent obstructions are quantified here, both from the solver's own
lattice (:mod:`tensordem.lattice_elasticity3d`) rather than from opinion:

1. **Cost.**  The plate is ``l / h = 30`` characteristic lengths wide and the
   design sheet asks for ``h/d >= 20``; the bonded-sphere lattice is
   three-dimensional, so the particle count grows as ``(l/h)^2 (h/d)^3``.  At
   the design-sheet resolution a domain of ``4 l`` needs ~3.6e8 particles.

2. **Anisotropy.**  The 13-neighbour central-force lattice obeys the Cauchy
   relation ``C12 = C44`` and its Zener ratio is ``2C44 / (C11 - C12) = 2.33``,
   i.e. it is *not* an isotropic solid.  The plate rigidity tensor of the
   (001) plate is ``D11 = Q11 h^3/12``, ``D12 = Q12 h^3/12``, ``D66 = Q66 h^3/12``
   with the plane-stress moduli ``Q``, so the twisting rigidity is 2.33x the
   isotropic value.  The angular average of the point-load Green's function of
   that anisotropic plate is evaluated here in closed form and compared with the
   isotropic reference: the anisotropy *alone* shifts the probes by several per
   cent even at ``h/d -> infinity``, and the finite-thickness stiffness excess
   measured by DEM-ICE-PLATE-BENDING-MOMENT (``h/d = 2``: 2.3x, ``h/d = 20``:
   1.10x) adds the rest.

Run:  ``python benchmarks/DEM-ICE-PLATE-WINKLER/dem_route_feasibility.py``
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, j1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from tensordem import lattice_elasticity3d as lattice  # noqa: E402
from tensordem import plate_on_foundation as pof  # noqa: E402

E_ICE, NU, H = 9.0e9, 0.3, 0.1
RHO_W, G, P_LOAD, A_OVER_L = 1025.0, 9.81, 10000.0, 0.05


def lattice_constants(spacing: float) -> dict:
    """Bond stiffness and elastic constants from the engine's own calibration."""
    unit = lattice.periodic_elastic_constants(1.0, spacing)
    unit_moduli = lattice.derived_moduli(unit["C11_Pa"], unit["C12_Pa"],
                                          unit["C44_Pa"])
    modulus_factor = unit_moduli["E_Pa"] * spacing
    k = lattice.bond_stiffness_for_target_modulus(E_ICE, spacing, modulus_factor)
    c = lattice.periodic_elastic_constants(k, spacing)
    m = lattice.derived_moduli(c["C11_Pa"], c["C12_Pa"], c["C44_Pa"])
    return {"bond_stiffness_N_m": k, "modulus_factor": modulus_factor,
            "C11_Pa": c["C11_Pa"], "C12_Pa": c["C12_Pa"], "C44_Pa": c["C44_Pa"],
            "E_Pa": m["E_Pa"], "nu": m["nu"],
            "zener_anisotropy": m["zener_anisotropy"]}


def plate_rigidity_tensor(c: dict, thickness: float) -> dict:
    """(001) plate rigidity tensor of a cubic crystal (plane stress)."""
    c11, c12, c44 = c["C11_Pa"], c["C12_Pa"], c["C44_Pa"]
    q11 = c11 - c12 * c12 / c11          # C13 = C12, C33 = C11 for cubic
    q12 = c12 - c12 * c12 / c11
    q66 = c44
    h3 = thickness ** 3 / 12.0
    return {"Q11_Pa": q11, "Q12_Pa": q12, "Q66_Pa": q66,
            "D11_Nm": q11 * h3, "D12_Nm": q12 * h3, "D66_Nm": q66 * h3,
            "isotropy_check_D66_over_(D11-D12)/2": q66 / (0.5 * (q11 - q12))}


def anisotropic_ring_average(r: float, a: float, d_a: float, d_b: float,
                             k: float, load: float) -> float:
    """Angular average of the patch-loaded Green's function of a cubic plate.

    ``w(r) = P/(2 pi) * int_0^inf s ds J0(s r) * 2 J1(a s)/(a s)
              / sqrt((D_a s^4 + k)(D_b s^4 + k))``

    (the ring average over the load direction is exact: only the zeroth
    harmonic of ``1/Den(s, phi)`` survives the average over the ring)

    with ``D_a = D11`` and ``D_b = (D11 + D12 + 2 D66)/2`` (the angular average
    of the reciprocal of the anisotropic symbol, ``int dphi/(A - C sin^2 2phi)
    = pi / sqrt(A (A + |C|))``).
    """
    def integrand(s: float) -> float:
        if s == 0.0:
            return 0.0
        patch = 2.0 * j1(a * s) / (a * s)
        return s * j0(r * s) * patch / math.sqrt((d_a * s ** 4 + k) * (d_b * s ** 4 + k))
    val, _ = quad(integrand, 0.0, 60.0, limit=4000, epsabs=0.0, epsrel=1e-11)
    return val / (2.0 * math.pi) * load


def isotropic_ring_average(r: float, a: float, d: float, k: float,
                           load: float) -> float:
    def integrand(s: float) -> float:
        if s == 0.0:
            return 0.0
        patch = 2.0 * j1(a * s) / (a * s)
        return s * j0(r * s) * patch / (d * s ** 4 + k)
    val, _ = quad(integrand, 0.0, 60.0, limit=4000, epsabs=0.0, epsrel=1e-11)
    return val / (2.0 * math.pi) * load


def main() -> dict:
    D = pof.plate_rigidity(E_ICE, H, NU)
    k = pof.foundation_modulus(RHO_W, G)
    l = pof.characteristic_length(D, k)
    a = A_OVER_L * l
    d_lattice = H / 2.0
    c = lattice_constants(d_lattice)
    tensor = plate_rigidity_tensor(c, H)

    # reference (isotropic) probes from the same quadrature, for consistency
    ref_w_l = isotropic_ring_average(l, a, D, k, P_LOAD)
    ref_w_h = isotropic_ring_average(0.5 * l, a, D, k, P_LOAD)

    # finite-thickness stiffness excess measured by DEM-ICE-PLATE-BENDING-MOMENT
    # (h/d = 2: 2.3x too stiff; h/d = 20: 1.10x), interpolated as a power law
    measured = {2.0: 2.3, 20.0: 1.0 / (1.0 - 0.0919)}
    p_exp = math.log((measured[2.0] - 1.0) / (measured[20.0] - 1.0)) / math.log(10.0)

    rows = []
    for h_over_d in (2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 1.0e6):
        excess = 1.0 + (measured[2.0] - 1.0) * (2.0 / h_over_d) ** p_exp
        d_a = tensor["D11_Nm"] * excess
        d_b = 0.5 * (tensor["D11_Nm"] + tensor["D12_Nm"]
                     + 2.0 * tensor["D66_Nm"]) * excess
        w_l = anisotropic_ring_average(l, a, d_a, d_b, k, P_LOAD)
        w_h = anisotropic_ring_average(0.5 * l, a, d_a, d_b, k, P_LOAD)
        d = H / h_over_d
        radius = 4.0 * l
        rows.append({
            "h_over_d": h_over_d,
            "particle_diameter_m": d,
            "bending_stiffness_excess": excess,
            "predicted_w_at_r_l": w_l,
            "predicted_w_at_r_half_l": w_h,
            "predicted_shape_ratio": w_h / w_l,
            "rel_error_w_at_r_l": abs(w_l - ref_w_l) / ref_w_l,
            "rel_error_w_at_r_half_l": abs(w_h - ref_w_h) / ref_w_h,
            "rel_error_shape_ratio": abs(w_h / w_l - ref_w_h / ref_w_l) / (ref_w_h / ref_w_l),
            "particles_full_disc_4l": math.pi * radius ** 2 * H / d ** 3,
            "particles_quarter_model_4l": math.pi * radius ** 2 * H / d ** 3 / 4.0,
        })

    out = {
        "case": "DEM-ICE-PLATE-WINKLER",
        "derived": {"D_Nm": D, "k_N_per_m3": k, "l_m": l, "a_m": a},
        "lattice_constants_at_d": {"d_m": d_lattice, **c},
        "plate_rigidity_tensor_001": tensor,
        "isotropic_reference": {"w_at_r_l": ref_w_l, "w_at_r_half_l": ref_w_h,
                                "shape_ratio": ref_w_h / ref_w_l},
        "beam_benchmark_stiffness_excess": {"measured": measured,
                                            "power_law_exponent": p_exp},
        "predictions": rows,
        "cost_at_design_sheet_resolution": {
            "h_over_d": 20.0,
            "particles_full_disc_4l": next(r["particles_full_disc_4l"]
                                           for r in rows if r["h_over_d"] == 20.0),
            "note": "design sheet budgets ~2e4 particles; the geometry it "
                    "specifies needs five orders of magnitude more",
        },
    }
    path = HERE / "dem_route_feasibility.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"written {path}")
    return out


if __name__ == "__main__":
    main()
