"""N04 verification surface: DEM straight-ahead broken-ice ice resistance.

Campaign node P464-W3-N04.  This module assembles the *verification surface*
on top of the already-validated direct-navigation transit runner
(:mod:`tensordem.broken_ice_resistance.simulate`):

``lindqvist_anchor``
    The campaign-designated analytic anchor
    ``R_ice_Lindqvist = f(h, V, ship_params)``: the three-component Lindqvist
    formula (crushing + bending + submersion) plus the quadratic added drag,
    evaluated for the case's ice state and the same transport hull the DEM
    uses (L = 105 m, B = 26 m, T = 8 m, entry 18 deg).  Lindqvist is a
    *level-ice* (intact sheet) formula, so for a 60 %-concentration broken
    field it is an upper bound; it is used here as the magnitude/trend anchor
    exactly as the campaign node prescribes, and the like-for-like broken-ice
    closed form is reported alongside as a diagnostic.

``energy_ledger``
    The energy bookkeeping of the ice subsystem over the steady window:

        W_in      = integral R_ice * V dt   (work the ship does on the ice)
        W_drag    = integral P_drag dt      (water drag on the entrained floes)
        W_fric    = integral P_fric dt      (hull-ice Coulomb friction heat)
        dKE       = KE(t1) - KE(t0)         (field kinetic-energy change)

    with the closure residual

        residual = |W_in - W_drag - W_fric - dKE| / W_in

    which must stay below 10 % for the ledger to close.  All four terms are
    computed independently from the recorded state series (no term is defined
    as the closure of the others).  Floe-floe tangential dissipation is not
    recorded separately and therefore leaks into the residual; the 10 %
    tolerance absorbs it (it is a small share of the hull-ice input power).

``sweep_grid`` / ``run_sweep_case``
    The 30-condition parameter sweep h in {0.3, 0.5, 0.8, 1.0, 1.5} m x
    V in {1, 2, 3, 4, 5, 6} m/s, the reference condition (V = 3 m/s,
    h = 0.5 m) and the negative control C = 0 -> R_ice = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from ..ice_resistance_scaling import ShipCase, broken_ice_anchor
from ..level_ice.formula import TRANSPORT, IceState, lindqvist_components
from .ledger import MATERIAL, CaseSpec, ledger_sha256
from .simulate import CaseResult, run_case

#: Campaign sweep grid (P464-W3-N04).
SWEEP_THICKNESSES_M: tuple[float, ...] = (0.3, 0.5, 0.8, 1.0, 1.5)
SWEEP_SPEEDS_M_S: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

#: Reference condition of the campaign node.
REFERENCE_SPEED_M_S = 3.0
REFERENCE_THICKNESS_M = 0.5

#: Energy-ledger closure tolerance (campaign criterion).
ENERGY_LEDGER_TOLERANCE = 0.10

#: DEM-vs-Lindqvist acceptance tolerance (campaign criterion).
LINDQVIST_TOLERANCE = 0.15


def lindqvist_anchor(spec: CaseSpec) -> dict[str, Any]:
    """R_ice_Lindqvist = f(h, V, ship_params) for one sweep case.

    Returns the full component breakdown (crushing / bending / submersion /
    added drag) in N and kN, the provenance hash and the anchor's role.
    The anchor is independent of the ice concentration C: it is a level-ice
    (intact sheet) formula and therefore an upper bound for a broken field.
    """
    ice = IceState(
        thickness_m=spec.thickness_m,
        compressive_strength_pa=spec.compressive_strength_pa,
        flexural_strength_pa=MATERIAL["flexural_strength_pa"],
        elastic_modulus_pa=MATERIAL["elastic_modulus_pa"],
        density_kg_m3=MATERIAL["ice_density_kg_m3"],
    )
    hull = TRANSPORT
    payload = lindqvist_components(
        ice, hull, spec.speed_m_s,
        water_density_kg_m3=MATERIAL["water_density_kg_m3"],
        gravity_m_s2=MATERIAL["gravity_m_s2"],
    )
    payload["R_ice_Lindqvist_kN"] = payload["total_N"] / 1e3
    payload["role"] = (
        "level-ice (intact sheet) Lindqvist anchor; upper bound for a "
        "broken field, campaign-designated magnitude/trend reference"
    )
    return payload


def broken_ice_closed_form_anchor(spec: CaseSpec) -> dict[str, Any]:
    """Like-for-like broken-ice closed-form anchor (diagnostic only)."""
    ship = ShipCase(
        length_m=TRANSPORT.length_m, beam_m=TRANSPORT.beam_m,
        draught_m=TRANSPORT.draught_m, speed_m_s=spec.speed_m_s,
        thickness_m=spec.thickness_m, concentration=spec.concentration,
        entry_angle_deg=TRANSPORT.entry_angle_deg,
        stem_angle_deg=TRANSPORT.stem_angle_deg,
    )
    payload = broken_ice_anchor(
        ship,
        compressive_strength_pa=spec.compressive_strength_pa,
        flexural_strength_pa=MATERIAL["flexural_strength_pa"],
        elastic_modulus_pa=MATERIAL["elastic_modulus_pa"],
        ice_density_kg_m3=MATERIAL["ice_density_kg_m3"],
        water_density_kg_m3=MATERIAL["water_density_kg_m3"],
        gravity_m_s2=MATERIAL["gravity_m_s2"],
    )
    payload["R_ice_broken_closed_form_kN"] = payload.get(
        "total_N", payload.get("total_kN", 0.0) * 1e3) / 1e3
    return payload


def _steady_window_mask(spec: CaseSpec, times: Sequence[float]) -> list[bool]:
    """Same steady-window rule as :func:`run_case` (ship fully embedded)."""
    stem0 = -1.0 + TRANSPORT.length_m / 2.0  # x_centre(0) of the transit hull
    masks = []
    for t in times:
        stem = stem0 + spec.speed_m_s * t
        masks.append(stem >= TRANSPORT.length_m and stem <= spec.domain_length_m)
    if not any(masks):  # short transit: second half
        half = len(times) // 2
        masks = [i >= half for i in range(len(times))]
    else:
        start = int(spec.steady_fraction * len(times))
        masks = [m and i >= start for i, m in enumerate(masks)]
    return masks


def _trapz(values: Sequence[float], times: Sequence[float]) -> float:
    """Composite trapezoid integral of values over times (both SI)."""
    total = 0.0
    for v0, v1, t0, t1 in zip(values, values[1:], times, times[1:]):
        total += 0.5 * (v0 + v1) * (t1 - t0)
    return total


def energy_ledger(result: CaseResult, spec: CaseSpec) -> dict[str, Any]:
    """Energy bookkeeping of the ice subsystem over the steady window.

    All terms are integrated from the recorded state series (independent
    computations); the residual is the closure check, not a definition.
    """
    series = result.series
    times = [r["time_s"] for r in series]
    mask = _steady_window_mask(spec, times)
    idx = [i for i, m in enumerate(mask) if m]
    if len(idx) < 3:  # pragma: no cover - defensive
        idx = list(range(len(times)))
    t = [times[i] for i in idx]
    r_kN = [series[i]["resistance_kN"] for i in idx]
    p_drag_kW = [series[i]["drag_power_kW"] for i in idx]
    p_fric_kW = [series[i].get("friction_power_kW", 0.0) for i in idx]
    ke_kJ = [series[i]["kinetic_energy_kJ"] for i in idx]

    v = spec.speed_m_s
    w_in_kJ = _trapz([r * v for r in r_kN], t)          # ship work on the ice
    w_drag_kJ = _trapz(p_drag_kW, t)                     # water-drag dissipation
    w_fric_kJ = _trapz(p_fric_kW, t)                     # hull-ice friction heat
    dke_kJ = ke_kJ[-1] - ke_kJ[0]                         # field KE change

    residual_kJ = w_in_kJ - w_drag_kJ - w_fric_kJ - dke_kJ
    residual_frac = abs(residual_kJ) / w_in_kJ if w_in_kJ > 0.0 else 0.0
    return {
        "window_s": (t[0], t[-1]),
        "W_thrust_kJ": w_in_kJ,        # thrust work transferred to the ice
        "W_ice_kJ": w_in_kJ,           # work against the ice resistance
        "W_drag_kJ": w_drag_kJ,
        "W_friction_kJ": w_fric_kJ,
        "dKE_kJ": dke_kJ,
        "residual_kJ": residual_kJ,
        "residual_frac": residual_frac,
        "tolerance": ENERGY_LEDGER_TOLERANCE,
        "closed": bool(residual_frac < ENERGY_LEDGER_TOLERANCE),
    }


def relative_error_pct(dem_kN: float, anchor_kN: float) -> float:
    """Signed relative error of the DEM result against an anchor, in %."""
    if anchor_kN == 0.0:
        return 0.0 if dem_kN == 0.0 else math.inf
    return 100.0 * (dem_kN - anchor_kN) / anchor_kN


def sweep_grid() -> list[CaseSpec]:
    """The 30 campaign conditions: 5 thicknesses x 6 speeds."""
    specs = []
    for h in SWEEP_THICKNESSES_M:
        for v in SWEEP_SPEEDS_M_S:
            specs.append(CaseSpec(
                name=f"h{h:g}_v{v:g}",
                thickness_m=h,
                speed_m_s=v,
                concentration=0.6,
            ))
    return specs


def negative_control_spec() -> CaseSpec:
    """C = 0 field-free control: one unreachable micro floe."""
    return CaseSpec(
        name="negative_control_C0",
        concentration=0.0,
        thickness_m=REFERENCE_THICKNESS_M,
        speed_m_s=REFERENCE_SPEED_M_S,
        null_field=True,
    )


def run_sweep_case(spec: CaseSpec, *, dtype=None) -> dict[str, Any]:
    """One full verification-surface case: DEM + anchors + ledger + errors."""
    import torch

    result = run_case(spec, dtype=dtype or torch.float64)
    anchor = lindqvist_anchor(spec)
    ledger = energy_ledger(result, spec)
    dem_kN = result.mean_kN
    lindqvist_kN = anchor["R_ice_Lindqvist_kN"]
    err_lindqvist = relative_error_pct(dem_kN, lindqvist_kN)
    payload = {
        "spec": spec.as_dict(),
        "dem": {
            "R_ice_DEM_kN": dem_kN,
            "std_kN": result.std_kN,
            "sem_kN": result.sem_kN,
            "peak_kN": result.peak_kN,
            "contact_count_mean": result.contact_count_mean,
            "floe_count": result.floe_count,
            "realised_concentration": result.realised_concentration,
            "steady_window_s": list(result.steady_window_s),
            "simulated_time_s": result.simulated_time_s,
            "steps": result.steps,
            "wall_time_s": result.wall_time_s,
        },
        "lindqvist_anchor": {
            "R_ice_Lindqvist_kN": lindqvist_kN,
            "crushing_kN": anchor["crushing_N"] / 1e3,
            "bending_kN": anchor["bending_N"] / 1e3,
            "submersion_kN": anchor["submersion_N"] / 1e3,
            "added_drag_kN": anchor["added_drag_N"] / 1e3,
            "static_kN": anchor["static_N"] / 1e3,
            "ledger_sha256": anchor["ledger_sha256"],
        },
        "energy_ledger": ledger,
        "verdict": {
            "rel_error_vs_lindqvist_pct": err_lindqvist,
            "abs_error_vs_lindqvist_pct": abs(err_lindqvist),
            "lindqvist_tolerance_pct": 100.0 * LINDQVIST_TOLERANCE,
            "within_lindqvist_tolerance": bool(
                abs(err_lindqvist) <= 100.0 * LINDQVIST_TOLERANCE),
            "energy_ledger_closed": ledger["closed"],
        },
    }
    try:
        closed = broken_ice_closed_form_anchor(spec)
        payload["broken_closed_form_anchor"] = {
            "R_ice_broken_closed_form_kN":
                closed["R_ice_broken_closed_form_kN"],
            "rel_error_vs_broken_closed_form_pct":
                relative_error_pct(dem_kN,
                                   closed["R_ice_broken_closed_form_kN"]),
        }
    except Exception as exc:  # diagnostic only - never fail the case for it
        payload["broken_closed_form_anchor"] = {"error": repr(exc)}
    return payload


def run_negative_control(*, dtype=None) -> dict[str, Any]:
    """C = 0 control: the DEM must report exactly zero ice resistance."""
    import torch

    spec = negative_control_spec()
    result = run_case(spec, dtype=dtype or torch.float64)
    ledger = energy_ledger(result, spec)
    return {
        "spec": spec.as_dict(),
        "R_ice_DEM_kN": result.mean_kN,
        "peak_kN": result.peak_kN,
        "floe_count": result.floe_count,
        "energy_ledger": ledger,
        "verdict": {
            "R_ice_is_zero": bool(abs(result.mean_kN) < 1e-9),
            "peak_is_zero": bool(abs(result.peak_kN) < 1e-9),
        },
    }
