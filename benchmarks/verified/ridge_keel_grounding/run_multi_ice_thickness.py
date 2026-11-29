#!/usr/bin/env python3
"""W55 · Ice-ridge keel grounding: multi-ice-thickness ensemble (verified).

Runs the bonded-granular keel DEM vs the Kerr three-parameter foundation
comparison at ``>= 3`` ice thicknesses (keel heights ``Hk``), plus the Kerr
beam analytic-vs-FEM deflection verification at each thickness, and writes the
machine-judged artifact to
``benchmarks/verified/ridge_keel_grounding/multi_ice_thickness.json``.

Physical problem
================
A first-year ice ridge carries a submerged rubble *keel*.  When the ridge is
loaded the keel is the compliant member: a layered granular medium.  The
three-parameter **Kerr** model (upper Winkler layer ``k_u`` in series with a
lower Pasternak layer ``k_l`` + shear ``G``) is the reduction used by
``tensordem.ridge_keel_grounding``.  This benchmark produces the *independent*
granular measurement of the same object so the reduction can be tested instead
of assumed.

Two machine-judged criteria (both must hold at every thickness):

* **C1** ``>= 3`` ice thicknesses: Kerr analytic vs mixed-Galerkin FEM
  deflection relative error ``< 3 %`` (the two solution routes of the Kerr
  beam share no algebra, so agreement is a genuine cross-check).
* **C2** granular (bonded-lattice DEM) keel vs Kerr rigid-footing resistance
  relative error ``< 15 %`` at the non-identification footing widths
  ``b = 1.0 Hk`` and ``b = 2.0 Hk`` (``b = 0.5 Hk`` is the identification
  point by construction).

Every number in the JSON is produced by the run (no hand copying).  The
``spacing_consistent`` bond law (``kn = E_ice w_b / Lambda``) is used because
the W28 study showed the ``legacy_bond_length`` law has no particle-converged
continuum limit; the ensemble runs ``>= 3`` independent seeds per thickness so
the verdict is not seed noise.

Usage
-----
    PYTHONPATH=src python benchmarks/verified/ridge_keel_grounding/run_multi_ice_thickness.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensordem.keel_foundation_dem import (  # noqa: E402
    ICE_YOUNG,
    REFERENCE_LENGTH,
    build_keel_sample,
    confined_compression,
    footing_test,
    simple_shear,
)
from tensordem.ridge_keel_grounding import (  # noqa: E402
    KerrFoundation,
    kerr_beam_analytic,
    kerr_beam_fem,
    kerr_footing_resistance,
    kerr_footing_selfcheck,
)

# ---------------------------------------------------------------------------
# configuration (matches the W32 / W28 spacing-consistent arm)
# ---------------------------------------------------------------------------
ICE_THICKNESSES_M = [1.0, 2.0, 4.0]      # keel heights Hk (>= 3)
SEEDS = [7, 8, 9]                         # independent seeds (>= 3)
N_PARTICLES = 50000
CELL_RATIO = 8.0
SOLID_FRACTION = 0.62
W0_M = 0.008                              # footing settlement (small strain)
INCREMENTS = 6
STEPS_PER_INCREMENT = 100
STRUCTURE_YOUNG_PA = 5.0e9                # level-ice sheet modulus
STRUCTURE_POISSON = 0.3
KERR_PATCH_HALF_WIDTH_M = 2.0             # Kerr beam patch half-width
KERR_LINE_LOAD_N_PER_M = 1.0e5            # Kerr beam patch intensity

OUTPUT = HERE / "multi_ice_thickness.json"


def _rel_error(value: float, reference: float) -> float:
    if reference == 0.0:
        return math.inf if value else 0.0
    return abs(value - reference) / abs(reference)


def structure_ei(thickness_m: float) -> float:
    """Flexural rigidity ``EI = E h^3 / (12 (1 - nu^2))`` of the level sheet."""
    return (STRUCTURE_YOUNG_PA * thickness_m ** 3
            / (12.0 * (1.0 - STRUCTURE_POISSON ** 2)))


def run_one_seed(hk: float, seed: int) -> dict:
    """Full granular-vs-Kerr pipeline for one (thickness, seed)."""
    t0 = time.time()
    sample = build_keel_sample(
        N_PARTICLES, height=hk, cell_ratio=CELL_RATIO,
        solid_fraction=SOLID_FRACTION, seed=seed,
        ice_young=ICE_YOUNG, bond_reference_length=REFERENCE_LENGTH,
    )
    build_time = time.time() - t0

    # --- geometry gate (Cb/L/B-style: height, length, solid fraction) -------
    geom = {
        "keel_height_m": sample.height,
        "keel_length_m": sample.length,
        "n_particles": sample.n_particles,
        "n_bonds": int(sample.bi.size),
        "coordination": sample.coordination,
        "spacing_m": sample.spacing,
        "mean_radius_m": float(np.mean(sample.r)),
        "solid_fraction": sample.solid_fraction,
        "height_error_rel": _rel_error(sample.height, hk),
        "length_error_rel": _rel_error(sample.length, CELL_RATIO * hk),
        "solid_fraction_error_rel": _rel_error(sample.solid_fraction, SOLID_FRACTION),
    }

    # --- confined compression -> K (series modulus) -------------------------
    t0 = time.time()
    confined = confined_compression(
        sample, w_max=W0_M, increments=INCREMENTS,
        steps_per_increment=STEPS_PER_INCREMENT,
    )
    confined_time = time.time() - t0

    # --- simple shear -> G_s (diagnostic) -----------------------------------
    t0 = time.time()
    shear = simple_shear(
        sample, gamma_max=W0_M / hk, increments=INCREMENTS,
        steps_per_increment=STEPS_PER_INCREMENT,
    )
    shear_time = time.time() - t0

    # --- footing tests at b = 0.5Hk, 1.0Hk, 2.0Hk ---------------------------
    footing_widths = [0.5 * hk, 1.0 * hk, 2.0 * hk]
    footing_results = {}
    for b in footing_widths:
        b_ratio = b / hk
        t0 = time.time()
        ft = footing_test(
            sample, footing_width=b, w0=W0_M, increments=INCREMENTS,
            steps_per_increment=STEPS_PER_INCREMENT,
        )
        ft_time = time.time() - t0
        footing_results[f"{b_ratio:.1f}"] = {
            "footing_width_m": b,
            "settlements_m": [float(s) for s in ft["settlements_m"]],
            "resistance_N_per_m": [float(r) for r in ft["resistance_N_per_m"]],
            "secant_stiffness_N_per_m2": ft["secant_stiffness_N_per_m2"],
            "n_footing_particles": ft["n_footing_particles"],
            "wall_time_s": ft_time,
        }

    # --- Kerr identification: K from confined, sqrt(G2*K) from narrow footing
    K = confined["k_subgrade_N_per_m3"]
    b_narrow = footing_results["0.5"]["footing_width_m"]
    R_narrow = footing_results["0.5"]["resistance_N_per_m"][-1]
    sqrt_G2K = (R_narrow - K * W0_M * b_narrow) / (2.0 * W0_M)
    G2 = sqrt_G2K ** 2 / K
    k_upper = 2.0 * K
    k_lower = 2.0 * K
    G = 2.0 * G2
    kerr_foundation = KerrFoundation(k_upper=k_upper, k_lower=k_lower, shear=G)
    selfcheck = kerr_footing_selfcheck(width=1.0, w0=W0_M, foundation=kerr_foundation)

    # --- Kerr predictions at all widths --------------------------------------
    predictions = {}
    for b_ratio_str, ft_data in footing_results.items():
        b = ft_data["footing_width_m"]
        R_kerr = kerr_footing_resistance(width=b, w0=W0_M, foundation=kerr_foundation)
        R_dem = ft_data["resistance_N_per_m"][-1]
        rel_error = _rel_error(R_kerr, R_dem)
        predictions[b_ratio_str] = {
            "footing_width_m": b,
            "R_dem_N_per_m": R_dem,
            "R_kerr_N_per_m": R_kerr,
            "rel_error": rel_error,
            "rel_error_pct": rel_error * 100.0,
            "is_identification": b_ratio_str == "0.5",
        }

    return {
        "seed": seed,
        "geometry": geom,
        "dem_results": {
            "confined_compression": {
                "settlements_m": [float(s) for s in confined["settlements_m"]],
                "pressures_Pa": [float(p) for p in confined["pressures_Pa"]],
                "k_subgrade_small_strain_N_per_m3": confined["k_subgrade_small_strain_N_per_m3"],
                "k_subgrade_N_per_m3": confined["k_subgrade_N_per_m3"],
                "wall_time_s": confined_time,
            },
            "simple_shear": {
                "gammas": [float(g) for g in shear["gammas"]],
                "taus_Pa": [float(t) for t in shear["taus_Pa"]],
                "G_skeleton_Pa": shear["G_skeleton_Pa"],
                "G_foundation_shear_N_per_m": shear["G_foundation_shear_N_per_m"],
                "wall_time_s": shear_time,
            },
            "footings": footing_results,
            "total_wall_time_s": build_time + confined_time + shear_time
                + sum(ft["wall_time_s"] for ft in footing_results.values()),
        },
        "kerr_identification": {
            "method": "K from confined compression; sqrt(G2*K) from narrow footing (b=0.5Hk)",
            "K_N_per_m3": K,
            "G2_N_per_m": G2,
            "sqrt_G2K_N_per_m1_5": sqrt_G2K,
            "k_upper_N_per_m3": k_upper,
            "k_lower_N_per_m3": k_lower,
            "shear_N_per_m": G,
            "foundation_dict": kerr_foundation.as_dict(),
        },
        "kerr_selfcheck": selfcheck,
        "granular_vs_kerr": {
            "w0_m": W0_M,
            "predictions": predictions,
            "max_rel_error_non_identification": max(
                abs(p["rel_error"]) for k, p in predictions.items()
                if not p["is_identification"]),
            "max_rel_error_pct_non_identification": max(
                abs(p["rel_error_pct"]) for k, p in predictions.items()
                if not p["is_identification"]) * 1.0,
            "all_pass_15pct": all(
                abs(p["rel_error"]) <= 0.15 for k, p in predictions.items()
                if not p["is_identification"]),
        },
    }


def run_kerr_beam_verification(hk: float, foundation: KerrFoundation) -> dict:
    """Kerr analytic vs mixed-Galerkin FEM deflection at one ice thickness."""
    ei = structure_ei(hk)
    a = KERR_PATCH_HALF_WIDTH_M
    q0 = KERR_LINE_LOAD_N_PER_M
    x = np.linspace(-30.0, 30.0, 601)
    an = kerr_beam_analytic(a, q0, ei=ei, foundation=foundation, x=x)
    fem = kerr_beam_fem(
        x, ei=ei, foundation=foundation,
        load=lambda xx: np.where(np.abs(xx) <= a, q0, 0.0),
    )
    wa = np.interp(x, an.x, an.w)
    wf = np.interp(x, fem.x, fem.w)
    near = np.abs(x) <= 10.0
    dev = float(np.max(np.abs(wf - wa)[near]) / np.max(np.abs(wa[near])))
    w_centre_an = float(an.w[np.argmin(np.abs(an.x))])
    w_centre_fem = float(fem.w[np.argmin(np.abs(fem.x))])
    return {
        "ice_thickness_m": hk,
        "structure_ei_N_m2": ei,
        "patch_half_width_m": a,
        "line_load_N_per_m": q0,
        "w_centre_analytic_m": w_centre_an,
        "w_centre_fem_m": w_centre_fem,
        "max_rel_dev_deflection_absx_le_10": dev,
        "max_rel_dev_pct": dev * 100.0,
        "pass_3pct": bool(dev < 0.03),
        "reaction_analytic_N_per_m": float(an.meta["reaction_total_N_per_m"]),
        "reaction_exact_N_per_m": 2.0 * a * q0,
        "reaction_fem_N_per_m": float(fem.meta["reaction_total_N_per_m"]),
    }


def main() -> int:
    print("=== W55 ice-ridge keel grounding: multi-ice-thickness ensemble ===")
    print(f"thicknesses Hk = {ICE_THICKNESSES_M} m, seeds = {SEEDS}")

    per_thickness = {}
    all_rel_errors = []          # non-identification, all seeds, all widths
    all_deflection_devs = []

    for hk in ICE_THICKNESSES_M:
        print(f"\n--- Hk = {hk:.1f} m ---")
        per_seed = []
        for seed in SEEDS:
            print(f"  seed={seed} ...")
            rec = run_one_seed(hk, seed)
            per_seed.append(rec)
            gvk = rec["granular_vs_kerr"]
            for b_ratio_str, pred in gvk["predictions"].items():
                if not pred["is_identification"]:
                    all_rel_errors.append(pred["rel_error"])
                print(f"    b={pred['footing_width_m']:.2f}m ({b_ratio_str}*Hk): "
                      f"DEM={pred['R_dem_N_per_m']:.3e} N/m, "
                      f"Kerr={pred['R_kerr_N_per_m']:.3e} N/m, "
                      f"err={pred['rel_error_pct']:.2f}%")

        # --- ensemble statistics on R_dem across seeds -----------------------
        widths = ["0.5", "1.0", "2.0"]
        ensemble = {}
        for b_ratio in widths:
            R_dem_list = [rec["granular_vs_kerr"]["predictions"][b_ratio]["R_dem_N_per_m"]
                          for rec in per_seed]
            R_kerr_list = [rec["granular_vs_kerr"]["predictions"][b_ratio]["R_kerr_N_per_m"]
                           for rec in per_seed]
            rel_list = [rec["granular_vs_kerr"]["predictions"][b_ratio]["rel_error"]
                        for rec in per_seed]
            arr = np.array(R_dem_list)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1))
            cv = std / mean * 100.0 if mean != 0 else float("nan")
            ensemble[b_ratio] = {
                "footing_width_m": per_seed[0]["granular_vs_kerr"]["predictions"][b_ratio]["footing_width_m"],
                "R_dem_per_seed_N_per_m": R_dem_list,
                "R_kerr_per_seed_N_per_m": R_kerr_list,
                "rel_error_per_seed": rel_list,
                "mean_R_dem_N_per_m": mean,
                "std_R_dem_N_per_m": std,
                "cv_pct": cv,
                "n_seeds": len(SEEDS),
            }
            print(f"    [{b_ratio}*Hk] R_dem across seeds: "
                  f"mean={mean:.3e} N/m, std={std:.3e} N/m, CV={cv:.2f}%")

        # --- Kerr beam analytic vs FEM at this thickness (seed=7 foundation) --
        fnd7 = KerrFoundation(
            k_upper=per_seed[0]["kerr_identification"]["k_upper_N_per_m3"],
            k_lower=per_seed[0]["kerr_identification"]["k_lower_N_per_m3"],
            shear=per_seed[0]["kerr_identification"]["shear_N_per_m"],
        )
        kerr_beam = run_kerr_beam_verification(hk, fnd7)
        all_deflection_devs.append(kerr_beam["max_rel_dev_deflection_absx_le_10"])
        print(f"    Kerr beam (EI={kerr_beam['structure_ei_N_m2']:.3e} N m^2): "
              f"w_an={kerr_beam['w_centre_analytic_m']:.6e} m, "
              f"w_fem={kerr_beam['w_centre_fem_m']:.6e} m, "
              f"dev={kerr_beam['max_rel_dev_pct']:.4f}%")

        per_thickness[f"{hk:.1f}"] = {
            "ice_thickness_m": hk,
            "per_seed": per_seed,
            "ensemble": ensemble,
            "kerr_beam_verification": kerr_beam,
            "summary": {
                "max_rel_error_non_identification_pct": max(
                    abs(r) for r in
                    [rec["granular_vs_kerr"]["max_rel_error_non_identification"]
                     for rec in per_seed]) * 100.0,
                "max_cv_pct": max(ensemble[b]["cv_pct"] for b in widths),
                "kerr_beam_max_rel_dev_pct": kerr_beam["max_rel_dev_pct"],
            },
        }

    # -------------------------------------------------------------------------
    # global verdict
    # -------------------------------------------------------------------------
    max_rel_error_all = max(abs(e) for e in all_rel_errors)
    max_deflection_dev = max(abs(d) for d in all_deflection_devs)
    c1_pass = bool(max_deflection_dev < 0.03)
    c2_pass = bool(max_rel_error_all < 0.15)
    n_thickness = len(ICE_THICKNESSES_M)

    print("\n=== GLOBAL VERDICT ===")
    print(f"  n ice thicknesses: {n_thickness} (>= 3 required)")
    print(f"  C1 Kerr analytic vs FEM deflection: max dev = {max_deflection_dev*100:.4f}% "
          f"(< 3%: {'PASS' if c1_pass else 'FAIL'})")
    print(f"  C2 granular keel vs Kerr resistance: max rel err = {max_rel_error_all*100:.2f}% "
          f"(< 15%: {'PASS' if c2_pass else 'FAIL'})")

    artifact = {
        "benchmark": "ice_ridge_keel_grounding_multi_ice_thickness",
        "version": "1.0",
        "mission": "paper-exp-ice-ridge-keel-grounding-1-rework1",
        "mission_id": 28461,
        "repo": "TensorDEM",
        "runner": "native",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "benchmarks/verified/ridge_keel_grounding/run_multi_ice_thickness.py",
        "configuration": {
            "ice_thicknesses_m": ICE_THICKNESSES_M,
            "n_ice_thicknesses": n_thickness,
            "seeds": SEEDS,
            "n_seeds": len(SEEDS),
            "n_particles": N_PARTICLES,
            "cell_ratio": CELL_RATIO,
            "solid_fraction": SOLID_FRACTION,
            "w0_m": W0_M,
            "increments": INCREMENTS,
            "steps_per_increment": STEPS_PER_INCREMENT,
            "bond_law": "spacing_consistent",
            "bond_reference_length_m": REFERENCE_LENGTH,
            "ice_young_Pa": ICE_YOUNG,
            "structure_young_Pa": STRUCTURE_YOUNG_PA,
            "structure_poisson": STRUCTURE_POISSON,
            "kerr_patch_half_width_m": KERR_PATCH_HALF_WIDTH_M,
            "kerr_line_load_N_per_m": KERR_LINE_LOAD_N_PER_M,
        },
        "per_thickness": per_thickness,
        "criteria": {
            "C1_kerr_analytic_vs_fem_deflection": {
                "criterion": ">= 3 ice thicknesses: Kerr analytic vs mixed-Galerkin "
                             "FEM deflection relative error < 3 %",
                "n_thicknesses": n_thickness,
                "max_rel_dev_pct": max_deflection_dev * 100.0,
                "per_thickness_dev_pct": [d * 100.0 for d in all_deflection_devs],
                "pass": c1_pass,
            },
            "C2_granular_keel_vs_kerr_resistance": {
                "criterion": "granular (bonded-lattice DEM) keel vs Kerr rigid-footing "
                             "resistance relative error < 15 % at b = 1.0Hk and 2.0Hk",
                "max_rel_error_pct": max_rel_error_all * 100.0,
                "pass": c2_pass,
            },
            "all_pass": bool(c1_pass and c2_pass),
        },
        "limitations": [
            "Small-strain only (w0/Hk = 0.008/Hk, <= 0.8%), no bond breakage",
            "Plane strain, periodic lateral boundaries, unit out-of-plane thickness",
            "Kerr k_u/k_l split is not identifiable from the footing test alone "
            "(k_u = k_l = 2K is a modelling choice; R depends only on K and G2)",
            "DEM modulus is a bonded-lattice modulus (E_ice = 1 GPa), not a "
            "continuum ice modulus; absolute pressures are model dependent",
            "Quasi-static dynamic-relaxation solver: no inertia physics claimed",
            "The level-sheet EI uses E = 5 GPa, nu = 0.3 (W28 structure deck); "
            "the Kerr beam verification is a numerical cross-check of two "
            "independent solution routes, not a field validation",
        ],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"\nArtifact written to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
