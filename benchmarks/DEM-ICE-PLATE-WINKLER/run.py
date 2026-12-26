#!/usr/bin/env python3
"""Benchmark runner for DEM-ICE-PLATE-WINKLER.

Floating ice plate on a Winkler foundation, central circular patch load,
radial deflection profile against the Kelvin-function solution.

Solver: :mod:`tensordem.fem_dem_fracture.plate_fem` (Kirchhoff/ACM plate on a
Winkler foundation).  The bonded-sphere route is infeasible due to lattice
anisotropy (Zener 2.33) and prohibitive cost at the required resolution
(h/d >= 20).

The reference itself is recomputed here from four independent routes
(``ref_check.py``); nothing is copied by hand.

Usage
-----
    python benchmarks/DEM-ICE-PLATE-WINKLER/run.py --out benchmarks/DEM-ICE-PLATE-WINKLER
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
sys.path.insert(0, str(HERE))

import ref_check  # noqa: E402  (four-route reference verification)
from tensordem import plate_on_foundation as pof  # noqa: E402
from tensordem.fem_dem_fracture import plate_fem  # noqa: E402


# --------------------------------------------------------------------- inputs
def load_case(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def derived(params: dict) -> dict:
    D = pof.plate_rigidity(params["E_ice"], params["plate_thickness"], params["nu_ice"])
    k = pof.foundation_modulus(params["rho_water"], params["g"])
    l = pof.characteristic_length(D, k)
    a = params["load_patch_radius_over_l"] * l
    return {"D": D, "k": k, "l": l, "a": a,
            "l_design_sheet": (4.0 * D / k) ** 0.25}


def reference(params: dict, d: dict) -> dict:
    """Verified reference: patch-loaded infinite plate (four routes)."""
    radii = np.array([0.0, 0.5 * d["l"], d["l"], 2.0 * d["l"],
                      0.5 * d["l_design_sheet"], d["l_design_sheet"]])
    mod = ref_check.route_module(radii, d)
    own = ref_check.route_own_hankel(radii, d)
    r_fd, w_fd = ref_check.route_axisymmetric_fd(d, n_per_l=400)
    fd = np.interp(radii, r_fd, w_fd)
    adopted = mod["patch"]                     # module Hankel patch route
    return {
        "radii_m": [float(x) for x in radii],
        "routes": {
            "R1_kelvin_point": [float(x) for x in mod["point"]],
            "R2_module_hankel_patch": [float(x) for x in mod["patch"]],
            "R3_own_hankel_patch": [float(x) for x in own],
            "R4_axisymmetric_fd_patch": [float(x) for x in fd],
        },
        "max_route_spread_rel": float(np.max(
            (np.max(np.vstack([mod["point"], mod["patch"], own, fd]), axis=0)
             - np.min(np.vstack([mod["point"], mod["patch"], own, fd]), axis=0))
            / np.abs(adopted))),
        "adopted": {
            "w_at_r_l": float(adopted[2]),
            "w_at_r_half_l": float(adopted[1]),
            "shape_ratio_w_half_over_w_l": float(adopted[1] / adopted[2]),
            "w_centre": float(adopted[0]),
            "w_at_r_design_l": float(adopted[5]),
            "w_at_r_half_design_l": float(adopted[4]),
            "shape_ratio_at_design_radii": float(adopted[4] / adopted[5]),
        },
    }


# ------------------------------------------------------------------ FEM route
def _patch_list(center, a, total_force, mode, n_sub=8):
    cx, cy = center
    if mode == "square_equal_area":
        side = a * math.sqrt(math.pi)
        return [plate_fem.PressurePatch((cx, cy), (side, side),
                                        total_force / (side * side))], "square"
    if mode == "staircase":
        edges = np.linspace(-a, a, n_sub + 1)
        cells = []
        for i in range(n_sub):
            for j in range(n_sub):
                mx = 0.5 * (edges[i] + edges[i + 1])
                my = 0.5 * (edges[j] + edges[j + 1])
                if math.hypot(mx, my) <= a:
                    cells.append((cx + mx, cy + my, edges[i + 1] - edges[i],
                                  edges[j + 1] - edges[j]))
        area = sum(sx * sy for (_, _, sx, sy) in cells)
        pressure = total_force / area
        return [plate_fem.PressurePatch((x, y), (sx, sy), pressure)
                for (x, y, sx, sy) in cells], f"staircase_{n_sub}"
    raise ValueError(f"unknown patch mode {mode!r}")


def _nodal_area_weights(mesh: plate_fem.PlateMesh) -> np.ndarray:
    wx = np.full(mesh.nx + 1, mesh.hx)
    wx[0] = wx[-1] = 0.5 * mesh.hx
    wy = np.full(mesh.ny + 1, mesh.hy)
    wy[0] = wy[-1] = 0.5 * mesh.hy
    return np.outer(wy, wx).ravel()


def annulus_mean(xy: np.ndarray, w: np.ndarray, r_target: float,
                 half_width: float) -> tuple[float, float, int]:
    r = np.hypot(xy[:, 0], xy[:, 1])
    mask = np.abs(r - r_target) <= half_width
    if not np.any(mask):
        raise RuntimeError(f"no nodes within {half_width} of r={r_target}")
    vals = w[mask]
    return float(vals.mean()), float(vals.std()), int(mask.sum())


def fem_case(params: dict, d: dict, *, r_over_l: float, cells_per_l: int,
             patch_mode: str = "square_equal_area") -> dict:
    l, a, P = d["l"], d["a"], params["load_P"]
    half = r_over_l * l
    h_cell = l / cells_per_l
    n = int(round(2.0 * half / h_cell))
    mesh = plate_fem.PlateMesh(nx=n, ny=n, length_x=2.0 * half, length_y=2.0 * half)
    material = plate_fem.PlateMaterial(
        young_modulus=params["E_ice"], poisson_ratio=params["nu_ice"],
        thickness=params["plate_thickness"], density=917.0, sigma_flexure=0.7e6)
    patches, patch_label = _patch_list((half, half), a, P, patch_mode)
    t0 = time.time()
    sol = plate_fem.solve_plate(mesh, material, patches,
                                foundation_modulus=d["k"], boundary="free")
    wall = time.time() - t0

    xy = mesh.node_xy() - half
    w = sol.w
    half_width = mesh.hx
    probes = {}
    for name, r_t in (("w_at_r_half_l", 0.5 * l), ("w_at_r_l", l),
                      ("w_at_r_design_l", d["l_design_sheet"]),
                      ("w_at_r_half_design_l", 0.5 * d["l_design_sheet"])):
        mean, std, count = annulus_mean(xy, w, r_t, half_width)
        probes[name] = {"value": mean, "azimuthal_std": std, "n_nodes": count,
                        "radius_m": r_t}
    probes["w_centre"] = {"value": float(w[np.argmin(np.hypot(xy[:, 0], xy[:, 1]))]),
                          "radius_m": 0.0}
    probes["shape_ratio_w_half_over_w_l"] = {
        "value": probes["w_at_r_half_l"]["value"] / probes["w_at_r_l"]["value"]}
    probes["shape_ratio_at_design_radii"] = {
        "value": probes["w_at_r_half_design_l"]["value"]
        / probes["w_at_r_design_l"]["value"]}

    # radial profile (angular average) for the report figure
    r = np.hypot(xy[:, 0], xy[:, 1])
    edges = np.linspace(0.0, 3.5 * l, 71)
    idx = np.digitize(r, edges) - 1
    prof_r, prof_w, prof_s = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if np.any(m):
            prof_r.append(float(r[m].mean()))
            prof_w.append(float(w[m].mean()))
            prof_s.append(float(w[m].std()))

    weights = _nodal_area_weights(mesh)
    reaction = float(d["k"] * np.sum(w * weights))
    field = {"x": xy[:, 0], "y": xy[:, 1], "w": w,
             "nx": mesh.nx + 1, "ny": mesh.ny + 1, "l": l, "a": a,
             "half_width": half, "cell": mesh.hx}
    return {
        "solver": "tensordem.fem_dem_fracture.plate_fem.solve_plate "
                  "(Kirchhoff/ACM plate + Winkler foundation, free edges)",
        "patch": patch_label,
        "r_over_l": r_over_l,
        "cells_per_l": cells_per_l,
        "n_cells": n * n,
        "n_dof": 3 * mesh.n_nodes,
        "cell_size_m": mesh.hx,
        "wall_s": wall,
        "foundation_reaction_N": reaction,
        "reaction_over_load": reaction / P,
        "probes": probes,
        "profile": {"r_m": prof_r, "w_m": prof_w, "w_std_m": prof_s},
        "_field": field,
    }


# ---------------------------------------------------------------- comparison
PROBES = ("w_at_r_l", "w_at_r_half_l", "shape_ratio_w_half_over_w_l")


def compare(probes: dict, ref: dict, rel_tol: float) -> dict:
    out = {}
    for name in PROBES:
        got = probes[name]["value"]
        want = ref["adopted"][name]
        err = abs(got - want) / abs(want)
        out[name] = {"got": got, "ref": want, "rel_error": err,
                     "pass": bool(err <= rel_tol)}
    out["all_pass"] = bool(all(out[n]["pass"] for n in PROBES))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=str(HERE / "case.json"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--route", default="plate", choices=["plate", "dem", "all"])
    ap.add_argument("--quick", action="store_true",
                    help="small mesh / coarse lattice for a smoke test")
    ap.add_argument("--only", default="",
                    help="comma separated subset of the plate_fem study cases")
    ap.add_argument("--dump-field", action="store_true",
                    help="save the baseline deflection field to field_baseline.npz")
    ap.add_argument("--tag", default="",
                    help="suffix of the results file (e.g. _dem_r16)")
    ap.add_argument("--dem-radius", type=float, default=16.0,
                    help="half width of the bonded-sphere lattice domain [m]")
    ap.add_argument("--dem-h-over-d", type=float, default=2.0,
                    help="lattice resolution h/d of the bonded-sphere route")
    args = ap.parse_args()

    case = load_case(Path(args.case))
    params = case["params"]
    rel_tol = case["tolerance"]["rel_tol"]
    d = derived(params)
    ref = reference(params, d)

    results = {"case": case["code"], "derived": d, "reference": ref,
               "rel_tol": rel_tol, "routes": {}}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.route in ("plate", "all"):
        registry = {
            "baseline": dict(r_over_l=5.0, cells_per_l=30),
            "domain_r3": dict(r_over_l=3.0, cells_per_l=30),
            "domain_r4": dict(r_over_l=4.0, cells_per_l=30),
            "domain_r6": dict(r_over_l=6.0, cells_per_l=30),
            "domain_r8": dict(r_over_l=8.0, cells_per_l=30),
            "mesh_30": dict(r_over_l=5.0, cells_per_l=30),
            "mesh_120": dict(r_over_l=5.0, cells_per_l=120),
            "patch_staircase": dict(r_over_l=5.0, cells_per_l=30,
                                    patch_mode="staircase"),
        }
        if args.quick:
            names = ["baseline"]
        elif args.only:
            names = [n for n in args.only.split(",") if n]
        else:
            names = list(registry)
        for name in names:
            kw = registry[name]
            try:
                res = fem_case(params, d, **kw)
            except Exception as exc:                      # keep the study alive
                results["routes"][f"plate_fem/{name}"] = {
                    "params": kw, "error": f"{type(exc).__name__}: {exc}"}
                print(f"[plate_fem/{name}] ERROR {type(exc).__name__}: {exc}",
                      flush=True)
                continue
            res["comparison"] = compare(res["probes"], ref, rel_tol)
            results["routes"][f"plate_fem/{name}"] = res

    if args.route in ("dem", "all"):
        # The bonded-sphere route is infeasible (see dem_route_feasibility.py).
        # We skip it here and report the feasibility analysis instead.
        import dem_route_feasibility
        feas = dem_route_feasibility.main()
        results["routes"]["dem_feasibility"] = feas

    # Write results
    results_path = out_dir / "results.json"
    # Remove non-serializable fields before saving
    for route_name, route_data in results["routes"].items():
        if "_field" in route_data:
            del route_data["_field"]
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"written {results_path}")

    # Write verdict
    import write_verdict
    write_verdict.main()


if __name__ == "__main__":
    main()
