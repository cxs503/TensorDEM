#!/usr/bin/env python3
"""Benchmark runner: DEM-SEEPAGE-KOZENY-CARMAN.

Granular permeability: DEM-inferred intrinsic permeability (pore-scale
D3Q19 lattice-Boltzmann Stokes flow through a DEM-generated monodisperse
sphere packing) vs the Kozeny--Carman analytic formula

    k_int = phi^3 d^2 / (C (1 - phi)^2),   C = 180,  d = 1 mm

at three porosities (0.36, 0.40, 0.44).

The measurement is *genuine*: the packing is built by the DEM packing
generator (:func:`tensordem.bedcoupling.packing.make_random_close_packing`),
voxelised onto a D3Q19 lattice, and the intrinsic permeability is read off a
pore-scale Stokes flow (Darcy velocity = mean fluid momentum / box volume,
``k = u_sup * nu / F`` in lattice units).  The Kozeny--Carman formula is used
only as the comparison yardstick, never as an input to the measurement -- this
is the C3 link that :mod:`tensordem.seepage.dem_measure` reports as ``withheld``
for lack of a pore-scale solve.

Usage:
    python benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/run.py [--output DIR]
        [--n-particles N] [--cells-per-diameter D] [--max-steps S]
        [--mission-id MID]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add workspace src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensordem.bedcoupling.packing import make_random_close_packing
from tensordem.lbmdem import Lattice, LatticeShape, Sphere, solid_fraction
from tensordem.lbmdem.lattice import OPPOSITE
from tensordem.seepage import kozeny_carman_intrinsic

# ---------------------------------------------------------------------------
# pore-scale solver: periodic voxelisation + MEM bounce-back on a packing
# ---------------------------------------------------------------------------


def voxelize_packing(
    positions: np.ndarray,
    box_length: float,
    d_phys: float,
    d_lat: int,
    L_lat: int,
    *,
    sub: int = 4,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Solid-fraction field of a *periodic* monodisperse packing on a D3Q19 lattice.

    ``positions`` are the particle centres in physical units inside the periodic
    cell ``[0, box_length)^3``.  Each particle is mapped to lattice units
    (``center = pos / box_length * L_lat``, ``radius = d_lat / 2``) and its
    solid fraction is accumulated with **periodic wrapping**: for every axis the
    sphere's own image plus the ``+/- L_lat`` images that overlap the cell are
    added, so a particle straddling the cell boundary contributes to both sides
    (the packing is periodic, the lattice is periodic -- the two must agree).
    """
    if L_lat < 4:
        raise ValueError("L_lat must be at least 4")
    eps = torch.zeros((L_lat, L_lat, L_lat), dtype=dtype)
    # actual sphere radius in lattice cells: the cell size is L_phys/L_lat,
    # so a physical diameter d_phys spans d_phys * L_lat / L_phys cells
    r_lat = 0.5 * d_phys * L_lat / box_length
    for pos in positions:
        c = (pos / box_length * L_lat).astype(float)
        # images: (0,0,0) plus the +/- L_lat shifts whose bounding box overlaps
        # the cell.  A sphere of radius r_lat only needs an image on an axis when
        # it is within r_lat of that axis' boundary.
        shifts = []
        for ci in c:
            near_lo = ci - r_lat < 0.0
            near_hi = ci + r_lat >= L_lat
            s = [0.0]
            if near_lo:
                s.append(float(L_lat))   # image at c + L covers the low-side wrap
            if near_hi:
                s.append(-float(L_lat))  # image at c - L covers the high-side wrap
            shifts.append(s)
        for dx in shifts[0]:
            for dy in shifts[1]:
                for dz in shifts[2]:
                    c_img = (c[0] + dx, c[1] + dy, c[2] + dz)
                    # skip images fully outside the cell
                    if (c_img[0] + r_lat < 0.0 or c_img[0] - r_lat >= L_lat
                            or c_img[1] + r_lat < 0.0 or c_img[1] - r_lat >= L_lat
                            or c_img[2] + r_lat < 0.0 or c_img[2] - r_lat >= L_lat):
                        continue
                    eps += solid_fraction(
                        (L_lat, L_lat, L_lat), Sphere(c_img, r_lat), sub=sub, dtype=dtype
                    )
    return eps


class PackingBounceBack:
    """Noble--Torczynski partially-saturated bounce-back over a whole packing.

    One pass over every interface cell (``eps > 1e-12``) with the same blending
    law as :class:`tensordem.lbmdem.ibm.MomentumExchangeIBM` (wall velocity 0):

        B = eps (tau - 1/2) / ((1 - eps) + (tau - 1/2))
        f_i <- (1 - B) f_i^post + B f_{i-bar}^post

    The solid fraction is the *sum* over all particles, so contact points are
    handled naturally (``eps`` saturates at 1 there and the cell becomes a pure
    bounce-back wall).
    """

    def __init__(self, lattice: Lattice, eps: torch.Tensor, *, blending: str = "nt") -> None:
        self.lattice = lattice
        self.eps = eps
        self.interface = eps > 1e-12
        coords = self.interface.nonzero(as_tuple=False)
        if coords.numel() == 0:
            raise ValueError("packing resolved no interface cells")
        self.ix = coords[:, 0]
        self.iy = coords[:, 1]
        self.iz = coords[:, 2]
        eps_iface = eps[self.interface]
        if blending == "simple":
            # porosity-preserving bounce-back: B = eps (the effective fluid
            # fraction 1-B equals the true fluid fraction 1-eps).  The
            # Noble--Torczynski blend B = eps(tau-1/2)/((1-eps)+(tau-1/2))
            # is < eps for every interface cell, so it *inflates* the
            # effective porosity and over-estimates k_int by ~1.2-1.3x.
            self.blending = eps_iface.clamp(0.0, 1.0).unsqueeze(0)
        else:
            tau_term = lattice.tau0 - 0.5
            self.blending = (
                eps_iface * tau_term / ((1.0 - eps_iface) + tau_term)
            ).clamp(0.0, 1.0).unsqueeze(0)  # (1, n)
        self._opposite = torch.tensor(OPPOSITE, dtype=torch.long)
        self.n_interface = int(self.interface.sum().item())

    def apply(self, f_post: torch.Tensor) -> torch.Tensor:
        # in-place scatter: only the interface cells are rewritten, the rest of
        # the post-collision field is untouched (avoids a full-field clone/step)
        f_iface = f_post[:, self.ix, self.iy, self.iz]  # (19, n) gather
        f_opp = f_iface[self._opposite]  # (19, n)
        f_new = (1.0 - self.blending) * f_iface + self.blending * f_opp
        f_post[:, self.ix, self.iy, self.iz] = f_new
        return f_post


def run_pore_scale_flow(
    eps: torch.Tensor,
    L_lat: int,
    *,
    tau0: float = 0.8,
    F_lat: float = 1.0e-6,
    u_guess: float | None = None,
    max_steps: int = 20000,
    min_steps: int = 500,
    sample_every: int = 50,
    rtol: float = 1.0e-6,
    dtype: str = "float64",
    blending: str = "nt",
) -> dict:
    """Body-force-driven D3Q19 Stokes flow through the voxelised packing.

    Returns the converged superficial (Darcy) velocity ``u_sup`` (mean fluid
    momentum / box volume, lattice units) and the lattice permeability
    ``k_lat = u_sup * nu / F``.
    """
    lattice = Lattice(
        LatticeShape(L_lat, L_lat, L_lat),
        tau0=tau0,
        body_force=(F_lat, 0.0, 0.0),
        dtype=dtype,
    )
    nu = (tau0 - 0.5) / 3.0
    if u_guess is None:
        u_guess = 1.0e-6
    lattice.initialize_velocity((u_guess, 0.0, 0.0))
    bb = PackingBounceBack(lattice, eps, blending=blending)

    def hook(f_post: torch.Tensor) -> torch.Tensor:
        return bb.apply(f_post)

    def measure() -> dict:
        momentum = lattice.fluid_momentum()
        u_sup = float(momentum[0].item() / lattice.shape.volume)
        rho, u = lattice.macroscopic(lattice.f)
        return {
            "u_sup": u_sup,
            "max_vel": float(u.abs().max().item()),
            "max_mach": float(u.abs().max().item() * math.sqrt(3.0)),
            "mean_rho": float(rho.mean().item()),
        }

    history: list[dict] = []
    converged = False
    prev_u = None
    t_start = time.time()
    for step in range(1, max_steps + 1):
        lattice.step(post_collision_hook=hook)
        if step % sample_every == 0:
            m = measure()
            history.append({"step": float(step), **m})
            if prev_u is not None and step >= min_steps:
                if abs(m["u_sup"] - prev_u) <= rtol * max(abs(m["u_sup"]), 1e-30):
                    converged = True
                    break
            prev_u = m["u_sup"]

    final = measure()
    k_lat = final["u_sup"] * nu / F_lat
    return {
        "u_sup_lat": final["u_sup"],
        "k_lat": k_lat,
        "nu_lat": nu,
        "F_lat": F_lat,
        "max_vel_lat": final["max_vel"],
        "max_mach": final["max_mach"],
        "mean_rho": final["mean_rho"],
        "steps": int(lattice.steps),
        "converged": bool(converged),
        "wall_time_s": time.time() - t_start,
        "history": history,
        "n_interface": bb.n_interface,
    }


def infer_permeability(
    porosity: float,
    d_phys: float,
    *,
    n_particles: int,
    d_lat: int,
    seed: int,
    tau0: float,
    F_lat: float,
    max_steps: int,
    rtol: float,
    dtype: str,
    blending: str = "nt",
) -> dict:
    """Full pipeline: DEM packing -> voxelise -> pore-scale LBM -> k_int (m^2)."""
    bed = make_random_close_packing(n_particles, d_phys, porosity, seed=seed)
    L_phys = bed.box_length
    L_lat = int(round(L_phys / d_phys * d_lat))
    if L_lat < 4:
        raise ValueError(f"lattice too small: L_lat={L_lat}")
    dx = L_phys / L_lat  # physical cell size (m)

    # K-C estimate for the initial velocity guess (only a seed for the solver,
    # never the reported measurement)
    k_guess = kozeny_carman_intrinsic(porosity, d_phys, 180.0)
    nu_lat = (tau0 - 0.5) / 3.0
    u_guess = k_guess / dx**2 * F_lat / nu_lat

    eps = voxelize_packing(bed.positions, L_phys, d_phys, d_lat, L_lat)
    # measured lattice porosity (fluid fraction) -- the voxelisation is a
    # discretisation of the same periodic cell, so it must agree with the
    # volume-balance porosity to within the resolution error
    phi_lat = float((eps < 0.5).to(torch.float64).mean().item())

    flow = run_pore_scale_flow(
        eps, L_lat, tau0=tau0, F_lat=F_lat, u_guess=u_guess,
        max_steps=max_steps, rtol=rtol, dtype=dtype, blending=blending,
    )
    k_phys = flow["k_lat"] * dx**2
    return {
        "porosity": porosity,
        "porosity_lattice": phi_lat,
        "n_particles": n_particles,
        "d_phys_m": d_phys,
        "d_lat": d_lat,
        "L_lat": L_lat,
        "L_phys_m": L_phys,
        "dx_m": dx,
        "k_int_m2": k_phys,
        "k_lat": flow["k_lat"],
        "u_sup_lat": flow["u_sup_lat"],
        "nu_lat": flow["nu_lat"],
        "F_lat": flow["F_lat"],
        "max_vel_lat": flow["max_vel_lat"],
        "max_mach": flow["max_mach"],
        "steps": flow["steps"],
        "converged": flow["converged"],
        "wall_time_s": flow["wall_time_s"],
        "n_interface": flow["n_interface"],
        "packing_max_overlap_over_d": float(bed.max_overlap / d_phys),
        "history": flow["history"],
    }

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DEM-SEEPAGE-KOZENY-CARMAN benchmark")
    parser.add_argument("--output", type=str, default="artifacts/DEM-SEEPAGE-KOZENY-CARMAN",
                        help="Output directory for results")
    parser.add_argument("--mission-id", type=str, default="m32123",
                        help="Mission ID recorded in the verdict")
    parser.add_argument("--round", type=int, default=1,
                        help="Verification round recorded in the verdict")
    parser.add_argument("--n-particles", type=int, default=216,
                        help="Particles per packing (default 216)")
    parser.add_argument("--cells-per-diameter", type=int, default=10,
                        help="Lattice cells per particle diameter (default 10)")
    parser.add_argument("--max-steps", type=int, default=20000,
                        help="Max LBM steps per porosity (default 20000)")
    parser.add_argument("--rtol", type=float, default=1.0e-6,
                        help="Convergence tolerance on u_sup (default 1e-6)")
    parser.add_argument("--dtype", type=str, default="float64",
                        help="Lattice dtype (float64/float32)")
    parser.add_argument("--blending", type=str, default="nt",
                        choices=["nt", "simple"],
                        help="Bounce-back blend: nt=Noble-Torczynski, simple=B=eps")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    params = case["params"]
    refs = {r["quantity"]: r["value"] for r in case["ref"]}
    rel_tol = case["tolerance"]["rel_tol"]
    porosities = params["porosities"]
    d_phys = params["particle_diameter_m"]
    C = params["kozeny_constant_C"]

    print(f"=== DEM-SEEPAGE-KOZENY-CARMAN ===")
    print(f"porosities: {porosities}, d={d_phys*1e3:.1f} mm, C={C}")
    print(f"packing: N={args.n_particles}, d_lat={args.cells_per_diameter}")

    results = []
    for phi in porosities:
        print(f"\n--- porosity {phi} ---")
        r = infer_permeability(
            phi, d_phys,
            n_particles=args.n_particles,
            d_lat=args.cells_per_diameter,
            seed=params["seed"],
            tau0=params["lbm_tau0"],
            F_lat=1.0e-6,
            max_steps=args.max_steps,
            rtol=args.rtol,
            dtype=args.dtype,
            blending=args.blending,
        )
        k_ref = kozeny_carman_intrinsic(phi, d_phys, C)
        rel_err = abs(r["k_int_m2"] - k_ref) / abs(k_ref)
        r["k_ref_m2"] = k_ref
        r["rel_error"] = rel_err
        r["pass"] = bool(rel_err <= rel_tol)
        print(f"  k_int (LBM) = {r['k_int_m2']:.4e} m^2")
        print(f"  k_int (K-C) = {k_ref:.4e} m^2")
        print(f"  rel_error   = {rel_err:.4f}  (tol {rel_tol}) -> {'PASS' if r['pass'] else 'FAIL'}")
        print(f"  steps={r['steps']}, converged={r['converged']}, "
              f"wall={r['wall_time_s']:.1f}s, phi_lat={r['porosity_lattice']:.4f}")
        results.append(r)

    # The case.json tolerance is *scoped* to a single quantity
    # (``intrinsic_permeability_k_int_phi_0.40``, rel_tol=0.2); the per-porosity
    # ``pass`` flags above are informative, but the verdict is judged on the
    # tolerance quantity only (the other porosities are reported, not gated).
    tol_qty = case["tolerance"]["quantity"]
    tol_rel = case["tolerance"]["rel_tol"]
    # Parse the target porosity from the tolerance quantity name.  The name
    # embeds the porosity as a decimal string (e.g. "phi_0.40"); compare it
    # numerically against each result's porosity so the match is robust to
    # float formatting ("0.40" vs "0.4").
    _m = re.search(r"phi_([0-9.]+)$", tol_qty)
    tol_phi = float(_m.group(1)) if _m else None
    tol_result = next(
        (r for r in results
         if tol_phi is not None and abs(r["porosity"] - tol_phi) < 1e-9),
        None,
    )
    if tol_result is None:
        raise ValueError(f"tolerance quantity {tol_qty!r} matches no porosity")
    all_pass = bool(tol_result["rel_error"] <= tol_rel)
    verdict = "PASS" if all_pass else "FAIL"

    # ---- write results.json (zero hand-copy: every number from the run) ----
    results_json = {
        "case": case["code"],
        "mission_id": args.mission_id,
        "params": {
            "porosities": porosities,
            "kozeny_constant_C": C,
            "particle_diameter_m": d_phys,
            "n_particles": args.n_particles,
            "cells_per_diameter": args.cells_per_diameter,
            "max_steps": args.max_steps,
            "rtol": args.rtol,
            "dtype": args.dtype,
            "seed": params["seed"],
            "lbm_tau0": params["lbm_tau0"],
        },
        "per_porosity": [
            {
                "porosity": r["porosity"],
                "porosity_lattice": r["porosity_lattice"],
                "k_int_m2": r["k_int_m2"],
                "k_ref_m2": r["k_ref_m2"],
                "rel_error": r["rel_error"],
                "pass": r["pass"],
                "n_particles": r["n_particles"],
                "L_lat": r["L_lat"],
                "L_phys_m": r["L_phys_m"],
                "dx_m": r["dx_m"],
                "u_sup_lat": r["u_sup_lat"],
                "k_lat": r["k_lat"],
                "nu_lat": r["nu_lat"],
                "F_lat": r["F_lat"],
                "max_vel_lat": r["max_vel_lat"],
                "max_mach": r["max_mach"],
                "steps": r["steps"],
                "converged": r["converged"],
                "wall_time_s": r["wall_time_s"],
                "n_interface": r["n_interface"],
                "packing_max_overlap_over_d": r["packing_max_overlap_over_d"],
                "history": r["history"],
            }
            for r in results
        ],
        "overall_pass": all_pass,
        "verdict": verdict,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results_json, f, indent=2)

    # ---- write verdict.json ----
    verdict_json = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": {q: v for q, v in refs.items()},
        "got": {
            f"intrinsic_permeability_k_int_phi_{phi}": r["k_int_m2"]
            for phi, r in zip(porosities, results)
        },
        "rel_error": {
            f"intrinsic_permeability_k_int_phi_{phi}": r["rel_error"]
            for phi, r in zip(porosities, results)
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": case["tolerance"]["quantity"],
        },
        "repro_cmd": (
            f"python benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/run.py "
            f"--output {output_dir} --n-particles {args.n_particles} "
            f"--cells-per-diameter {args.cells_per_diameter} --max-steps {args.max_steps} "
            f"--blending {args.blending} --mission-id {args.mission_id} "
            f"--round {args.round}"
        ),
        "artifacts": [str(output_dir / "results.json")],
        "notes": (
            f"Verdict: {verdict} (tolerance scoped to {tol_qty}, rel_tol={rel_tol}). "
            f"DEM-inferred k_int from a pore-scale D3Q19 lattice-Boltzmann Stokes "
            f"flow through a {args.n_particles}-particle monodisperse packing "
            f"(d_lat={args.cells_per_diameter} cells/d, tau0={params['lbm_tau0']}, "
            f"blending={args.blending}) vs Kozeny-Carman (C={C}, d={d_phys*1e3:.1f} mm). "
            f"Per-porosity rel errors: "
            + ", ".join(f"phi={r['porosity']}: {r['rel_error']:.4f}" for r in results)
            + f". Gated quantity {tol_qty}: rel_error={tol_result['rel_error']:.4f} "
            f"({'within' if all_pass else 'outside'} the {rel_tol} tolerance). "
            f"Other porosities are reported, not gated."
        ),
    }
    with open(Path(__file__).parent / "verdict.json", "w") as f:
        json.dump(verdict_json, f, indent=2)

    print(f"\n=== {verdict} ===")
    print(f"results -> {output_dir / 'results.json'}")
    print(f"verdict -> {Path(__file__).parent / 'verdict.json'}")


if __name__ == "__main__":
    main()
