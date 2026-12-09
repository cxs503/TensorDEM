#!/usr/bin/env python3
"""Benchmark: DEM-ICE-PLATE-BENDING-MOMENT

Runs a bonded-particle beam under a uniform distributed load (UDL) and compares
the midspan deflection and bending moment with Euler-Bernoulli beam theory.

Method
------
The equilibrium is solved **rate-free**: the assembled translational stiffness
of the solver's own live bond list is solved for the displacement field, then
re-checked against the solver's own ``IceDEM3D.forces`` residual (an independent
code path).  This is the module's intended anchor (see
``tensordem.ice_beam_bending``).  Explicit time integration is *not* used: at the
ice modulus the stable explicit step is ~3e-8 s while the first bending period is
~7e-3 s, so a load-controlled quasi-static ramp would need ~1e5 increments and a
short explicit run (the m30921 approach) leaves the beam far from equilibrium
(reaction 236 N against a 1000 N load), which is the direct cause of the 18x
deflection error reported in round 1.

Lattice resolution
------------------
A central-force bond lattice is stiffer than the continuum in bending, and the
excess stiffness decays only as ~1/(h/d).  The bonded-particle beam therefore
reproduces the Euler-Bernoulli deflection within the 10% tolerance only at a
fine lattice (``h/d >= 20``); the round-1 lattice (``h/d = 2``) is ~2.3x too
stiff in bending (57% deflection error even at exact equilibrium).  The default
here is ``d = 0.0025 m`` (``h/d = 20``, ~3.4e5 particles).

Usage
-----
``python benchmarks/DEM-ICE-PLATE-BENDING-MOMENT/run.py``
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure the local src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensordem.ice_beam_bending import (  # noqa: E402
    IceBeamSpec,
    beam_model,
    static_solution_udl,
    section_moment,
    deflection_profile,
)


def compute_analytical(L: float, b: float, h: float, E: float, w: float) -> dict:
    """Euler-Bernoulli simply-supported beam under UDL."""
    I = b * h**3 / 12.0
    w_max = 5.0 * w * L**4 / (384.0 * E * I)
    M_max = w * L**2 / 8.0
    return {"deflection_midspan": w_max, "bending_moment_midspan": M_max, "I": I}


def run_benchmark(case_path: str, output_path: str,
                  particle_diameter_m: float | None = None,
                  solver: str = "cg", rtol: float = 1e-10) -> dict:
    with open(case_path) as f:
        case = json.load(f)

    params = case["params"]
    L = params["beam_length"]
    b = params["beam_width"]
    h = params["beam_thickness"]
    E = params["E_ice"]
    rho = params["rho_ice"]
    w = params["load_per_length"]
    d = particle_diameter_m if particle_diameter_m is not None \
        else 2.0 * params["particle_radius"]

    ref = compute_analytical(L, b, h, E, w)

    spec = IceBeamSpec(
        length_m=L,
        width_m=b,
        thickness_m=h,
        particle_diameter_m=d,
        density_kg_m3=rho,
        target_young_modulus_Pa=E,
        bond_strength_Pa=1.5e6,        # high strength: pure elastic bending, no fracture
        shear_strength_multiplier=50.0,
        contact_stiffness_N_m=1.0e5,
        contact_damping_Ns_m=5.0,
    )
    nx, ny, nz = spec.counts()
    print(f"Beam: L={L} b={b} h={h} d={d}  (nx,ny,nz)=({nx},{ny},{nz}) "
          f"h/d={h / d:.1f}", flush=True)

    model = beam_model(spec)
    print(f"Particles: {model.particle_count}  Bonds: {model.bond_count}", flush=True)

    # Rate-free UDL equilibrium (the module's intended anchor).
    sol = static_solution_udl(model, w, solver=solver, rtol=rtol, verify=True)
    disp = sol.displacement

    # Midspan deflection: neutral-layer average at the midspan section.
    prof = deflection_profile(model, disp)
    mid = model.midspan_index
    w_mid = float(prof["w_neutral_m"][mid])

    # Midspan bending moment from the bonds crossing the section.
    M_mid = float(section_moment(model, disp))

    # Strain energy of the live bond network.
    state = sol.state
    k = model.properties["bond_stiffness_N_m"]
    strain_energy = float(
        (0.5 * k * state["extension"] ** 2 * state["alive"]).sum())

    results = {
        "deflection_midspan": w_mid,
        "bending_moment_midspan": M_mid,
        "strain_energy": strain_energy,
        "reaction_force_z": float(sol.reactions_N[2]),
        "total_load_N": float(sol.load_N),
        "n_particles": model.particle_count,
        "n_bonds": model.bond_count,
        "h_over_d": h / d,
        "particle_diameter_m": d,
        "solver": sol.solver,
        "pcg_iterations": sol.iterations,
        "pcg_relative_residual": sol.pcg_relative_residual,
        "residual_free_dof_N": sol.residual_free_dof_N,
        "relative_force_balance": sol.load_dof_residual_N,
        "max_bond_strain": sol.max_strain,
    }

    rel_err_defl = abs(w_mid - ref["deflection_midspan"]) / ref["deflection_midspan"]
    rel_err_mom = abs(M_mid - ref["bending_moment_midspan"]) / ref["bending_moment_midspan"]
    results["rel_error_deflection"] = rel_err_defl
    results["rel_error_moment"] = rel_err_mom
    results["pass_deflection"] = bool(rel_err_defl <= 0.1)
    results["pass_moment"] = bool(rel_err_mom <= 0.1)

    print(f"Results: {json.dumps(results, indent=2)}", flush=True)
    print(f"Reference: {json.dumps(ref, indent=2)}", flush=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case",
                        default="benchmarks/DEM-ICE-PLATE-BENDING-MOMENT/case.json")
    parser.add_argument("--output",
                        default="benchmarks/DEM-ICE-PLATE-BENDING-MOMENT/results.json")
    parser.add_argument("--d", type=float, default=None,
                        help="particle diameter (m); default from case particle_radius")
    parser.add_argument("--solver", default="cg", choices=["cg", "splu"])
    parser.add_argument("--rtol", type=float, default=1e-10)
    args = parser.parse_args()

    run_benchmark(args.case, args.output, particle_diameter_m=args.d,
                  solver=args.solver, rtol=args.rtol)
