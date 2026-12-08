#!/usr/bin/env python3
"""DEM-ICE-FLOE-DRAFT-INVARIANCE (R2): Archimedes draft + shape/orientation
invariance + free-decay heave for rigid DEM floes.

One-click reproduction (from the worktree root):

    PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py \
        --out artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE

Physics (case.json): a rigid ice floe at ice/water density ratio 0.9 must
float with a submerged volume fraction equal to rho_i/rho_w = 0.9,
independently of the floe shape and of its orientation, and its free-decay
heave period must match the analytic linear waterplane-stiffness period
``T = 2*pi*sqrt(m/(rho_w*g*A_wp))``.

Device: ``tensordem.floe_buoyancy.RigidHeaveFloe`` (per-particle submerged
fraction).  The static leg settles the damped 1-DOF integrator to
``|F_net|/(m g) < 1e-6``; the free-decay leg is run undamped so the natural
period is measured directly.

Gates (all must be true):
  G1  |net vertical force| / (m*g) <= 1e-6 at the settled state
  G2  draft_fraction (f_sub) within 5 % of the Archimedes value 0.9
  G3  spread of f_sub over 3 shapes x 4 orientations <= 1 % of the mean
  G4  heave period within 10 % of the analytic waterplane-stiffness period
  G5  normalised energy ledger: residual per unit submerged weight <= 1 %
      (energy drift of the undamped free-decay leg, normalised by m*g*R)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensordem.buoyancy_wet import WetCouplingConfig
from tensordem.floe_buoyancy import (
    RigidHeaveFloe,
    analytic_heave_period,
    body_envelope,
    discrete_buoyancy_profile,
    discrete_stiffness,
    hex_lattice_floe,
    mean_period,
    slab_lattice,
    submerged_fraction_tensor,
    upward_crossing_periods,
)

# ---------------------------------------------------------------------------
# Parameters (from case.json)
# ---------------------------------------------------------------------------
DENSITY_ICE = 900.0
DENSITY_WATER = 1000.0
THICKNESS = 1.0
PARTICLE_RADIUS = 0.1
N_PARTICLES = 100
GRAVITY = 9.81
DENSITY_RATIO = DENSITY_ICE / DENSITY_WATER  # 0.9

STATIC_SPEC = json.loads(Path(__file__).with_name("case.json").read_text())["params"]["static_settle"]
SETTLE_DT = float(STATIC_SPEC["dt_s"])
SETTLE_MAX_STEPS = int(STATIC_SPEC["n_steps"])
SETTLE_TOL = 1e-6           # G1 threshold on |F_net|/(m g)
FREE_DECAY_DT = 0.001       # spec heave_free_decay.dt_s
FREE_DECAY_CYCLES = 5       # spec heave_free_decay.n_cycles
INITIAL_OFFSET = 0.02       # spec heave_free_decay.initial_offset_m
ORIENTATIONS_DEG = [0, 15, 30, 45]

IRR_AMP = 0.01              # radial perturbation amplitude for the irregular hull


def make_cfg(wet_drag: float = 0.0) -> WetCouplingConfig:
    return WetCouplingConfig(enabled=True, water_density=DENSITY_WATER,
                             gravity=GRAVITY, water_level=0.0,
                             wet_drag_coeff=wet_drag)


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

def get_hex_lattice() -> torch.Tensor:
    return hex_lattice_floe(PARTICLE_RADIUS, N_PARTICLES)


def get_slab_lattice() -> torch.Tensor:
    """Rectangular slab matching the hex-lattice area (2:1 aspect)."""
    area = N_PARTICLES * math.pi * PARTICLE_RADIUS ** 2
    height = math.sqrt(area / 2.0)
    width = 2.0 * height
    return slab_lattice(width, height, PARTICLE_RADIUS)


def get_irregular_convex_hull() -> torch.Tensor:
    """Deterministic 3-fold warped hex lattice (irregular, near-convex).

    Each particle is moved radially by ``1 + IRR_AMP*(r/R_eq)*sin(3*theta+0.7)``
    so the cluster keeps a convex envelope while breaking the 6-fold symmetry.
    The radial stretch is outward, so the minimum inter-particle distance stays
    within ~2 % of the tangent spacing ``2*R`` (no physical overlap).
    """
    off = get_hex_lattice().numpy()
    r = np.hypot(off[:, 0], off[:, 1])
    r_eq = PARTICLE_RADIUS * math.sqrt(N_PARTICLES)
    theta = np.arctan2(off[:, 1], off[:, 0])
    radial = 1.0 + IRR_AMP * (r / r_eq) * np.sin(3.0 * theta + 0.7)
    return torch.tensor(np.stack([off[:, 0] * radial, off[:, 1] * radial], axis=1),
                        dtype=torch.float64)


def rotate_offsets(offsets: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Rotate particle offsets in the x-y plane (rigid-body orientation)."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    return offsets @ rot.T


# ---------------------------------------------------------------------------
# Analytic / settling helpers
# ---------------------------------------------------------------------------

def floe_mass(offsets: torch.Tensor) -> float:
    return DENSITY_ICE * math.pi * PARTICLE_RADIUS ** 2 * THICKNESS * len(offsets)


def equilibrium_y(offsets: torch.Tensor) -> float:
    """Analytic equilibrium centroid height (bisection on the force balance)."""
    mass = floe_mass(offsets)
    lo = -float(offsets.abs().max()) - PARTICLE_RADIUS
    hi = float(offsets.abs().max()) + PARTICLE_RADIUS
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if discrete_buoyancy_profile(offsets, PARTICLE_RADIUS, THICKNESS,
                                     DENSITY_ICE, make_cfg(), mid) > mass * GRAVITY:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def critical_drag_coeff(offsets: torch.Tensor) -> float:
    """Per-particle wet-drag coefficient for critical damping of the heave mode.

    ``zeta = C f* / (2 m_p omega)`` with ``f* = rho_i/rho_w``; set ``zeta = 1``.
    """
    mass = floe_mass(offsets)
    y_eq = equilibrium_y(offsets)
    k = discrete_stiffness(offsets, PARTICLE_RADIUS, THICKNESS, DENSITY_ICE,
                           make_cfg(), y_eq)
    omega = 2.0 * math.pi / analytic_heave_period(mass, k)
    m_p = mass / len(offsets)
    return 2.0 * m_p * omega / DENSITY_RATIO


def settle(floe: RigidHeaveFloe, max_steps: int = SETTLE_MAX_STEPS,
           tol: float = SETTLE_TOL) -> tuple[int, bool]:
    """Run the damped integrator until ``|F_net|/(m g) < tol`` and ``|v| < tol``."""
    mass = floe.mass
    for k in range(max_steps):
        floe.step()
        if k % 200 == 0 or k + 1 == max_steps:
            net = abs(floe.buoyancy_force(floe.y) - mass * GRAVITY) / (mass * GRAVITY)
            if net < tol and abs(floe.v) < tol:
                return k + 1, True
    return max_steps, False


# ---------------------------------------------------------------------------
# Static leg
# ---------------------------------------------------------------------------

def run_static(offsets: torch.Tensor, orient: float) -> dict:
    """Settle a floe (shape x orientation) and reduce to the spec quantities."""
    off = rotate_offsets(offsets, orient) if orient else offsets
    mass = floe_mass(off)
    c_drag = critical_drag_coeff(off)
    floe = RigidHeaveFloe(off, PARTICLE_RADIUS, THICKNESS, DENSITY_ICE,
                          make_cfg(c_drag), SETTLE_DT, y0=0.0)
    n_steps, converged = settle(floe)
    y = floe.y
    v = floe.v
    f_sub = float(submerged_fraction_tensor(floe._positions(y)[:, 1],
                                            PARTICLE_RADIUS, 0.0).mean())
    f_net = floe.buoyancy_force(y) - mass * GRAVITY
    # physical draft: depth of the lowest particle below the free surface
    draft_m = -(y + float(off[:, 1].min()) - PARTICLE_RADIUS)
    return {
        "shape": None,  # filled by caller
        "orient_deg": orient,
        "n_particles": int(len(off)),
        "y_settled": y,
        "v_settled": v,
        "f_sub": f_sub,
        "draft_fraction": f_sub,          # V_sub/V = rho_i/rho_w (Archimedes)
        "freeboard_fraction": 1.0 - f_sub,
        "draft_m": draft_m,
        "geometric_draft_fraction": draft_m / float(off[:, 1].max() - off[:, 1].min() + 2 * PARTICLE_RADIUS),
        "submerged_volume_fraction": f_sub,
        "F_net_norm": abs(f_net) / (mass * GRAVITY),
        "n_steps": n_steps,
        "converged": bool(converged),
        "sim_time_s": n_steps * SETTLE_DT,
        "y_eq_analytic": equilibrium_y(off),
    }


# ---------------------------------------------------------------------------
# Free-decay leg
# ---------------------------------------------------------------------------

def run_free_decay(offsets: torch.Tensor) -> dict:
    """Settle, displace by ``INITIAL_OFFSET``, and measure the heave period."""
    off = offsets
    mass = floe_mass(off)
    c_drag = critical_drag_coeff(off)
    # settle
    floe = RigidHeaveFloe(off, PARTICLE_RADIUS, THICKNESS, DENSITY_ICE,
                          make_cfg(c_drag), SETTLE_DT, y0=0.0)
    n_settle, settled = settle(floe)
    y_eq = floe.y
    # analytic period at the settled waterplane
    k = discrete_stiffness(off, PARTICLE_RADIUS, THICKNESS, DENSITY_ICE,
                           make_cfg(), y_eq)
    t_analytic = analytic_heave_period(mass, k)
    # undamped free decay
    n_run = int(FREE_DECAY_CYCLES * t_analytic / FREE_DECAY_DT)
    floe2 = RigidHeaveFloe(off, PARTICLE_RADIUS, THICKNESS, DENSITY_ICE,
                           make_cfg(0.0), FREE_DECAY_DT, y0=y_eq + INITIAL_OFFSET)
    floe2.run(n_run, record_every=max(int(0.01 * t_analytic / FREE_DECAY_DT), 1),
              record_energy=True)
    traj = floe2.trajectory
    periods = upward_crossing_periods(traj.t, traj.y, y_eq)
    t_meas = mean_period(periods, skip=1) if len(periods) > 1 else (
        periods[0] if periods else None)
    # energy ledger (G5): drift of the undamped leg, normalised by m*g*R
    energy = traj.energy
    e_drift = (max(energy) - min(energy)) if energy else 0.0
    e_scale = mass * GRAVITY * PARTICLE_RADIUS
    return {
        "shape": None,
        "n_particles": int(len(off)),
        "y_eq_settled": y_eq,
        "initial_equilibrium_converged": settled,
        "n_settle_steps": n_settle,
        "t_analytic": t_analytic,
        "t_measured": t_meas,
        "period_ratio": (t_meas / t_analytic) if t_meas else None,
        "n_cycles_measured": len(periods),
        "energy_drift": e_drift,
        "energy_drift_norm": e_drift / e_scale,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str,
                        default="artifacts/DEM-ICE-FLOE-DRAFT-INVARIANCE")
    parser.add_argument("--mission", type=str, default="m30628")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    shapes = {
        "hex_lattice": get_hex_lattice(),
        "slab_lattice": get_slab_lattice(),
        "irregular_convex_hull": get_irregular_convex_hull(),
    }

    static_results: dict[str, dict] = {}
    for shape_name, offsets in shapes.items():
        for orient in ORIENTATIONS_DEG:
            key = f"{shape_name}_o{orient}"
            res = run_static(offsets, orient)
            res["shape"] = shape_name
            static_results[key] = res

    heave_results: dict[str, dict] = {}
    for shape_name, offsets in shapes.items():
        res = run_free_decay(offsets)
        res["shape"] = shape_name
        heave_results[shape_name] = res

    # ---- gates ---------------------------------------------------------
    g1 = all(r["converged"] and r["F_net_norm"] <= SETTLE_TOL for r in static_results.values())
    g2 = all(abs(r["draft_fraction"] - DENSITY_RATIO) / DENSITY_RATIO <= 0.05
             for r in static_results.values())
    f_subs = [r["draft_fraction"] for r in static_results.values()]
    f_mean = float(np.mean(f_subs))
    f_spread = float(np.max(f_subs) - np.min(f_subs))
    g3 = f_spread / f_mean <= 0.01
    g4 = all(r["initial_equilibrium_converged"] and r["period_ratio"] is not None and abs(r["period_ratio"] - 1.0) <= 0.10
             for r in heave_results.values())
    g5 = all(r["energy_drift_norm"] <= 0.01 for r in heave_results.values())

    gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5}
    verdict = "PASS" if all(gates.values()) else "FAIL"

    results = {
        "code": "DEM-ICE-FLOE-DRAFT-INVARIANCE",
        "mission_id": args.mission,
        "round": 2,
        "verdict": verdict,
        "gates": gates,
        "density_ratio": DENSITY_RATIO,
        "static_results": static_results,
        "heave_results": heave_results,
        "draft_spread": f_spread,
        "draft_mean": f_mean,
        "draft_spread_rel": f_spread / f_mean,
        "wall_time_s": time.time() - t0,
    }

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    # ---- full verdict (ref / got / rel_error / tolerance) -------------
    f_mean = float(np.mean(f_subs))
    ratios = [r["period_ratio"] for r in heave_results.values()
              if r["period_ratio"] is not None]
    ratio_mean = float(np.mean(ratios)) if ratios else None
    got = {
        "draft_fraction": f_mean,
        "freeboard_fraction": 1.0 - f_mean,
        "density_ratio_ice_water": DENSITY_RATIO,
        "heave_period_ratio": ratio_mean,
    }
    ref = {
        "draft_fraction": DENSITY_RATIO,
        "freeboard_fraction": 1.0 - DENSITY_RATIO,
        "density_ratio_ice_water": DENSITY_RATIO,
        "heave_period_ratio": 1.0,
    }
    rel_error = {k: abs(got[k] - ref[k]) / abs(ref[k]) for k in ref}
    verdict_doc = {
        "mission_id": args.mission,
        "round": 2,
        "verdict": verdict,
        "gates": gates,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": 0.05,
            "quantity": "draft_fraction",
            "gate_tols": {
                "G1_Fnet_norm": 1e-6,
                "G2_draft_rel": 0.05,
                "G3_spread_rel": 0.01,
                "G4_period_rel": 0.10,
                "G5_energy_norm": 0.01,
            },
        },
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py "
                      f"--out {args.out} --mission {args.mission}"),
        "artifacts": [
            f"{args.out}/results.json",
            f"{args.out}/verdict.json",
            "benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/artifacts/fig1_draft_invariance.png",
            "benchmarks/DEM-ICE-FLOE-DRAFT-INVARIANCE/artifacts/fig2_heave_decay.png",
        ],
        "notes": ("R2 independent re-run of the m30564 delivery. Refs are analytic "
                  "(Archimedes f_sub=rho_i/rho_w=0.9; linear waterplane-stiffness "
                  "heave period ratio 1, T=2*pi*sqrt(m/(rho_w*g*A_wp)) re-derived in "
                  "run.py). got.draft_fraction = mean per-particle submerged fraction "
                  "over 3 shapes x 4 orientations; got.heave_period_ratio = mean "
                  "measured/analytic over 3 shapes. Channel clearing is an "
                  "observation only (no validated reference in repo)."),
    }
    with open(out_dir / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2, default=float)

    print(f"Verdict: {verdict}")
    print(f"Gates: {gates}")
    print(f"draft spread rel: {f_spread / f_mean:.6f}")
    for name, r in heave_results.items():
        print(f"  {name}: T_meas={r['t_measured']:.4f} T_an={r['t_analytic']:.4f} "
              f"ratio={r['period_ratio']:.4f} energy_norm={r['energy_drift_norm']:.2e}")
    print(f"wall time: {time.time() - t0:.1f}s")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
