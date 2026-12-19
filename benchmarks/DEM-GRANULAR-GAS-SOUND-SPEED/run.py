#!/usr/bin/env python3
"""Benchmark: DEM-GRANULAR-GAS-SOUND-SPEED

Verifies the sound speed of a 2-D ideal granular gas:
    c_s = sqrt(2 * P / rho) = v_rms = sqrt(2 * k_B * T / m)

Usage:
    python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Ensure src is on the path
_TENSORDEM_SRC = "/root/tensor-ecosystem/TensorDEM/src"
sys.path.insert(0, _TENSORDEM_SRC)

from tensordem.granular2d.engine import DiskConfig, DiskSystem
from tensordem.granular2d.stress import virial_tensor

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_PARTICLES = 200  # Reduced for faster local run
BOX_LX, BOX_LY = 1.0, 1.0
K_B_T = 1e-6  # J
MASS_KG = 1e-6
# Use diameter=0.01 to match area_fraction=0.0785 and ensure frequent collisions
DIAMETER_M = 0.01
RADIUS_M = DIAMETER_M / 2.0
T_EQUIB_S = 0.1  # Equilibration time
RESTITUTION = 1.0  # elastic
MU = 0.0  # frictionless

# Derived
THICKNESS = 0.001  # m
DENSITY = MASS_KG / (math.pi * RADIUS_M**2 * THICKNESS)  # ~12.73 kg/m^3
KN = 1e5  # N/m

# Target v_rms from kinetic theory
V_RMS_TARGET = math.sqrt(2 * K_B_T / MASS_KG)  # sqrt(2) = 1.414 m/s

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def generate_positions(n, lx, ly, r, seed=42):
    """Generate non-overlapping random positions in periodic box."""
    rng = np.random.default_rng(seed)
    positions = []
    tree = None
    for _ in range(n):
        while True:
            x, y = rng.uniform(0, lx), rng.uniform(0, ly)
            pos = np.array([x, y])
            if tree is None:
                positions.append(pos)
                tree = cKDTree(np.array(positions))
                break
            dist, _ = tree.query(pos, k=1)
            if dist > 2 * r:
                positions.append(pos)
                tree = cKDTree(np.array(positions))
                break
    return np.array(positions)

def init_velocities(n, k_b_t, mass, seed=42):
    """Initialize velocities from Maxwell-Boltzmann distribution."""
    rng = np.random.default_rng(seed)
    sigma = math.sqrt(k_b_t / mass)
    vx = rng.normal(0, sigma, n)
    vy = rng.normal(0, sigma, n)
    # Zero net momentum
    vx -= np.mean(vx)
    vy -= np.mean(vy)
    return np.column_stack([vx, vy])

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run_benchmark():
    print(f"Initializing {N_PARTICLES} particles in {BOX_LX}x{BOX_LY} box...")
    positions = generate_positions(N_PARTICLES, BOX_LX, BOX_LY, RADIUS_M)
    radii = np.full(N_PARTICLES, RADIUS_M)
    
    config = DiskConfig(
        kn=KN,
        kt_ratio=0.5,
        zeta=0.0,  # elastic
        mu=MU,
        mu_rolling=0.0,
        density=DENSITY,
        thickness=THICKNESS,
        gravity=(0.0, 0.0),
        dt=None,  # auto
    )
    
    system = DiskSystem(
        positions, radii, config,
        periodic_x=BOX_LX,
        periodic_y=BOX_LY,
    )
    
    # Initialize velocities
    vels = init_velocities(N_PARTICLES, K_B_T, MASS_KG)
    system.vel = vels
    
    print(f"Target v_rms: {V_RMS_TARGET:.6f} m/s")
    print(f"Initial v_rms: {np.sqrt(np.mean(np.sum(system.vel**2, axis=1))):.6f} m/s")
    print(f"Auto dt: {system.dt:.6e} s")
    
    # Equilibrate
    dt = system.dt
    n_steps_eq = int(T_EQUIB_S / dt)
    print(f"Equilibrating for {n_steps_eq} steps ({T_EQUIB_S} s)...")
    
    t0 = time.time()
    system.step(n_steps_eq)
    t1 = time.time()
    print(f"Equilibration took {t1-t0:.2f} s")
    
    # Measure
    # 1. v_rms
    v_rms = np.sqrt(np.mean(np.sum(system.vel**2, axis=1)))
    
    # 2. Pressure from virial tensor
    # P = (sigma_xx + sigma_yy) / 2
    stress = virial_tensor(system, symmetrize=True)
    P = (stress[0, 0] + stress[1, 1]) / 2.0  # N/m in 2D
    
    # 3. Density
    area = BOX_LX * BOX_LY
    rho = (MASS_KG * N_PARTICLES) / area
    
    # 4. Sound speed
    c_s_sim = math.sqrt(2 * P / rho)
    
    # Reference
    c_s_ref = V_RMS_TARGET  # sqrt(2 * k_B T / m)
    
    rel_error = abs(c_s_sim - c_s_ref) / c_s_ref
    
    print(f"Measured v_rms: {v_rms:.6f} m/s")
    print(f"Measured P: {P:.6e} N/m")
    print(f"Measured rho: {rho:.6f} kg/m^2")
    print(f"Simulated c_s: {c_s_sim:.6f} m/s")
    print(f"Reference c_s: {c_s_ref:.6f} m/s")
    print(f"Relative error: {rel_error:.6f}")
    
    # Verdict
    tol = 0.05
    verdict = "PASS" if rel_error <= tol else "FAIL"
    
    results = {
        "mission_id": 33384,
        "benchmark_code": "DEM-GRANULAR-GAS-SOUND-SPEED",
        "params": {
            "n_particles": N_PARTICLES,
            "box_m": [BOX_LX, BOX_LY],
            "k_B_T_J": K_B_T,
            "mass_kg": MASS_KG,
            "diameter_m": DIAMETER_M,
            "restitution": RESTITUTION,
            "t_equil_s": T_EQUIB_S,
        },
        "results": {
            "v_rms_ms": float(v_rms),
            "pressure_N_per_m": float(P),
            "density_kg_per_m2": float(rho),
            "sound_speed_cs_ms": float(c_s_sim),
        },
        "reference": {
            "sound_speed_cs_ms": float(c_s_ref),
            "source": "2-D monatomic ideal-gas kinetic theory: c_s = sqrt(2 k_B T / m)",
        },
        "verdict": {
            "rel_error": float(rel_error),
            "tolerance": tol,
            "result": verdict,
        },
        "notes": f"Area fraction phi = {N_PARTICLES * math.pi * RADIUS_M**2 / area:.6f} (dilute gate < 0.1 satisfied)."
    }
    
    # Save
    out_dir = Path("artifacts/DEM-GRANULAR-GAS-SOUND-SPEED")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    verdict_json = {
        "mission_id": 33384,
        "round": 1,
        "verdict": verdict,
        "ref": {"sound_speed_cs_ms": c_s_ref},
        "got": {"sound_speed_cs_ms": c_s_sim},
        "rel_error": rel_error,
        "tolerance": tol,
        "repro_cmd": "python benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/run.py",
        "artifacts": [str(out_dir / "results.json")],
        "notes": results["notes"]
    }
    
    with open("benchmarks/DEM-GRANULAR-GAS-SOUND-SPEED/verdict.json", "w") as f:
        json.dump(verdict_json, f, indent=2)
        
    print(f"\nVerdict: {verdict}")
    return verdict

if __name__ == "__main__":
    run_benchmark()
