#!/usr/bin/env python3
"""2D granular gas area fraction scan vs Henderson EOS - Fixed version 2.

This script runs a scan of the area fraction phi for a 2D granular gas,
measuring the compressibility factor Z(phi) and the sound speed ratio
c_s_total / c_s_ideal, and comparing with the Henderson EOS.

Usage:
    python run_t2_phi_sweep_final.py

Output:
    papers/dem-granular-gas-sound-speed/data/t2_phi_sweep.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensordem.granular_gas import GasConfig, simulate_cooling


# ---------------------------------------------------------------------------
# Henderson EOS
# ---------------------------------------------------------------------------
def henderson_z(eta: float) -> float:
    """Henderson compressibility factor for 2D hard disks."""
    if eta >= 1.0:
        raise ValueError("eta must be < 1.0")
    num = 1.0 + eta + eta**2 - 0.6 * eta**3
    den = (1.0 - eta)**3
    return num / den


def henderson_dz_deta(eta: float, delta: float = 1e-6) -> float:
    """Numerical derivative of Henderson Z with respect to eta."""
    return (henderson_z(eta + delta) - henderson_z(eta - delta)) / (2.0 * delta)


def henderson_cs_ratio(eta: float) -> float:
    """Henderson sound speed ratio c_s / c_s,ideal."""
    dz_deta = henderson_dz_deta(eta)
    term = 1.0 + eta * dz_deta / henderson_z(eta)
    if term <= 0:
        return 0.0
    return math.sqrt(term)


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------
def compute_Z_from_virial(cfg: GasConfig, theta_avg: float, potential_avg: float) -> float:
    """Compute dimensionless pressure Z from virial theorem.
    
    For 2D hard disks:
    Z = 1 + (2 * U) / (N * theta)
    """
    N = cfg.n_particles
    if N * theta_avg <= 0:
        return 1.0
    Z = 1.0 + (2.0 * potential_avg) / (N * theta_avg)
    return Z


def run_gas_at_phi(
    phi: float,
    seed: int,
    n_particles: int = 200,
    kn: float = 200.0,
    restitution: float = 0.99,
    dt_per_contact: float = 20.0,
    sample_every: int = 100,
    stop_ratio: float = 1.1,
) -> dict:
    """Run a single gas simulation at the given phi and seed."""
    cfg = GasConfig(
        dim=2,
        n_particles=n_particles,
        packing=phi,
        restitution=restitution,
        kn=kn,
        dt_per_contact=dt_per_contact,
        theta0=1.0,
        steps=20_000,
        sample_every=sample_every,
        stop_ratio=stop_ratio,
        seed=seed,
        record_velocity=True,
    )

    # Run the simulation
    result = simulate_cooling(cfg)

    # Extract equilibrium samples (last 50% of the run)
    n_samples_actual = len(result.theta)
    if n_samples_actual < 10:
        raise ValueError(f"Too few samples: {n_samples_actual}")
    
    start_idx = n_samples_actual // 2
    theta_samples = result.theta[start_idx:]
    potential_samples = result.potential[start_idx:]
    
    theta_avg = float(np.mean(theta_samples))
    potential_avg = float(np.mean(potential_samples))
    
    Z = compute_Z_from_virial(cfg, theta_avg, potential_avg)
    
    return {
        "phi": phi,
        "seed": seed,
        "n_particles": n_particles,
        "kn": kn,
        "restitution": restitution,
        "theta": theta_avg,
        "Z": Z,
        "n_samples": len(theta_samples),
    }


def main():
    """Main entry point."""
    # Define the phi scan points
    phi_values = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1]
    seeds = [0, 1, 2]
    
    results = []
    
    for phi in phi_values:
        for seed in seeds:
            print(f"Running phi={phi}, seed={seed}...")
            try:
                result = run_gas_at_phi(phi, seed)
                results.append(result)
                print(f"  Z={result['Z']:.4f}")
            except Exception as e:
                print(f"  Error: {e}")
                results.append({
                    "phi": phi,
                    "seed": seed,
                    "error": str(e),
                })
    
    # Compute statistics and sound speed
    stats = {}
    cs_data = []
    
    for i, phi in enumerate(phi_values):
        phi_results = [r for r in results if r.get("phi") == phi and "error" not in r]
        if phi_results:
            Z_values = [r["Z"] for r in phi_results]
            Z_mean = float(np.mean(Z_values))
            Z_std = float(np.std(Z_values))
            
            stats[i] = {
                "phi": phi,
                "n_runs": len(phi_results),
                "Z_mean": Z_mean,
                "Z_std": Z_std,
                "Z_theory": henderson_z(phi),
                "Z_error": abs(Z_mean - henderson_z(phi)) / henderson_z(phi) if henderson_z(phi) > 0 else 0.0,
            }
    
    # Compute sound speed ratio using finite differences
    for i, phi in enumerate(phi_values):
        if i not in stats:
            continue
            
        Z_mean = stats[i]["Z_mean"]
        
        if i > 0 and i < len(phi_values) - 1 and (i-1) in stats and (i+1) in stats:
            # Central difference
            Z_lo = stats[i-1]["Z_mean"]
            Z_hi = stats[i+1]["Z_mean"]
            dp = (phi_values[i+1] - phi_values[i-1]) / 2.0
            dZ_deta = (Z_hi - Z_lo) / dp
            cs_ratio = math.sqrt(1.0 + phi * dZ_deta / Z_mean) if Z_mean > 0 else 0.0
        elif i == 0 and 1 in stats:
            # Forward difference
            Z_hi = stats[1]["Z_mean"]
            dp = phi_values[1] - phi
            dZ_deta = (Z_hi - Z_mean) / dp
            cs_ratio = math.sqrt(1.0 + phi * dZ_deta / Z_mean) if Z_mean > 0 else 0.0
        elif i == len(phi_values) - 1 and (i-1) in stats:
            # Backward difference
            Z_lo = stats[i-1]["Z_mean"]
            dp = phi - phi_values[i-1]
            dZ_deta = (Z_mean - Z_lo) / dp
            cs_ratio = math.sqrt(1.0 + phi * dZ_deta / Z_mean) if Z_mean > 0 else 0.0
        else:
            cs_ratio = 0.0
        
        cs_theory = henderson_cs_ratio(phi)
        cs_error = abs(cs_ratio - cs_theory) / cs_theory if cs_theory > 0 else 0.0
        
        cs_data.append({
            "phi": phi,
            "cs_ratio_measured": cs_ratio,
            "cs_ratio_theory": cs_theory,
            "cs_error": cs_error,
        })
    
    # Save results
    output_dir = Path(__file__).parent / "papers" / "dem-granular-gas-sound-speed" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "t2_phi_sweep.json"
    
    output_data = {
        "metadata": {
            "description": "2D granular gas area fraction scan vs Henderson EOS",
            "phi_values": phi_values,
            "seeds": seeds,
            "n_particles": 200,
            "kn": 200.0,
            "restitution": 0.99,
        },
        "results": results,
        "stats": stats,
        "cs_data": cs_data,
    }
    
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Results saved to {output_file}")
    
    # Print summary
    print("\nSummary:")
    for i, s in stats.items():
        print(f"  phi={s['phi']:.3f}: Z={s['Z_mean']:.4f} +/- {s['Z_std']:.4f}, "
              f"Z_theory={s['Z_theory']:.4f}, "
              f"Z_error={s['Z_error']:.4%}")
    
    print("\nSound speed ratio:")
    for d in cs_data:
        print(f"  phi={d['phi']:.3f}: cs_measured={d['cs_ratio_measured']:.4f}, "
              f"cs_theory={d['cs_ratio_theory']:.4f}, "
              f"error={d['cs_error']:.4%}")


if __name__ == "__main__":
    main()
