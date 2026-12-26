#!/usr/bin/env python3
"""
TensorDEM: DEM-ICE-MELT-CONV Benchmark Runner
Ice Sphere Melting under Convective Heat Flux.

Physics:
- Melting rate: dR/dt = -h*dT/(rho*L) = const
- R(t) = R0 - h*dT*t/(rho*L)

Reference values:
- R_at_t300 = 0.010196 m
- dR_dt_mean = -3.268e-5 m/s
"""
import numpy as np
import json
import os
import sys
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.engine import DEMEngine
from TensorDEM.core.particle import Particle
from TensorDEM.models.phase_change import PhaseChangeModel


def run_ice_melt_convective(R0=0.02, h=1000.0, dT=10.0, t_probe=300.0, 
                            rho_ice=917.0, latent_heat=333700.0, 
                            dt=1e-3, output_dir=None):
    """
    Run ice melting simulation with convective heat flux.
    
    Args:
        R0: Initial radius (m)
        h: Convective heat transfer coefficient (W/m²K)
        dT: Temperature difference (K)
        t_probe: Probe time (s)
        rho_ice: Ice density (kg/m³)
        latent_heat: Latent heat of fusion (J/kg)
        dt: Time step (s)
        output_dir: Output directory
        
    Returns:
        Dict with results
    """
    # Create engine with thermal enabled
    engine = DEMEngine(dt=dt, damping=0.5, thermal_enabled=True)
    
    # Set ambient temperature (T_melt + dT)
    T_melt = 273.15
    T_env = T_melt + dT
    
    # Configure phase change model
    engine.phase_change.ambient_temperature = T_env
    engine.phase_change.convective_coefficient = h
    
    # Create single ice particle
    particle = Particle(
        pid=0,
        x=0.0, y=0.0, z=0.0,
        radius=R0,
        density=rho_ice,
        is_ice=True,
        temperature=T_melt,  # Start at melting point
        latent_heat=latent_heat
    )
    engine.add_particle(particle)
    
    # Record initial radius
    R_initial = particle.radius
    print(f"Initial radius: {R_initial} m")
    
    # Simulation loop
    max_steps = int(t_probe / dt)
    radius_history = [R_initial]
    time_history = [0.0]
    
    for step in range(max_steps):
        # Calculate convective heat transfer
        Q_conv = engine.phase_change.calculate_convective_heat_transfer(particle)
        
        # Update melting state (this internally calls add_heat with Q_conv)
        engine.phase_change.update_melting(particle, dt, Q_conv=Q_conv)
        
        # Record radius
        if not particle.melted and particle.radius > 0:
            radius_history.append(particle.radius)
            time_history.append(engine.time)
        else:
            radius_history.append(0.0)
            time_history.append(engine.time)
            break
        
        # Advance engine (for mechanical integration, though particle is fixed)
        engine.step()
        
        # Progress output
        if step % 10000 == 0:
            print(f"Step {step}: t={engine.time:.2f}s, R={particle.radius:.6f}m, Q_conv={Q_conv:.2f}W")
    
    # Calculate results
    R_at_t300 = radius_history[-1] if radius_history else 0.0
    t_final = time_history[-1]
    
    # Calculate mean melting rate
    if t_final > 0 and R_initial > 0:
        dR_dt_mean = (R_at_t300 - R_initial) / t_final
    else:
        dR_dt_mean = 0.0
    
    # Analytical reference
    dR_dt_analytic = -h * dT / (rho_ice * latent_heat)
    R_at_t300_analytic = R0 + dR_dt_analytic * t_probe
    
    print(f"\nResults:")
    print(f"  Final time: {t_final:.2f} s")
    print(f"  R(t_probe): {R_at_t300:.6f} m (analytic: {R_at_t300_analytic:.6f} m)")
    print(f"  dR/dt_mean: {dR_dt_mean:.6e} m/s (analytic: {dR_dt_analytic:.6e} m/s)")
    
    # Calculate relative errors
    if R_at_t300_analytic != 0:
        rel_error_R = abs(R_at_t300 - R_at_t300_analytic) / abs(R_at_t300_analytic)
    else:
        rel_error_R = 0.0
    
    if dR_dt_analytic != 0:
        rel_error_dRdt = abs(dR_dt_mean - dR_dt_analytic) / abs(dR_dt_analytic)
    else:
        rel_error_dRdt = 0.0
    
    print(f"  Rel error R: {rel_error_R:.6e}")
    print(f"  Rel error dR/dt: {rel_error_dRdt:.6e}")
    
    results = {
        "R_at_t300": R_at_t300,
        "dR_dt_mean": dR_dt_mean,
        "R_at_t300_analytic": R_at_t300_analytic,
        "dR_dt_analytic": dR_dt_analytic,
        "rel_error_R": rel_error_R,
        "rel_error_dRdt": rel_error_dRdt,
        "t_final": t_final,
        "steps": len(radius_history) - 1
    }
    
    # Save results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_dir}/results.json")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DEM-ICE-MELT-CONV Benchmark")
    parser.add_argument("--R0", type=float, default=0.02, help="Initial radius (m)")
    parser.add_argument("--h", type=float, default=1000.0, help="Convective heat transfer coefficient (W/m²K)")
    parser.add_argument("--dT", type=float, default=10.0, help="Temperature difference (K)")
    parser.add_argument("--t-probe", type=float, default=300.0, help="Probe time (s)")
    parser.add_argument("--rho", type=float, default=917.0, help="Ice density (kg/m³)")
    parser.add_argument("--L", type=float, default=333700.0, help="Latent heat (J/kg)")
    parser.add_argument("--dt", type=float, default=1e-3, help="Time step (s)")
    parser.add_argument("--out", type=str, default="benchmarks/DEM-ICE-MELT-CONV", help="Output directory")
    
    args = parser.parse_args()
    
    results = run_ice_melt_convective(
        R0=args.R0,
        h=args.h,
        dT=args.dT,
        t_probe=args.t_probe,
        rho_ice=args.rho,
        latent_heat=args.L,
        dt=args.dt,
        output_dir=args.out
    )
    
    print(json.dumps(results, indent=2))
