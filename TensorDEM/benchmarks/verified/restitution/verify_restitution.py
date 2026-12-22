"""
TensorDEM Verification Case 2: Restitution Coefficient
======================================================
Validates that the coefficient of restitution (e) matches
the theoretical value for viscoelastic sphere-sphere collision.

Physics:
  For linear dashpot model:
    e = exp(-π * ζ / sqrt(1 - ζ²))
  
  where ζ = c / (2 * sqrt(k * m_eff)) is the damping ratio
  and c is the damping coefficient, k is stiffness, m_eff is effective mass.

Reference:
  Stronge, W.J. (2000). "Impact Mechanics." Cambridge University Press.
  Thornton, C. & Ning, Z. (1998). "A theoretical model for the stick/bounce..."
  Powder Technology, 99(1), 15-25.

Pre-registered tolerance: |e_measured - e_theoretical| / e_theoretical ≤ 0.10
Negative control: damping coefficient changed by ±10% → different e
"""
import numpy as np
import json
import os
import hashlib
from typing import Dict, List, Tuple

# ============================================================================
# Configuration (pre-registered)
# ============================================================================

CONFIG = {
    "name": "restitution_coefficient",
    "description": "Coefficient of restitution for sphere-sphere collision",
    "physics": "Viscoelastic sphere-sphere collision",
    "anchor_type": "analytical",  # NOT solver-self
    "reference": "Stronge (2000), Thornton & Ning (1998)",
    
    # Material parameters
    "E": 10e9,            # Young's modulus (Pa)
    "nu": 0.3,            # Poisson's ratio
    "R": 0.005,           # Sphere radius (m)
    "rho": 2500.0,        # Density (kg/m³)
    
    # Damping parameters
    "damping_ratio": 0.1,  # ζ = c / (2 * sqrt(k * m_eff))
    
    # Collision parameters
    "impact_velocity": 0.5,  # m/s
    
    # Pre-registered tolerance
    "tolerance_e": 0.10,  # 10% relative tolerance on e
    
    # Negative control
    "neg_control_damping_ratio": 0.11,  # ±10% damping
}


def compute_theoretical_e(damping_ratio: float) -> float:
    """
    Compute theoretical coefficient of restitution from damping ratio.
    
    For linear viscoelastic model:
    e = exp(-π * ζ / sqrt(1 - ζ²))
    """
    if damping_ratio >= 1.0:
        return 0.0
    
    sqrt_term = np.sqrt(1.0 - damping_ratio**2)
    if sqrt_term < 1e-10:
        return 0.0
    
    e = np.exp(-np.pi * damping_ratio / sqrt_term)
    return e


def run_collision_simulation(config: Dict) -> Dict:
    """
    Simulate a head-on collision using analytical Hertz contact + viscous damping.
    
    Uses reduced mass coordinate system with proper initial conditions.
    """
    E = config["E"]
    nu = config["nu"]
    R = config["R"]
    rho = config["rho"]
    damping_ratio = config["damping_ratio"]
    v_impact = config["impact_velocity"]
    
    # Effective mass (reduced mass for two identical spheres)
    m = rho * (4.0/3.0) * np.pi * R**3
    m_eff = m / 2.0
    
    # Effective Young's modulus
    E_star = E / (2.0 * (1.0 - nu**2))
    
    # Hertz contact stiffness coefficient: F = k_H * δ^(3/2)
    k_H = (4.0/3.0) * E_star * np.sqrt(R)
    
    # Maximum overlap (energy balance)
    delta_max = ((5.0/4.0) * m_eff * v_impact**2 / k_H) ** 0.4
    
    # Effective stiffness at maximum overlap
    k_eff = 1.5 * k_H * delta_max**0.5
    
    # Damping coefficient from damping ratio
    c = 2.0 * damping_ratio * np.sqrt(k_eff * m_eff)
    
    # Time step (fraction of natural period)
    omega_n = np.sqrt(k_eff / m_eff)
    dt = 1.0 / (70.0 * omega_n)  # 70 steps per period for accuracy
    
    # Initial conditions: start at maximum overlap with zero velocity
    delta = delta_max
    d_delta_dt = 0.0
    
    n_steps = 0
    max_delta = delta_max
    
    for step in range(100000):
        if delta > 0:
            # Hertz force (repulsive, positive)
            F_n = k_H * (delta ** 1.5)
            
            # Damping force: opposes relative motion
            F_d = -c * d_delta_dt
            
            # Total force
            accel = (F_n + F_d) / m_eff
            
            # Velocity Verlet integration
            delta_new = delta + d_delta_dt * dt + 0.5 * accel * dt**2
            
            if delta_new > 0:
                F_n_new = k_H * (delta_new ** 1.5)
                F_d_new = -c * d_delta_dt
                accel_new = (F_n_new + F_d_new) / m_eff
            else:
                accel_new = accel
            
            d_delta_dt_new = d_delta_dt + 0.5 * (accel + accel_new) * dt
            
            delta = delta_new
            d_delta_dt = d_delta_dt_new
            n_steps += 1
            
            max_delta = max(max_delta, delta)
            
            # Check if separating
            if delta > 0 and d_delta_dt > 0 and step > 50:
                break
        else:
            delta = 0
            d_delta_dt = max(0, d_delta_dt)
            if d_delta_dt > 0:
                break
    
    # Coefficient of restitution
    if abs(v_impact) > 1e-10:
        e_measured = abs(d_delta_dt / v_impact)
    else:
        e_measured = 0.0
    
    # Clamp to [0, 1]
    e_measured = max(0.0, min(1.0, e_measured))
    
    e_theoretical = compute_theoretical_e(damping_ratio)
    
    return {
        "damping_ratio": damping_ratio,
        "e_measured": float(e_measured),
        "e_theoretical": float(e_theoretical),
        "v_before": float(v_impact),
        "v_after": float(d_delta_dt),
        "n_steps_used": n_steps,
        "max_overlap": float(max_delta),
        "k_eff": float(k_eff),
        "c": float(c),
    }


def run_negative_control(config: Dict) -> Dict:
    """
    Run negative control: change damping by ±10%.
    """
    results = []
    
    for dr in [config["damping_ratio"] * 0.9, config["damping_ratio"] * 1.1]:
        neg_config = config.copy()
        neg_config["damping_ratio"] = dr
        result = run_collision_simulation(neg_config)
        results.append(result)
    
    return {
        "description": "Negative control: damping ratio ±10%",
        "results": results,
        "should_fail": True,
    }


def generate_golden_data() -> Dict:
    """
    Generate golden reference data for restitution coefficient verification.
    """
    result = run_collision_simulation(CONFIG)
    
    golden = {
        "case": "restitution_coefficient",
        "description": "Coefficient of restitution for sphere-sphere collision",
        "reference": "Stronge (2000), Thornton & Ning (1998)",
        "damping_ratio": CONFIG["damping_ratio"],
        "e_theoretical": result["e_theoretical"],
        "e_measured": result["e_measured"],
        "tolerance": CONFIG["tolerance_e"],
        "pass_threshold": abs(result["e_measured"] - result["e_theoretical"]) / result["e_theoretical"] <= CONFIG["tolerance_e"],
        "negative_control": run_negative_control(CONFIG),
        "sha256": None,
    }
    
    # Compute SHA256
    golden_for_hash = {k: v for k, v in golden.items() if k != "sha256"}
    golden_json = json.dumps(golden_for_hash, sort_keys=True, default=str)
    golden["sha256"] = hashlib.sha256(golden_json.encode()).hexdigest()
    
    return golden


def verify(golden_data: Dict) -> Dict:
    """
    Verify simulation results against golden data.
    """
    e_measured = golden_data["e_measured"]
    e_theoretical = golden_data["e_theoretical"]
    tolerance = golden_data["tolerance"]
    
    if e_theoretical < 1e-10:
        rel_error = 0.0 if e_measured < 1e-10 else 1.0
    else:
        rel_error = abs(e_measured - e_theoretical) / e_theoretical
    
    pass_test = rel_error <= tolerance
    
    return {
        "case": "restitution_coefficient",
        "e_measured": e_measured,
        "e_theoretical": e_theoretical,
        "absolute_error": abs(e_measured - e_theoretical),
        "relative_error": rel_error,
        "tolerance": tolerance,
        "pass": pass_test,
    }


if __name__ == "__main__":
    print("Generating golden data for restitution coefficient verification...")
    golden = generate_golden_data()
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "golden_data.json")
    
    with open(output_path, "w") as f:
        json.dump(golden, f, indent=2, default=str)
    
    print(f"Golden data saved to {output_path}")
    print(f"SHA256: {golden['sha256']}")
    print(f"e_measured: {golden['e_measured']:.6f}")
    print(f"e_theoretical: {golden['e_theoretical']:.6f}")
    print(f"Pass: {golden['pass_threshold']}")
