"""
Regression test for RigidHeaveFloe buoyancy model.
Verifies that the discrete particle sum converges to the analytical Archimedes
freeboard and that the equilibrium condition is satisfied.
"""
import sys
import os
import numpy as np

# Add TensorDEM parent to path (same as run.py)
tensor_dem_parent = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, tensor_dem_parent)

from TensorDEM.core.engine import DEMEngine
from TensorDEM.models.floe_buoyancy import RigidHeaveFloe


def test_archimedes_freeboard_convergence():
    """Test that discrete particle sum converges to analytical freeboard."""
    g = 9.81
    rho_water = 1025.0
    R = 1.0
    t = 0.2
    rho_ice = 0.9 * rho_water  # ratio 0.9
    
    expected_freeboard_fraction = 1.0 - 0.9  # 0.1
    
    # Test with n_particles matching benchmark spec (500) and finer (2000)
    for n_particles in [500, 2000]:
        engine = DEMEngine(dt=1e-5, damping=0.5, gravity=-g, k_n_override=1e8, mu=0.5)
        floe = RigidHeaveFloe(
            engine=engine,
            R=R, h=t, density=rho_ice,
            water_density=rho_water, water_level=0.0,
            n_particles=n_particles
        )
        
        # Bisection to find equilibrium
        y_low, y_high = -t, t
        for _ in range(50):
            y_mid = (y_low + y_high) / 2
            floe.place(y_mid)
            net_force = floe.net_force(y_mid)
            if abs(net_force) / (floe.total_mass * g) < 1e-6:
                break
            if net_force > 0:
                y_low = y_mid
            else:
                y_high = y_mid
        
        final_y = (y_low + y_high) / 2
        final_freeboard_fraction = (final_y + t/2) / t
        
        rel_error = abs(final_freeboard_fraction - expected_freeboard_fraction) / expected_freeboard_fraction
        
        # Tolerance should be < 5% for n_particles >= 500
        assert rel_error < 0.05, f"n_particles={n_particles}: rel_error={rel_error:.4f} > 0.05"
        print(f"n_particles={n_particles}: freeboard_fraction={final_freeboard_fraction:.4f}, rel_error={rel_error:.6f} PASS")


def test_net_force_monotonicity():
    """Verify net_force is strictly decreasing with y_com."""
    g = 9.81
    rho_water = 1025.0
    R = 1.0
    t = 0.2
    rho_ice = 0.8 * rho_water
    
    engine = DEMEngine(dt=1e-5, damping=0.5, gravity=-g, k_n_override=1e8, mu=0.5)
    floe = RigidHeaveFloe(
        engine=engine,
        R=R, h=t, density=rho_ice,
        water_density=rho_water, water_level=0.0,
        n_particles=500
    )
    
    y_vals = np.linspace(-t, t, 20)
    forces = [floe.net_force(y) for y in y_vals]
    
    # Check monotonic decrease (non-increasing)
    for i in range(len(forces) - 1):
        assert forces[i] >= forces[i+1], f"net_force not monotonic at y={y_vals[i]}"
    print("net_force monotonicity: PASS")


if __name__ == '__main__':
    test_archimedes_freeboard_convergence()
    test_net_force_monotonicity()
    print("All tests passed.")
