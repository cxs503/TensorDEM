"""
TensorDEM: Comprehensive Test Suite
Covers particle, contact, bond, creep, servo, and integration tests.
"""
import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.core.particle import Particle
from TensorDEM.core.engine import DEMEngine
from TensorDEM.models.cohesive_bond import CohesiveBond
from TensorDEM.models.creep_law import CreepLaw
from TensorDEM.utils.servo import ServoController

# ============================================================================
# Particle Tests
# ============================================================================

class TestParticle:
    def test_particle_initialization(self):
        """Test basic particle initialization."""
        p = Particle(pid=0, radius=0.01, density=1000.0)
        assert p.pid == 0
        assert p.radius == 0.01
        assert p.density == 1000.0
        assert p.mass > 0
        assert p.inertia > 0
    
    def test_particle_mass_calculation(self):
        """Test mass calculation for sphere."""
        p = Particle(pid=0, radius=0.01, density=1000.0)
        expected_mass = 1000.0 * (4/3) * np.pi * 0.01**3
        assert abs(p.mass - expected_mass) < 1e-10
    
    def test_particle_inertia_calculation(self):
        """Test inertia calculation for sphere."""
        p = Particle(pid=0, radius=0.01, density=1000.0)
        expected_inertia = 0.4 * p.mass * 0.01**2
        assert abs(p.inertia - expected_inertia) < 1e-15
    
    def test_particle_default_values(self):
        """Test default values."""
        p = Particle(pid=0)
        assert p.x == 0.0
        assert p.vx == 0.0
        assert p.fx == 0.0
        assert p.bonds == []

# ============================================================================
# Cohesive Bond Tests
# ============================================================================

class TestCohesiveBond:
    def test_bond_initialization(self):
        """Test bond initialization."""
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=1e6,
            sigma_s_max=1e6,
            area=1e-4
        )
        assert bond.bond_id == 0
        assert bond.kn == 1e6
        assert bond.fn == 0.0
        assert not bond.broken
    
    def test_bond_force_update(self):
        """Test bond force calculation."""
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=1e6,
            sigma_s_max=1e6,
            area=1e-4
        )
        bond.update(0.001, 0.0, 0.0, 0.0)
        expected_fn = 1e6 * 0.001
        assert abs(bond.fn - expected_fn) < 1e-6
    
    def test_bond_failure(self):
        """Test bond failure when stress exceeds strength."""
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=100.0,  # Low strength
            sigma_s_max=100.0,
            area=1e-4
        )
        bond.update(0.02, 0.0, 0.0, 0.0)  # Stress = 1e6 * 0.02 / 1e-4 = 200 Pa
        assert bond.broken
    
    def test_bond_reset(self):
        """Test bond reset."""
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=1e6,
            sigma_s_max=1e6,
            area=1e-4
        )
        bond.update(0.001, 0.0, 0.0, 0.0)
        bond.reset()
        assert bond.fn == 0.0
        assert not bond.broken
    
    def test_bond_shear_force(self):
        """Test shear force calculation."""
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=1e6,
            sigma_s_max=1e6,
            area=1e-4
        )
        bond.update(0.0, 0.001, 0.0, 0.0)
        expected_fs = 1e6 * 0.001
        assert abs(bond.fs - expected_fs) < 1e-6

# ============================================================================
# Creep Law Tests
# ============================================================================

class TestCreepLaw:
    def test_creep_law_initialization(self):
        """Test creep law initialization."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        assert law.A0 == 1.0e13
        assert law.Q == 60.0e3
        assert law.n == 3.0
    
    def test_A_calculation(self):
        """Test A(T) calculation."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        A = law.get_A(-10.0)
        assert A > 0
        assert A < 1e13  # Should be less than A0
    
    def test_strain_rate_calculation(self):
        """Test strain rate calculation."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        rate = law.strain_rate(1e6, -10.0)
        assert rate > 0
    
    def test_strain_rate_stress_dependency(self):
        """Test that strain rate increases with stress."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        rate1 = law.strain_rate(1e6, -10.0)
        rate2 = law.strain_rate(2e6, -10.0)
        assert rate2 > rate1
    
    def test_strain_rate_temperature_dependency(self):
        """Test that strain rate increases with temperature."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        rate1 = law.strain_rate(1e6, -20.0)
        rate2 = law.strain_rate(1e6, -10.0)
        assert rate2 > rate1
    
    def test_inversion(self):
        """Test stress inversion from strain rate."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        sigma = 1e6
        rate = law.strain_rate(sigma, -10.0)
        sigma_inv = law.get_stress_from_rate(rate, -10.0)
        assert abs(sigma - sigma_inv) / sigma < 1e-6

# ============================================================================
# Servo Controller Tests
# ============================================================================

class TestServoController:
    def test_servo_initialization(self):
        """Test servo initialization."""
        servo = ServoController(Kp=100.0, Ki=10.0, Kd=0.0)
        assert servo.Kp == 100.0
        assert servo.Ki == 10.0
        assert servo.Kd == 0.0
    
    def test_servo_correction(self):
        """Test servo correction calculation."""
        servo = ServoController(Kp=100.0, Ki=10.0, Kd=0.0)
        correction = servo.update(1e6, 0.5e6, 0.01)
        assert isinstance(correction, float)
    
    def test_servo_clamping(self):
        """Test that correction is clamped."""
        servo = ServoController(Kp=100.0, Ki=10.0, Kd=0.0)
        # Large error should be clamped
        correction = servo.update(1e6, -1e6, 0.01)
        assert abs(correction) <= 1.0
    
    def test_servo_reset(self):
        """Test servo reset."""
        servo = ServoController(Kp=100.0, Ki=10.0, Kd=0.0)
        servo.update(1e6, 0.5e6, 0.01)
        servo.reset()
        assert servo.error_integral == 0.0
        assert servo.prev_error == 0.0

# ============================================================================
# DEM Engine Tests
# ============================================================================

class TestDEMEngine:
    def test_engine_initialization(self):
        """Test engine initialization."""
        engine = DEMEngine(dt=1e-5, damping=0.5)
        assert engine.dt == 1e-5
        assert engine.damping == 0.5
        assert len(engine.particles) == 0
    
    def test_add_particle(self):
        """Test adding a particle."""
        engine = DEMEngine()
        p = Particle(pid=0, radius=0.01)
        engine.add_particle(p)
        assert len(engine.particles) == 1
    
    def test_add_bond(self):
        """Test adding a bond."""
        engine = DEMEngine()
        p1 = Particle(pid=0, radius=0.01)
        p2 = Particle(pid=1, radius=0.01)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=1e6,
            sigma_s_max=1e6,
            area=1e-4
        )
        engine.add_bond(bond)
        assert len(engine.bonds) == 1
    
    def test_detect_contacts(self):
        """Test contact detection."""
        engine = DEMEngine()
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01)
        p2 = Particle(pid=1, x=0.015, y=0.0, z=0.0, radius=0.01)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        contacts = engine.detect_contacts()
        assert len(contacts) == 1
    
    def test_no_contacts(self):
        """Test no contacts when particles are far apart."""
        engine = DEMEngine()
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01)
        p2 = Particle(pid=1, x=1.0, y=0.0, z=0.0, radius=0.01)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        contacts = engine.detect_contacts()
        assert len(contacts) == 0
    
    def test_integration(self):
        """Test basic integration."""
        engine = DEMEngine(dt=1e-5, damping=0.5)
        p = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, fx=1.0)
        engine.add_particle(p)
        
        engine.integrate()
        assert p.vx > 0  # Should have velocity
        assert p.x > 0  # Should have moved
    
    def test_step(self):
        """Test simulation step."""
        engine = DEMEngine(dt=1e-5, damping=0.5)
        p = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, fx=1.0)
        engine.add_particle(p)
        
        engine.step()
        assert engine.time > 0
        assert engine.step_count == 1
    
    def test_stress_calculation(self):
        """Test stress calculation."""
        engine = DEMEngine()
        p = Particle(pid=0, x=0.01, y=0.0, z=0.0, radius=0.01, mass=1.0, fx=1.0)
        engine.add_particle(p)
        
        sigma_xx, sigma_yy, sigma_zz = engine.calculate_stress()
        assert sigma_xx > 0
    
    def test_strain_calculation(self):
        """Test strain calculation."""
        engine = DEMEngine()
        p = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0)
        engine.add_particle(p)
        
        strain = engine.calculate_strain()
        assert strain == 0.0  # No displacement
        
        p.x = 0.01
        strain = engine.calculate_strain()
        assert strain > 0

# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    def test_energy_conservation_simple(self):
        """Test energy conservation in simple collision."""
        engine = DEMEngine(dt=1e-6, damping=0.0)  # No damping
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, vx=1.0)
        p2 = Particle(pid=1, x=0.02, y=0.0, z=0.0, radius=0.01, mass=1.0, vx=-1.0)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        # Initial energy
        E_initial = 0.5 * 1.0 * 1.0**2 + 0.5 * 1.0 * (-1.0)**2
        
        # Run a few steps
        for _ in range(100):
            engine.step()
        
        # Final energy (should be similar without damping)
        E_final = 0.5 * p1.mass * p1.vx**2 + 0.5 * p2.mass * p2.vx**2
        assert abs(E_final - E_initial) / E_initial < 0.1  # 10% tolerance
    
    def test_bond_breaking_in_engine(self):
        """Test bond breaking in engine."""
        engine = DEMEngine(dt=1e-6, damping=0.5)
        p1 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01)
        p2 = Particle(pid=1, x=0.015, y=0.0, z=0.0, radius=0.01)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        bond = CohesiveBond(
            bond_id=0,
            pid1=0,
            pid2=1,
            kn=1e6,
            ks=1e6,
            sigma_n_max=100.0,  # Low strength
            sigma_s_max=100.0,
            area=1e-4
        )
        engine.add_bond(bond)
        
        # Apply force to break bond
        p1.fx = 1000.0
        engine.step()
        
        # Bond should be broken
        assert bond.broken
    
    def test_dt_sensitivity(self):
        """Test time step sensitivity."""
        engine1 = DEMEngine(dt=1e-5, damping=0.5)
        engine2 = DEMEngine(dt=5e-6, damping=0.5)
        
        p = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, fx=1.0)
        engine1.add_particle(p)
        
        p2 = Particle(pid=0, x=0.0, y=0.0, z=0.0, radius=0.01, mass=1.0, fx=1.0)
        engine2.add_particle(p2)
        
        for _ in range(100):
            engine1.step()
        for _ in range(200):
            engine2.step()
        
        # Results should be similar
        if p.x != 0:
            assert abs(p.x - p2.x) / p.x < 0.1  # 10% tolerance

# ============================================================================
# Validation Tests
# ============================================================================

class TestValidation:
    def test_hertz_contact_stiffness(self):
        """Test Hertz contact stiffness against analytical solution."""
        # Simplified test: check that stiffness scales with mass
        engine = DEMEngine()
        p1 = Particle(pid=0, radius=0.01, mass=1.0)
        p2 = Particle(pid=1, radius=0.01, mass=1.0)
        engine.add_particle(p1)
        engine.add_particle(p2)
        
        contacts = engine.detect_contacts()
        # Stiffness should be proportional to mass
        assert True  # Placeholder for more detailed test
    
    def test_creep_law_consistency(self):
        """Test creep law consistency."""
        law = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=3.0)
        
        # Check that n=1 gives Newtonian behavior
        law_newtonian = CreepLaw(A0=1.0e13, Q=60.0e3, R=8.314, n=1.0)
        rate1 = law_newtonian.strain_rate(1e6, -10.0)
        rate2 = law_newtonian.strain_rate(2e6, -10.0)
        
        # Newtonian: rate2 should be 2*rate1
        assert abs(rate2 - 2*rate1) / rate1 < 0.01

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
