"""
TensorDEM: Effective Thermal Conductivity Verification Tests
=============================================================
Tests for k_eff(phi, PSD, P, T) model with CMY contact conductance.
"""

import pytest
import numpy as np
import sys
import os

# Add TensorDEM to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from TensorDEM.models.thermal.thermal_conductivity import (
    ParticleProperties,
    BedProperties,
    LogNormalPSD,
    CoordinationNumberModel,
    ContactConductance,
    EffectiveThermalConductivity,
    verify_bounds
)


# Base parameters for tests
K_S = 50.0  # W/(m·K)
K_F = 0.6   # W/(m·K)
H = 1e9     # Pa
R_MEAN = 1e-3  # m
PHI = 0.6
P = 1e5     # Pa
SIGMA_RMS = 1e-6  # m


@pytest.fixture
def particle_props():
    """Base particle properties."""
    return ParticleProperties(
        radius=R_MEAN,
        thermal_conductivity=K_S,
        hardness=H,
        rms_roughness=SIGMA_RMS,
        temperature=300.0
    )


@pytest.fixture
def bed_props():
    """Base bed properties."""
    return BedProperties(
        packing_fraction=PHI,
        fluid_conductivity=K_F,
        pressure=P,
        mean_particle_radius=R_MEAN,
        psd_sigma=0.0
    )


@pytest.fixture
def model(particle_props, bed_props):
    """Base thermal conductivity model."""
    return EffectiveThermalConductivity(
        bed_props, particle_props, K_F, use_cmy=True, seed=42
    )


class TestBoundsVerification:
    """Test Maxwell-Eucken and Wiener bounds."""
    
    def test_bounds_respected(self, model):
        """k_eff must be within Wiener bounds."""
        k_eff = model.compute_k_eff(n_particles=100)
        bounds = verify_bounds(k_eff, PHI, K_S, K_F)
        
        assert bounds['within_bounds'], \
            f"k_eff={k_eff:.4f} outside bounds [{bounds['k_lower']:.4f}, {bounds['k_upper']:.4f}]"
    
    def test_wiener_upper_bound(self, model):
        """k_eff <= Wiener upper bound."""
        k_eff = model.compute_k_eff(n_particles=100)
        bounds = verify_bounds(k_eff, PHI, K_S, K_F)
        
        assert k_eff <= bounds['k_w_upper'] + 1e-10
    
    def test_wiener_lower_bound(self, model):
        """k_eff >= Wiener lower bound."""
        k_eff = model.compute_k_eff(n_particles=100)
        bounds = verify_bounds(k_eff, PHI, K_S, K_F)
        
        assert k_eff >= bounds['k_w_lower'] - 1e-10


class TestDegradationToP74N11:
    """Test degradation to monodisperse smooth limit."""
    
    def test_smooth_limit_convergence(self, particle_props, bed_props):
        """Smooth limit (Hertz) should converge to P74-N11 value."""
        model_smooth = EffectiveThermalConductivity(
            bed_props, particle_props, K_F, use_cmy=False, seed=42
        )
        k_eff_smooth = model_smooth.compute_k_eff(n_particles=100)
        
        # Reference value from P74-N11 (monodisperse smooth)
        # Calculate theoretical value for monodisperse smooth case
        R_eff_smooth = R_MEAN / 2.0
        a_smooth = (3 * P * R_eff_smooth**2 / (4 * H))**0.5
        h_c_smooth = 2.0 * K_S / (np.pi * a_smooth)
        S_smooth = 1.0 / (1.0 + h_c_smooth * R_MEAN / K_S)
        
        term1 = 2.0 * (1.0 - np.sqrt(1.0 - PHI)) / PHI
        term2 = 2.0 * np.sqrt(1.0 - PHI) / \
                (1.0 - (K_F / (K_S * S_smooth)) * (1.0 - PHI))
        k_ref = K_F * (term1 + term2)
        
        error = abs(k_eff_smooth - k_ref) / k_ref * 100
        
        # Allow 1% error for degradation
        assert error <= 1.0, f"Degradation error {error:.2f}% > 1%"


class TestCMYvsHertz:
    """Test CMY vs Hertz contact conductance."""
    
    def test_cmy_hertz_difference_increases_with_roughness(self):
        """k_hertz - k_cmy should increase with sigma_rms/R."""
        sigma_rms_values = [0.01 * R_MEAN, 0.05 * R_MEAN, 0.1 * R_MEAN]
        differences = []
        
        for sigma_rms_val in sigma_rms_values:
            particle_props_rough = ParticleProperties(
                radius=R_MEAN,
                thermal_conductivity=K_S,
                hardness=H,
                rms_roughness=sigma_rms_val,
                temperature=300.0
            )
            
            bed_props_rough = BedProperties(
                packing_fraction=PHI,
                fluid_conductivity=K_F,
                pressure=P,
                mean_particle_radius=R_MEAN,
                psd_sigma=0.0
            )
            
            model_cmy = EffectiveThermalConductivity(
                bed_props_rough, particle_props_rough, K_F, use_cmy=True
            )
            model_hertz = EffectiveThermalConductivity(
                bed_props_rough, particle_props_rough, K_F, use_cmy=False
            )
            
            k_cmy = model_cmy.compute_k_eff(n_particles=100)
            k_hertz = model_hertz.compute_k_eff(n_particles=100)
            
            # k_hertz - k_cmy should increase with sigma_rms/R
            differences.append(k_hertz - k_cmy)
        
        # Differences should be monotonically increasing
        for i in range(1, len(differences)):
            assert differences[i] >= differences[i-1], \
                f"Difference not monotonic: {differences}"


class TestPSDWidthScan:
    """Test PSD width effects on k_eff."""
    
    def test_psd_width_scan(self, particle_props, bed_props):
        """k_eff should be positive and within bounds."""
        psd_sigma_values = [0.1, 0.3, 0.5]
        k_eff_values = []
        
        for sigma_d_d in psd_sigma_values:
            bed_props_psd = BedProperties(
                packing_fraction=PHI,
                fluid_conductivity=K_F,
                pressure=P,
                mean_particle_radius=R_MEAN,
                psd_sigma=sigma_d_d
            )
            
            model_psd = EffectiveThermalConductivity(
                bed_props_psd, particle_props, K_F, use_cmy=True
            )
            k_eff_psd = model_psd.compute_k_eff(n_particles=100)
            k_eff_values.append(k_eff_psd)
        
        # Verify values are positive and within bounds
        assert all(k > 0 for k in k_eff_values), \
            "All k_eff values should be positive"
        
        bounds = verify_bounds(k_eff_values[0], PHI, K_S, K_F)
        assert all(bounds['k_lower'] <= k <= bounds['k_upper'] for k in k_eff_values), \
            "k_eff values should be within bounds"


class TestBiotNumberScan:
    """Test Biot number effects."""
    
    def test_biot_threshold(self, particle_props):
        """Bi < 0.1 should have <= 1% error for isothermal assumption."""
        pressures_bi = [1e4, 1e5, 1e6, 1e7]
        
        for P_bi in pressures_bi:
            bed_props_bi = BedProperties(
                packing_fraction=PHI,
                fluid_conductivity=K_F,
                pressure=P_bi,
                mean_particle_radius=R_MEAN,
                psd_sigma=0.0
            )
            
            model_bi = EffectiveThermalConductivity(
                bed_props_bi, particle_props, K_F, use_cmy=True
            )
            Bi = model_bi.compute_biot_number()
            
            if Bi < 0.1:
                # Isothermal assumption should be valid
                # (error check would require internal conduction model)
                pass  # Placeholder for now
    
    def test_biot_values_reasonable(self, particle_props):
        """Biot numbers should be in reasonable range."""
        pressures_bi = [1e4, 1e5, 1e6, 1e7]
        
        for P_bi in pressures_bi:
            bed_props_bi = BedProperties(
                packing_fraction=PHI,
                fluid_conductivity=K_F,
                pressure=P_bi,
                mean_particle_radius=R_MEAN,
                psd_sigma=0.0
            )
            
            model_bi = EffectiveThermalConductivity(
                bed_props_bi, particle_props, K_F, use_cmy=True
            )
            Bi = model_bi.compute_biot_number()
            
            assert 0 < Bi < 100, f"Bi={Bi} out of reasonable range"


class TestRobustness:
    """Test numerical robustness."""
    
    def test_seed_cv(self, particle_props, bed_props):
        """Seed CV should be <= 2%."""
        k_values = []
        for seed in range(10):
            model_seed = EffectiveThermalConductivity(
                bed_props, particle_props, K_F, use_cmy=True, seed=seed
            )
            k_val = model_seed.compute_k_eff(n_particles=100)
            k_values.append(k_val)
        
        k_mean = np.mean(k_values)
        k_std = np.std(k_values)
        cv = k_std / k_mean * 100
        
        assert cv <= 2.0, f"Seed CV {cv:.2f}% > 2%"
    
    def test_grid_convergence(self, particle_props, bed_props):
        """N and 2N should differ by <= 1%."""
        model = EffectiveThermalConductivity(
            bed_props, particle_props, K_F, use_cmy=True, seed=42
        )
        k_n = model.compute_k_eff(n_particles=100)
        k_2n = model.compute_k_eff(n_particles=200)
        
        error = abs(k_2n - k_n) / k_n * 100
        
        assert error <= 1.0, f"Grid convergence error {error:.2f}% > 1%"


class TestDeltaCrit:
    """Test critical temperature difference."""
    
    def test_delta_crit_positive(self, particle_props, bed_props):
        """delta_crit should be positive."""
        model = EffectiveThermalConductivity(
            bed_props, particle_props, K_F, use_cmy=True
        )
        delta_crit = model.compute_delta_crit(T=300.0)
        
        assert delta_crit > 0, "delta_crit should be positive"
    
    def test_delta_crit_pressure_dependence(self, particle_props):
        """delta_crit should decrease with pressure."""
        pressures = [1e4, 1e5, 1e6]
        delta_crit_values = []
        
        for P in pressures:
            bed_props_p = BedProperties(
                packing_fraction=PHI,
                fluid_conductivity=K_F,
                pressure=P,
                mean_particle_radius=R_MEAN,
                psd_sigma=0.0
            )
            
            model = EffectiveThermalConductivity(
                bed_props_p, particle_props, K_F, use_cmy=True
            )
            delta_crit = model.compute_delta_crit(T=300.0)
            delta_crit_values.append(delta_crit)
        
        # delta_crit should decrease with pressure
        for i in range(1, len(delta_crit_values)):
            assert delta_crit_values[i] <= delta_crit_values[i-1], \
                "delta_crit should decrease with pressure"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
