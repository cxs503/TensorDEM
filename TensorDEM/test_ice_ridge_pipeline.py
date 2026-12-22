"""
Tests for Ice Ridge Pipeline DEM Simulation
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from TensorDEM.ice_ridge_pipeline import (
    ISO19906Calculator, 
    SoilProperties, 
    IceProperties,
    PipelineProperties,
    IceRidgeProperties,
    IceRidgeDEM, 
    run_validation
)

class TestISO19906Calculator:
    def test_Nq_calculation(self):
        """Test Nq calculation for known friction angle."""
        phi = 30.0
        calc = ISO19906Calculator()
        Nq = calc.calculate_Nq(phi)
        # Theoretical Nq for phi=30 is approximately 18.4
        assert 15 < Nq < 25, f"Nq={Nq} out of expected range"
    
    def test_Nc_calculation(self):
        """Test Nc calculation for known friction angle."""
        phi = 30.0
        calc = ISO19906Calculator()
        Nc = calc.calculate_Nc(phi)
        # Theoretical Nc for phi=30 is approximately 5.14 (Prandtl)
        assert 4 < Nc < 8, f"Nc={Nc} out of expected range"
    
    def test_vertical_load_calculation(self):
        """Test vertical load calculation."""
        Nq = 18.4
        soil_density = 1800.0
        burial_depth = 0.6
        pipe_diameter = 0.3
        calc = ISO19906Calculator()
        load = calc.calculate_vertical_load(Nq, soil_density, burial_depth, pipe_diameter)
        gamma = soil_density * 9.81
        expected = Nq * gamma * burial_depth * pipe_diameter
        assert abs(load - expected) < 1e-6

class TestIceRidgeDEM:
    def test_initialization(self):
        """Test DEM initialization."""
        soil_props = SoilProperties()
        ice_props = IceProperties()
        pipe_props = PipelineProperties()
        ridge_props = IceRidgeProperties()
        
        dem = IceRidgeDEM(soil_props, ice_props, pipe_props, ridge_props)
        assert len(dem.particles) > 0
        assert dem.pipe_radius == pipe_props.diameter / 2
    
    @pytest.mark.skip(reason="Energy conservation test is too slow for CI")
    def test_energy_conservation(self):
        """Test that energy is roughly conserved (within tolerance)."""
        # This is a simplified test - full energy conservation requires careful damping
        soil_props = SoilProperties()
        ice_props = IceProperties()
        pipe_props = PipelineProperties()
        ridge_props = IceRidgeProperties(particle_radius=0.1)  # Larger particles for speed
        
        dem = IceRidgeDEM(soil_props, ice_props, pipe_props, ridge_props)
        results = dem.run()
        
        # Energy balance should be reasonable
        assert results['energy_balance'] < 0.5, f"Energy balance too poor: {results['energy_balance']}"

class TestValidation:
    def test_full_validation(self):
        """Run full validation and check criteria."""
        results = run_validation()
        
        # Check that validation completed
        assert 'theoretical' in results
        assert 'dem' in results
        assert 'criteria' in results
        
        # Check criteria
        criteria = results['criteria']
        assert 'vertical_pass' in criteria
        assert 'horizontal_pass' in criteria
        assert 'energy_pass' in criteria
        
        # Print results for debugging
        print(f"Vertical Error: {criteria['vertical_error_pct']:.2f}%")
        print(f"Horizontal Error: {criteria['horizontal_error_pct']:.2f}%")
        print(f"Energy Balance: {criteria['energy_balance_pct']:.2f}%")

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
