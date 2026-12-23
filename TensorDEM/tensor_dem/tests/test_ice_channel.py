"""
TensorDEM: Ice Channel Memory Effect Tests

Tests for refreezing dynamics, resistance evolution, ice coverage evolution, and fleet optimization.
"""

import pytest
import numpy as np
from tensor_dem.ice_channel.models import (
    ChannelGeometry, ThermalProperties, ResistanceProperties, FleetConfig,
    RefreezingModel, ResistanceModel, IceCoverageModel, FleetOptimizer
)
from tensor_dem.ice_channel.solver import IceChannelSolver


# Test fixtures
@pytest.fixture
def thermal_props():
    return ThermalProperties(k=0.5, h=1.0, T_freeze=-1.8, T_air=-5.0)

@pytest.fixture
def resistance_props():
    return ResistanceProperties(R_open=50000.0, R_ice=200000.0, tau=3600.0, tau_s=7200.0)

@pytest.fixture
def geometry():
    return ChannelGeometry(width=100.0, depth=20.0, ice_coverage_initial=0.0, 
                          ice_coverage_equilibrium=0.8, ice_thickness_initial=0.0)

@pytest.fixture
def fleet_config():
    return FleetConfig(num_ships=3, delta_t_min=300.0, 
                       ship_resistance_factors=[1.0, 0.9, 0.8])

@pytest.fixture
def solver(thermal_props, resistance_props, geometry, fleet_config):
    return IceChannelSolver(geometry, thermal_props, resistance_props, fleet_config)


# L1: Refreezing dynamics analytical anchors
class TestRefreezingDynamics:
    def test_equilibrium_condition(self, thermal_props):
        """T_air = T_freeze => dδ/dt = 0"""
        thermal_props.T_air = thermal_props.T_freeze
        d_dt = RefreezingModel.d_delta_dt(100.0, 0.1, thermal_props.k, thermal_props.h,
                                          thermal_props.T_freeze, thermal_props.T_air)
        assert abs(d_dt) < 1e-10, f"Expected 0, got {d_dt}"
    
    def test_freezing_condition(self, thermal_props):
        """T_air < T_freeze => dδ/dt > 0"""
        thermal_props.T_air = -10.0  # Below freezing
        d_dt = RefreezingModel.d_delta_dt(100.0, 0.1, thermal_props.k, thermal_props.h,
                                          thermal_props.T_freeze, thermal_props.T_air)
        assert d_dt > 0, f"Expected positive, got {d_dt}"
    
    def test_melting_condition(self, thermal_props):
        """T_air > T_freeze => dδ/dt < 0"""
        thermal_props.T_air = 0.0  # Above freezing
        d_dt = RefreezingModel.d_delta_dt(100.0, 0.1, thermal_props.k, thermal_props.h,
                                          thermal_props.T_freeze, thermal_props.T_air)
        assert d_dt < 0, f"Expected negative, got {d_dt}"
    
    def test_refreezing_solution(self, thermal_props):
        """Refreezing solution produces valid time and delta arrays."""
        result = RefreezingModel.solve_refreezing((0, 3600), 0.0, thermal_props)
        assert len(result['t']) > 0
        assert len(result['delta']) > 0
        assert result['t'][0] == 0
        # Initial delta should be approximately 0 (may be 1e-6 due to singularity handling)
        assert result['delta'][0] < 1e-5, f"Expected ~0, got {result['delta'][0]}"
    
    def test_refreezing_monotonic_increase(self, thermal_props):
        """Ice thickness should increase monotonically when T_air < T_freeze."""
        thermal_props.T_air = -10.0
        result = RefreezingModel.solve_refreezing((0, 86400), 0.0, thermal_props)
        deltas = result['delta']
        for i in range(1, len(deltas)):
            assert deltas[i] >= deltas[i-1] - 1e-6, "Ice thickness should be non-decreasing"


# L2: Resistance evolution analytical anchors
class TestResistanceEvolution:
    def test_initial_resistance(self, resistance_props):
        """t→0 => R(t)→R_open"""
        R = ResistanceModel.calculate_resistance(0, resistance_props.R_open, 
                                                 resistance_props.R_ice, 
                                                 resistance_props.tau)
        assert abs(R - resistance_props.R_open) < 1e-6, f"Expected {resistance_props.R_open}, got {R}"
    
    def test_asymptotic_resistance(self, resistance_props):
        """t→∞ => R(t)→R_ice"""
        R = ResistanceModel.calculate_resistance(1e6, resistance_props.R_open, 
                                                 resistance_props.R_ice, 
                                                 resistance_props.tau)
        assert abs(R - resistance_props.R_ice) < 1e-3, f"Expected {resistance_props.R_ice}, got {R}"
    
    def test_monotonic_increase(self, resistance_props):
        """Resistance should be monotonically increasing."""
        t_array = np.linspace(0, 10000, 100)
        R_array = ResistanceModel.calculate_resistance_curve(t_array, resistance_props)
        for i in range(1, len(R_array)):
            assert R_array[i] >= R_array[i-1] - 1e-6, "Resistance should be non-decreasing"
    
    def test_resistance_curve_shape(self, resistance_props):
        """Resistance curve should follow exponential growth shape."""
        t_array = np.linspace(0, 10000, 100)
        R_array = ResistanceModel.calculate_resistance_curve(t_array, resistance_props)
        # Check that R(t) is between R_open and R_ice
        assert np.all(R_array >= resistance_props.R_open - 1e-6)
        assert np.all(R_array <= resistance_props.R_ice + 1e-6)


# L3: Ice coverage evolution analytical anchors
class TestIceCoverageEvolution:
    def test_initial_coverage(self):
        """t→0 => α(t)→α_0"""
        alpha = IceCoverageModel.calculate_ice_coverage(0, 0.2, 0.8, 3600.0)
        assert abs(alpha - 0.2) < 1e-6, f"Expected 0.2, got {alpha}"
    
    def test_asymptotic_coverage(self):
        """t→∞ => α(t)→α_eq"""
        alpha = IceCoverageModel.calculate_ice_coverage(1e6, 0.2, 0.8, 3600.0)
        assert abs(alpha - 0.8) < 1e-3, f"Expected 0.8, got {alpha}"
    
    def test_coverage_decay(self):
        """Ice coverage should decay from α_0 to α_eq."""
        t_array = np.linspace(0, 10000, 100)
        alpha_array = IceCoverageModel.calculate_ice_coverage_curve(t_array, 0.8, 0.2, 3600.0)
        for i in range(1, len(alpha_array)):
            assert alpha_array[i] <= alpha_array[i-1] + 1e-6, "Ice coverage should be non-increasing"
    
    def test_coverage_growth(self):
        """Ice coverage should grow from α_0 to α_eq."""
        t_array = np.linspace(0, 10000, 100)
        alpha_array = IceCoverageModel.calculate_ice_coverage_curve(t_array, 0.2, 0.8, 3600.0)
        for i in range(1, len(alpha_array)):
            assert alpha_array[i] >= alpha_array[i-1] - 1e-6, "Ice coverage should be non-decreasing"
    
    def test_tau_s_influence(self):
        """Larger τ_s should result in slower evolution."""
        t = 3600.0
        alpha_fast = IceCoverageModel.calculate_ice_coverage(t, 0.0, 1.0, 1000.0)
        alpha_slow = IceCoverageModel.calculate_ice_coverage(t, 0.0, 1.0, 10000.0)
        assert alpha_fast > alpha_slow, "Larger τ_s should result in slower evolution"


# L4: Fleet optimization
class TestFleetOptimization:
    def test_fleet_resistance_less_than_independent(self, fleet_config, resistance_props):
        """Fleet resistance should be less than sum of independent resistances."""
        comparison = FleetOptimizer.compare_with_independent(fleet_config, resistance_props)
        assert comparison['fleet_resistance'] < comparison['independent_resistance'], \
            "Fleet resistance should be less than independent resistance"
    
    def test_fleet_time_intervals(self, fleet_config, resistance_props):
        """Time intervals between ships should be ≥ Δt_min."""
        result = FleetOptimizer.optimize_fleet_times(fleet_config, resistance_props, 1e6)
        ship_times = result['ship_times']
        for i in range(1, len(ship_times)):
            assert ship_times[i] - ship_times[i-1] >= fleet_config.delta_t_min - 1e-6, \
                "Time interval should be ≥ Δt_min"
    
    def test_fleet_optimization_savings(self, fleet_config, resistance_props):
        """Fleet optimization should provide resistance savings."""
        comparison = FleetOptimizer.compare_with_independent(fleet_config, resistance_props)
        assert comparison['savings'] > 0, "Fleet optimization should provide positive savings"
        assert comparison['savings_percent'] > 0, "Savings percentage should be positive"
    
    def test_fleet_optimization_edge_case_single_ship(self, resistance_props):
        """Single ship should have same resistance as independent."""
        single_ship_config = FleetConfig(num_ships=1, delta_t_min=300.0, 
                                         ship_resistance_factors=[1.0])
        comparison = FleetOptimizer.compare_with_independent(single_ship_config, resistance_props)
        assert abs(comparison['fleet_resistance'] - comparison['independent_resistance']) < 1e-6, \
            "Single ship fleet resistance should equal independent resistance"


# L5: Negative control (melting)
class TestNegativeControl:
    def test_melting_resistance_decrease(self, resistance_props):
        """When T_air > T_freeze, resistance should decrease over time."""
        # This is a conceptual test - in reality, resistance depends on ice coverage, not directly on T_air
        # But we can test that the model allows for decreasing resistance if R_ice < R_open
        decreasing_resistance_props = ResistanceProperties(R_open=200000.0, R_ice=50000.0, tau=3600.0)
        t_array = np.linspace(0, 10000, 100)
        R_array = ResistanceModel.calculate_resistance_curve(t_array, decreasing_resistance_props)
        for i in range(1, len(R_array)):
            assert R_array[i] <= R_array[i-1] + 1e-6, "Resistance should be non-increasing"


# L6: End-to-end analysis
class TestEndToEnd:
    def test_full_analysis(self, solver):
        """Run full analysis and verify all outputs."""
        result = solver.run_full_analysis(86400.0)
        assert 'refreezing' in result
        assert 'resistance' in result
        assert 'ice_coverage' in result
        assert 'fleet' in result
        
        # Verify refreezing
        refreezing = result['refreezing']
        assert len(refreezing['t']) > 0
        assert len(refreezing['delta']) > 0
        
        # Verify resistance
        resistance = result['resistance']
        assert len(resistance['t']) > 0
        assert len(resistance['R']) > 0
        
        # Verify ice coverage
        ice_coverage = result['ice_coverage']
        assert len(ice_coverage['t']) > 0
        assert len(ice_coverage['alpha']) > 0
        
        # Verify fleet
        fleet = result['fleet']
        assert 'ship_times' in fleet
        assert 'total_resistance' in fleet
        assert 'comparison' in fleet


# L7: Additional edge cases and robustness
class TestEdgeCases:
    def test_zero_time_resistance(self, resistance_props):
        """Resistance at t=0 should be R_open."""
        R = ResistanceModel.calculate_resistance(0, resistance_props.R_open, 
                                                 resistance_props.R_ice, 
                                                 resistance_props.tau)
        assert abs(R - resistance_props.R_open) < 1e-6
    
    def test_very_large_time_resistance(self, resistance_props):
        """Resistance at very large t should approach R_ice."""
        R = ResistanceModel.calculate_resistance(1e10, resistance_props.R_open, 
                                                 resistance_props.R_ice, 
                                                 resistance_props.tau)
        assert abs(R - resistance_props.R_ice) < 1e-3
    
    def test_zero_ice_thickness_refreezing(self, thermal_props):
        """Refreezing should start from approximately zero ice thickness."""
        thermal_props.T_air = -10.0
        result = RefreezingModel.solve_refreezing((0, 3600), 0.0, thermal_props)
        assert result['delta'][0] < 1e-5, f"Expected ~0, got {result['delta'][0]}"
        assert result['delta'][-1] > 0.0, "Ice thickness should increase over time"
    
    def test_equal_ice_coverage(self):
        """If α_0 = α_eq, coverage should remain constant."""
        alpha = IceCoverageModel.calculate_ice_coverage(1000.0, 0.5, 0.5, 3600.0)
        assert abs(alpha - 0.5) < 1e-6
    
    def test_solver_initialization(self, solver):
        """Solver should initialize correctly."""
        assert solver.geometry is not None
        assert solver.thermal_props is not None
        assert solver.resistance_props is not None
        assert solver.fleet_config is not None


# Run tests
if __name__ == '__main__':
    pytest.main([__file__, '-v'])
