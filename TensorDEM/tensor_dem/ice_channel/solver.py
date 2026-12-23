"""
TensorDEM: Ice Channel Memory Effect Solver

Unified interface for running refreezing, resistance, and fleet optimization models.
"""

import numpy as np
from typing import Dict, List
from .models import (
    ChannelGeometry, ThermalProperties, ResistanceProperties, FleetConfig,
    RefreezingModel, ResistanceModel, IceCoverageModel, FleetOptimizer
)


class IceChannelSolver:
    """
    Unified solver for ice channel memory effect analysis.
    """
    
    def __init__(self, geometry: ChannelGeometry, thermal_props: ThermalProperties, 
                 resistance_props: ResistanceProperties, fleet_config: FleetConfig):
        self.geometry = geometry
        self.thermal_props = thermal_props
        self.resistance_props = resistance_props
        self.fleet_config = fleet_config
    
    def run_refreezing(self, t_max: float = 86400.0) -> Dict:
        """
        Run refreezing simulation.
        
        Args:
            t_max: Maximum simulation time (seconds)
            
        Returns:
            Dict with 't', 'delta', 'd_delta_dt'
        """
        result = RefreezingModel.solve_refreezing(
            t_span=(0, t_max),
            delta_0=self.geometry.ice_thickness_initial,
            thermal_props=self.thermal_props
        )
        
        # Calculate dδ/dt for each time point
        d_delta_dt = np.array([
            RefreezingModel.d_delta_dt(t, delta, self.thermal_props.k, self.thermal_props.h,
                                       self.thermal_props.T_freeze, self.thermal_props.T_air)
            for t, delta in zip(result['t'], result['delta'])
        ])
        
        return {
            't': result['t'],
            'delta': result['delta'],
            'd_delta_dt': d_delta_dt
        }
    
    def run_resistance_evolution(self, t_max: float = 86400.0, num_points: int = 1000) -> Dict:
        """
        Run resistance evolution simulation.
        
        Args:
            t_max: Maximum simulation time (seconds)
            num_points: Number of time points
            
        Returns:
            Dict with 't', 'R'
        """
        t_array = np.linspace(0, t_max, num_points)
        R_array = ResistanceModel.calculate_resistance_curve(t_array, self.resistance_props)
        
        return {
            't': t_array,
            'R': R_array
        }
    
    def run_ice_coverage_evolution(self, t_max: float = 86400.0, num_points: int = 1000) -> Dict:
        """
        Run ice coverage evolution simulation.
        
        Args:
            t_max: Maximum simulation time (seconds)
            num_points: Number of time points
            
        Returns:
            Dict with 't', 'alpha'
        """
        t_array = np.linspace(0, t_max, num_points)
        alpha_array = IceCoverageModel.calculate_ice_coverage_curve(
            t_array, 
            self.geometry.ice_coverage_initial,
            self.geometry.ice_coverage_equilibrium,
            self.resistance_props.tau_s
        )
        
        return {
            't': t_array,
            'alpha': alpha_array
        }
    
    def run_fleet_optimization(self, total_time: float = 1e6) -> Dict:
        """
        Run fleet optimization.
        
        Args:
            total_time: Total time window for optimization
            
        Returns:
            Dict with 'ship_times', 'total_resistance', 'comparison'
        """
        optimization_result = FleetOptimizer.optimize_fleet_times(
            self.fleet_config, self.resistance_props, total_time
        )
        
        comparison_result = FleetOptimizer.compare_with_independent(
            self.fleet_config, self.resistance_props
        )
        
        return {
            'ship_times': optimization_result['ship_times'],
            'total_resistance': optimization_result['total_resistance'],
            'comparison': comparison_result
        }
    
    def run_full_analysis(self, t_max: float = 86400.0) -> Dict:
        """
        Run full analysis including refreezing, resistance, ice coverage, and fleet optimization.
        
        Args:
            t_max: Maximum simulation time (seconds)
            
        Returns:
            Dict with all results
        """
        return {
            'refreezing': self.run_refreezing(t_max),
            'resistance': self.run_resistance_evolution(t_max),
            'ice_coverage': self.run_ice_coverage_evolution(t_max),
            'fleet': self.run_fleet_optimization(t_max)
        }
