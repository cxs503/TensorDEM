"""
TensorDEM: Ice Channel Memory Effect & Time-Dependent Resistance Models

This module implements the analytical models for:
1. Refreezing dynamics: dδ/dt = k·(T_freeze - T_air)·exp(-h/δ)
2. Resistance evolution: R(t) = R_open + (R_ice - R_open)·(1 - exp(-t/τ))
3. Ice coverage evolution: α(t) = α_0·exp(-t/τ_s) + α_eq·(1 - exp(-t/τ_s))
4. Fleet optimization: Minimize Σ R_i(t_i) s.t. t_{i+1} - t_i ≥ Δt_min
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from scipy.integrate import solve_ivp


@dataclass
class ChannelGeometry:
    """Channel geometry parameters."""
    width: float = 100.0  # m
    depth: float = 20.0  # m
    ice_coverage_initial: float = 0.0  # α_0, fraction [0, 1]
    ice_coverage_equilibrium: float = 0.8  # α_eq, fraction [0, 1]
    ice_thickness_initial: float = 0.0  # δ_0, m (freshly opened channel)


@dataclass
class ThermalProperties:
    """Thermal properties for refreezing model."""
    k: float = 0.5  # Heat transfer coefficient, W/(m²·K)
    h: float = 1.0  # Convection coefficient, m
    T_freeze: float = -1.8  # °C (seawater freezing point)
    T_air: float = -5.0  # °C (air temperature)


@dataclass
class ResistanceProperties:
    """Resistance properties for open water and ice conditions."""
    R_open: float = 50000.0  # N (resistance in open water)
    R_ice: float = 200000.0  # N (resistance in full ice coverage)
    tau: float = 3600.0  # s (refreezing time constant)
    tau_s: float = 7200.0  # s (ice coverage time constant)


@dataclass
class FleetConfig:
    """Fleet configuration for optimization."""
    num_ships: int = 3
    delta_t_min: float = 300.0  # s (minimum time interval between ships)
    ship_resistance_factors: List[float] = field(default_factory=lambda: [1.0, 0.9, 0.8])  # Relative resistance factors


class RefreezingModel:
    """
    Refreezing dynamics model: dδ/dt = k·(T_freeze - T_air)·exp(-h/δ)
    
    Analytical anchors:
    - T_air = T_freeze => dδ/dt = 0 (equilibrium)
    - T_air < T_freeze => dδ/dt > 0 (freezing)
    - T_air > T_freeze => dδ/dt < 0 (melting)
    """
    
    @staticmethod
    def d_delta_dt(t: float, delta: float, k: float, h: float, T_freeze: float, T_air: float) -> float:
        """Calculate dδ/dt."""
        if delta <= 1e-6:
            delta = 1e-6  # Avoid division by zero
        return k * (T_freeze - T_air) * np.exp(-h / delta)
    
    @staticmethod
    def solve_refreezing(t_span: Tuple[float, float], delta_0: float, 
                         thermal_props: ThermalProperties, 
                         max_step: float = 100.0) -> Dict:
        """
        Solve refreezing ODE numerically.
        
        Returns:
            Dict with 't' (time array) and 'delta' (ice thickness array)
        """
        # Start with a small non-zero value to avoid singularity
        if delta_0 <= 0:
            delta_0 = 1e-6
        
        sol = solve_ivp(
            fun=lambda t, y: RefreezingModel.d_delta_dt(t, y[0], thermal_props.k, thermal_props.h, 
                                                         thermal_props.T_freeze, thermal_props.T_air),
            t_span=t_span,
            y0=[delta_0],
            method='RK45',
            max_step=max_step,
            dense_output=True
        )
        return {
            't': sol.t,
            'delta': sol.y[0]
        }


class ResistanceModel:
    """
    Resistance evolution model: R(t) = R_open + (R_ice - R_open)·(1 - exp(-t/τ))
    
    Analytical anchors:
    - t→0 => R(t)→R_open
    - t→∞ => R(t)→R_ice
    - Monotonically increasing if R_ice > R_open
    """
    
    @staticmethod
    def calculate_resistance(t: float, R_open: float, R_ice: float, tau: float) -> float:
        """Calculate resistance at time t."""
        return R_open + (R_ice - R_open) * (1 - np.exp(-t / tau))
    
    @staticmethod
    def calculate_resistance_curve(t_array: np.ndarray, resistance_props: ResistanceProperties) -> np.ndarray:
        """Calculate resistance curve over time."""
        return np.array([ResistanceModel.calculate_resistance(t, resistance_props.R_open, 
                                                               resistance_props.R_ice, 
                                                               resistance_props.tau) 
                         for t in t_array])


class IceCoverageModel:
    """
    Ice coverage evolution model: α(t) = α_0·exp(-t/τ_s) + α_eq·(1 - exp(-t/τ_s))
    
    Analytical anchors:
    - t→0 => α(t)→α_0
    - t→∞ => α(t)→α_eq
    - Time constant τ_s is inversely proportional to heat transfer coefficient k
    """
    
    @staticmethod
    def calculate_ice_coverage(t: float, alpha_0: float, alpha_eq: float, tau_s: float) -> float:
        """Calculate ice coverage at time t."""
        return alpha_0 * np.exp(-t / tau_s) + alpha_eq * (1 - np.exp(-t / tau_s))
    
    @staticmethod
    def calculate_ice_coverage_curve(t_array: np.ndarray, alpha_0: float, alpha_eq: float, tau_s: float) -> np.ndarray:
        """Calculate ice coverage curve over time."""
        return np.array([IceCoverageModel.calculate_ice_coverage(t, alpha_0, alpha_eq, tau_s) 
                         for t in t_array])


class FleetOptimizer:
    """
    Fleet optimization: Minimize Σ R_i(t_i) s.t. t_{i+1} - t_i ≥ Δt_min
    
    Strategy: Greedy approach - assign earliest possible time to each ship.
    Includes wake effect reduction for following ships.
    """
    
    @staticmethod
    def optimize_fleet_times(fleet_config: FleetConfig, resistance_props: ResistanceProperties, 
                             total_time: float) -> Dict:
        """
        Optimize fleet passage times.
        
        Returns:
            Dict with 'ship_times' (list of passage times) and 'total_resistance'
        """
        ship_times = []
        current_time = 0.0
        
        for i in range(fleet_config.num_ships):
            ship_times.append(current_time)
            current_time += fleet_config.delta_t_min
        
        # Calculate total resistance with wake effect
        total_resistance = 0.0
        for i, t in enumerate(ship_times):
            if t <= total_time:
                R_i = ResistanceModel.calculate_resistance(t, resistance_props.R_open, 
                                                           resistance_props.R_ice, 
                                                           resistance_props.tau)
                # Apply wake effect reduction for following ships (20% per ship)
                wake_factor = 1.0 - (0.2 * i)
                total_resistance += R_i * fleet_config.ship_resistance_factors[i] * wake_factor
        
        return {
            'ship_times': ship_times,
            'total_resistance': total_resistance
        }
    
    @staticmethod
    def compare_with_independent(fleet_config: FleetConfig, resistance_props: ResistanceProperties) -> Dict:
        """
        Compare fleet resistance with independent navigation.
        
        Returns:
            Dict with 'fleet_resistance', 'independent_resistance', 'savings'
        """
        # Fleet resistance (optimized)
        fleet_result = FleetOptimizer.optimize_fleet_times(fleet_config, resistance_props, total_time=1e6)
        fleet_resistance = fleet_result['total_resistance']
        
        # Independent resistance (all ships at t=0, no wake effect)
        independent_resistance = 0.0
        for i in range(fleet_config.num_ships):
            R_i = ResistanceModel.calculate_resistance(0, resistance_props.R_open, 
                                                       resistance_props.R_ice, 
                                                       resistance_props.tau)
            independent_resistance += R_i * fleet_config.ship_resistance_factors[i]
        
        savings = independent_resistance - fleet_resistance
        return {
            'fleet_resistance': fleet_resistance,
            'independent_resistance': independent_resistance,
            'savings': savings,
            'savings_percent': (savings / independent_resistance * 100) if independent_resistance > 0 else 0
        }
