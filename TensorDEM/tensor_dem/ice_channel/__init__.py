"""
TensorDEM: Ice Channel Memory Effect Module

This module provides analytical models for ice channel memory effect and time-dependent resistance evolution.
"""

from .models import (
    ChannelGeometry, ThermalProperties, ResistanceProperties, FleetConfig,
    RefreezingModel, ResistanceModel, IceCoverageModel, FleetOptimizer
)
from .solver import IceChannelSolver

__all__ = [
    'ChannelGeometry', 'ThermalProperties', 'ResistanceProperties', 'FleetConfig',
    'RefreezingModel', 'ResistanceModel', 'IceCoverageModel', 'FleetOptimizer',
    'IceChannelSolver'
]
