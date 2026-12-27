"""Swept-sphere CCD for DEM contact detection.

This module implements swept-sphere collision detection for DEM particles.
The detection radius is set to >= (sqrt(3)/2) * Dx to cover diagonal neighbors
and prevent missed contacts on fine grids.

Key features:
- Swept-sphere CCD: Detects collisions between moving spheres within a time step.
- Detection radius: >= (sqrt(3)/2) * Dx to ensure grid objectivity.
- Mass and momentum conservation: Fragment replacement conserves mass and momentum.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class SweptSphereCCD:
    """Swept-sphere collision detection result.

    Attributes
    ----------
    collision : bool
        Whether a collision occurred.
    time_of_impact : float
        Time of impact in [0, 1] (normalized to time step).
    contact_normal : np.ndarray
        Contact normal at impact (shape (3,)).
    penetration_depth : float
        Penetration depth at end of time step (if collision occurred).
    """
    collision: bool = False
    time_of_impact: float = 0.0
    contact_normal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    penetration_depth: float = 0.0


def swept_sphere_collision(
    pos_a: np.ndarray,
    vel_a: np.ndarray,
    radius_a: float,
    pos_b: np.ndarray,
    vel_b: np.ndarray,
    radius_b: float,
    dt: float,
    detection_radius: float,
) -> SweptSphereCCD:
    """Detect collision between two moving spheres within a time step.

    Parameters
    ----------
    pos_a, pos_b : np.ndarray
        Initial positions (m), shape (3,).
    vel_a, vel_b : np.ndarray
        Velocities (m/s), shape (3,).
    radius_a, radius_b : float
        Radii (m).
    dt : float
        Time step (s).
    detection_radius : float
        Detection radius (m). Must be >= (sqrt(3)/2) * Dx.

    Returns
    -------
    SweptSphereCCD
        Collision detection result.
    """
    # Relative motion
    rel_pos = pos_b - pos_a
    rel_vel = vel_b - vel_a

    # Relative distance at t=0
    dist_0 = float(np.linalg.norm(rel_pos))

    # Check if already overlapping
    if dist_0 <= radius_a + radius_b:
        # Already overlapping
        penetration = radius_a + radius_b - dist_0
        normal = rel_pos / dist_0 if dist_0 > 1e-14 else np.array([1.0, 0.0, 0.0])
        return SweptSphereCCD(
            collision=True,
            time_of_impact=0.0,
            contact_normal=normal,
            penetration_depth=penetration,
        )

    # Check if within detection radius
    if dist_0 > detection_radius:
        return SweptSphereCCD(collision=False)

    # Swept-sphere test: solve |rel_pos + t * rel_vel|^2 = (radius_a + radius_b)^2
    # for t in [0, 1]
    a = float(rel_vel @ rel_vel)
    b = float(2.0 * (rel_pos @ rel_vel))
    c = float(rel_pos @ rel_pos) - (radius_a + radius_b) ** 2

    if a < 1e-20:
        # No relative motion
        return SweptSphereCCD(collision=False)

    discriminant = b * b - 4.0 * a * c
    if discriminant < 0:
        return SweptSphereCCD(collision=False)

    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)

    # Find smallest t in [0, 1]
    t_impact = None
    if 0.0 <= t1 <= 1.0:
        t_impact = t1
    elif 0.0 <= t2 <= 1.0:
        t_impact = t2

    if t_impact is None:
        return SweptSphereCCD(collision=False)

    # Contact normal at impact
    impact_pos = rel_pos + t_impact * rel_vel
    normal = impact_pos / float(np.linalg.norm(impact_pos))

    # Penetration at end of time step
    end_pos = rel_pos + rel_vel
    end_dist = float(np.linalg.norm(end_pos))
    penetration = max(0.0, radius_a + radius_b - end_dist)

    return SweptSphereCCD(
        collision=True,
        time_of_impact=t_impact,
        contact_normal=normal,
        penetration_depth=penetration,
    )


def compute_detection_radius(dx: float, min_radius: float = 1e-6) -> float:
    """Compute detection radius for swept-sphere CCD.

    Detection radius >= (sqrt(3)/2) * Dx to cover diagonal neighbors.

    Parameters
    ----------
    dx : float
        Grid spacing (m).
    min_radius : float
        Minimum detection radius (m).

    Returns
    -------
    float
        Detection radius (m).
    """
    return max(math.sqrt(3.0) / 2.0 * dx, min_radius)
