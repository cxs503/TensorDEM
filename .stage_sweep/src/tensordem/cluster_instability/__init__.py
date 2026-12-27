"""Cluster-instability verification surface for the dense CFD--DEM foundation.

Campaign node ``p388w3n09`` (N9).  A homogeneous settling suspension in a
periodic cell is linearly unstable to long-wavelength concentration
perturbations: the fluid pressure field responds to the local voidage and
feeds back on the particle settling velocity, so a concentration bump
settles *faster* than its surroundings and grows.  This package builds the
machine-checkable verification surface on top of
:mod:`tensordem.cfd_dem_dense`:

``model``
    The linearised two-fluid model.  The particle flux is the
    Richardson--Zaki settling flux ``phi * U(phi)`` plus a particle-phase
    diffusion ``-D_p dphi/dx``; the fluid is a quasi-steady Stokes phase
    whose pressure adjusts to the local voidage.  The dispersion relation
    ``sigma(k)`` is derived analytically from the RZ settling-velocity
    derivative and the particle-phase diffusion coefficient.

``numerics``
    The numerical channel: a periodic 1-D finite-difference solver for the
    full (non-linear) two-fluid equations.  A single-mode concentration
    perturbation ``A * cos(k x)`` is seeded and the envelope growth rate
    ``sigma_num(k)`` is measured from the perturbation amplitude.

``study``
    The four machine-checkable acceptance criteria plus the figures.

Nothing here carries ship, ice or other domain constants.
"""

from .model import (
    ClusterConfig,
    dispersion_relation,
    particle_flux,
    rz_settling_velocity,
    rz_settling_velocity_derivative,
    sigma_analytic,
)
from .numerics import (
    measure_growth_rate,
    run_one_mode,
    seed_perturbation,
    step_two_fluid,
)
from .study import (
    NODE_ID,
    THRESHOLDS,
    StudyOptions,
    make_figures,
    run_acceptance_study,
    write_results,
)

__all__ = [
    "NODE_ID",
    "THRESHOLDS",
    "ClusterConfig",
    "StudyOptions",
    "dispersion_relation",
    "make_figures",
    "measure_growth_rate",
    "particle_flux",
    "run_acceptance_study",
    "run_one_mode",
    "rz_settling_velocity",
    "rz_settling_velocity_derivative",
    "seed_perturbation",
    "sigma_analytic",
    "step_two_fluid",
    "write_results",
]
