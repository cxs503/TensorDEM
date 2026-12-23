"""Direct measurement of the Kozeny constant from DEM sphere packings.

The Kozeny--Carman equation relates the intrinsic permeability of a porous
medium to its microstructure:

    k_int = phi^3 d^2 / (C (1 - phi)^2)

where ``C`` is the Kozeny constant (classical value 180 for packed spheres,
i.e. ``k0 = C/36 = 5``).  This module *inverts* the equation to measure ``C``
directly from a pore-scale Stokes flow solve:

    C = phi^3 d^2 / (k_int (1 - phi)^2)

The measurement pipeline is:

1. DEM packing at target porosity (quasi-static compression).
2. Voxelisation onto a D3Q19 lattice (periodic, porosity-preserving).
3. Pore-scale LBM Stokes flow (body-force driven, bounce-back boundaries).
4. Inversion to the Kozeny constant.

The classical value ``C = 180`` is used only as the comparison yardstick,
never as an input to the measurement.
"""
from .measure import (
    KOZENY_CONSTANT_CLASSICAL,
    KozenyDirectConfig,
    kozeny_constant,
    kozeny_constant_from_kc,
    measure_kozeny_constant,
    kozeny_constant_sweep,
)

__all__ = [
    "KOZENY_CONSTANT_CLASSICAL",
    "KozenyDirectConfig",
    "kozeny_constant",
    "kozeny_constant_from_kc",
    "measure_kozeny_constant",
    "kozeny_constant_sweep",
]
