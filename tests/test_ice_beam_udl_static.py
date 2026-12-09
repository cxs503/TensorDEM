"""Regression tests for the rate-free UDL static solution (m30981).

Round 1 (m30921) failed the DEM-ICE-PLATE-BENDING-MOMENT benchmark with an 18x
deflection error because it drove the beam with explicit time integration for too
few steps (the beam was far from equilibrium: reaction 236 N against a 1000 N
load).  The fix solves the equilibrium rate-free (assembled translational
stiffness of the solver's own live bond list) via
:func:`tensordem.ice_beam_bending.static_solution_udl` and uses a fine lattice
(``h/d >= 20``) so the bonded-particle beam's bending stiffness converges to the
continuum ``E*I``.

These tests pin the two properties that were broken:
1. The UDL static solution is in equilibrium (tiny force-balance residual).
2. The midspan deflection is close to Euler-Bernoulli (the coarse-lattice /
   non-equilibrium 18x error is gone).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensordem.ice_beam_bending import (  # noqa: E402
    IceBeamSpec,
    beam_model,
    static_solution_udl,
    udl_load_vector,
    deflection_profile,
    section_moment,
)

# Case constants (match benchmarks/DEM-ICE-PLATE-BENDING-MOMENT/case.json).
_L, _B, _H, _E, _W = 1.0, 0.1, 0.05, 9.0e9, 1000.0


def _spec(d: float) -> IceBeamSpec:
    return IceBeamSpec(
        length_m=_L, width_m=_B, thickness_m=_H,
        particle_diameter_m=d, density_kg_m3=917.0,
        target_young_modulus_Pa=_E, bond_strength_Pa=1.5e6,
        shear_strength_multiplier=50.0,
        contact_stiffness_N_m=1.0e5, contact_damping_Ns_m=5.0,
    )


def _eudl_ref() -> tuple[float, float]:
    I = _B * _H**3 / 12.0
    return 5.0 * _W * _L**4 / (384.0 * _E * I), _W * _L**2 / 8.0


def test_udl_load_vector_resultant():
    """The discrete UDL resultant equals the continuum w*L (no force lost)."""
    model = beam_model(_spec(0.01))  # h/d = 5, small
    f = udl_load_vector(model, _W)
    total = float(-f[:, 2].sum())
    assert total == pytest.approx(_W * model.span_m, rel=1e-12)
    # Only the top layer carries load; it points downward.
    assert np.all(f[:, 2] <= 0.0)


def test_udl_static_solution_equilibrium():
    """The rate-free UDL solution is in equilibrium (the m30921 failure mode)."""
    model = beam_model(_spec(0.01))  # h/d = 5, 6666 particles, fast
    sol = static_solution_udl(model, _W, solver="cg", rtol=1e-10, verify=True)
    # The support reaction must balance the applied UDL resultant.  The linear
    # stiffness matrix is assembled at the undeformed configuration while the
    # solver's force path evaluates the deformed configuration, so the reaction
    # closes to within O(strain) of the load -- here < 2% (the round-1 explicit
    # run left the beam 76% out of equilibrium, which is what this pins).
    assert sol.load_dof_residual_N < 0.02
    # The free-DOF residual must be small relative to the bond-force scale.
    assert sol.residual_free_dof_N < 0.05 * sol.load_N
    # The PCG must have converged.
    assert sol.pcg_relative_residual < 1e-7


@pytest.mark.slow
def test_udl_deflection_matches_euler_bernoulli():
    """Midspan deflection is close to Euler-Bernoulli at h/d = 10.

    At ``h/d = 10`` the bonded-particle beam's bending stiffness is within ~18%
    of the continuum ``E*I``; the round-1 18x (1700%) error is gone.  The full
    benchmark uses ``h/d = 20`` to meet the 10% tolerance.
    """
    model = beam_model(_spec(0.005))  # h/d = 10, 46431 particles
    sol = static_solution_udl(model, _W, solver="cg", rtol=1e-10, verify=True)
    w_ref, M_ref = _eudl_ref()
    prof = deflection_profile(model, sol.displacement)
    w_mid = float(prof["w_neutral_m"][model.midspan_index])
    rel_err = abs(w_mid - w_ref) / w_ref
    assert rel_err < 0.25, f"deflection error {rel_err:.1%} > 25%"
    # The bending moment is accurate at all resolutions (it was already OK).
    M_mid = float(section_moment(model, sol.displacement))
    assert abs(M_mid - M_ref) / M_ref < 0.10


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
