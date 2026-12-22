"""Brash-ice sintering and refreezing: time-evolution of ice-rubble strength.

Physical problem
----------------
Freshly formed brash ice (rubble) consists of loosely packed ice floes with
minimal inter-particle bonding.  When the pore water is sub-freezing, two
time-dependent processes strengthen the rubble:

1. **Sintering** (solid-state diffusion): ice particles in contact grow necks
   at their contact points via surface-diffusion and vapor-transport mechanisms.
   The classical Frenkel model predicts the neck radius ``a(t)`` grows as
   ``a(t) / r = C (gamma / (eta r))^(1/3) t^(1/3)`` where ``r`` is the
   particle radius, ``gamma`` the surface energy, and ``eta`` the effective
   viscosity.

2. **Refreezing** (liquid-to-solid phase change): pore water freezes at the
   particle contacts, adding liquid-bridge strength on top of the sintered
   solid neck.  The frozen layer thickness grows as ``delta_f(t) ~ sqrt(alpha t)``
   (Stefan problem), and the bond strength scales with the frozen cross-section.

Together these processes cause the brash-ice layer to gain cohesion and
macroscopic strength over time.  This answers the operational question:
*how does the channel resistance change after the channel has been used N times?*
Each transit compacts the rubble (reducing porosity) and the interstitial water
refreezes, so subsequent transits encounter a stronger, more resistant layer.

Model structure
---------------
``frenkel_sintering``  Neck growth law a(t) from Frenkel (1945), with
                        surface-diffusion and vapor-transport branches.
``refreezing``         Pore-water freeze-bond growth from the Stefan problem,
                        coupled to the porosity evolution.
``strength_evolution`` Macroscopic unconfined compressive strength (UCS) of
                        the brash layer as a function of time, derived from
                        the micro-bond strength and the evolving porosity.
``resistance_evolution`` Channel resistance R(t) for a vessel transiting the
                        aged brash layer, with the compaction parameter alpha.

Evidence grading
----------------
* Frenkel neck-growth law form: REAL (classical sintering theory, Frenkel 1945;
  validated against the analytical solution in test_frenkel_sintering).
* Surface-diffusion vs vapor-transport branching: PARAMETRIC_MODEL (the
  branching criterion depends on the exact surface-diffusion coefficient
  which varies with ice crystallography; we use the conservative surface-
  diffusion branch).
* Refreezing Stefan solution: REAL (exact Neumann solution, verified in
  tensordem.freeze_bond.thermal_profile).
* UCS vs porosity relation: PARAMETRIC_MODEL (based on the Gibson-Ashby
  cellular-solid scaling ``sigma ~ sigma_b (1-phi)^{3/2}`` with the
  freeze-bond strength sigma_b from the Ettema-Schaefer framework).
* Channel resistance evolution: REAL (the mu(I) rheology from
  tensordem.brash_ice_rheology is reused; the time-evolution enters only
  through the porosity and cohesion parameters).

References
----------
- Frenkel, J., *Viscous Flow of Crystalline Bodies Under the Action of Surface
  Tension*, J. Phys. (USSR) **9**, 385 (1945).
- Timco, G.E. & Frederking, R.W., *Ice Mechanics*, Cold Regions Science and
  Technology, 1990.
- Mellor, M., *A Mechanical Classification of Sea Ice*, CRREL Report 83-3, 1983.
- Ettema, R. & Schaefer, J.A., *Experiments on freeze-bonding between ice
  blocks in floating ice rubble*, J. Glaciology **32**(112), 397-403 (1986).
- Weeks, W.F. & Ackley, S.F., *The Growth, Structure and Properties of Sea Ice*,
  in *The Geophysics of Sea Ice* (1982).

All quantities SI (m, kg, s, K, Pa).
"""
from __future__ import annotations

from . import frenkel_sintering, refreezing, strength_evolution, resistance_evolution  # noqa: F401

__all__ = [
    "frenkel_sintering",
    "refreezing",
    "strength_evolution",
    "resistance_evolution",
]
