"""Regression test: porosity-preserving bounce-back for DEM-inferred permeability.

Root cause (m32123 FAIL): the Noble--Torczynski partially-saturated bounce-back
blend ``B = eps (tau-1/2) / ((1-eps) + (tau-1/2))`` is *strictly less than* the
true solid fraction ``eps`` for every interface cell (0 < eps < 1), so the
effective fluid fraction ``1 - B`` exceeds the true fluid fraction ``1 - eps``.
The LBM therefore "sees" a more porous medium than the DEM packing actually is,
and the DEM-inferred ``k_int`` comes out ~1.2-1.3x the Kozeny--Carman value
(effective Kozeny constant C ~ 120-140 instead of 180).

The fix (``PackingBounceBack`` with ``blending="simple"``) uses ``B = eps``: the
effective fluid fraction then equals the true fluid fraction by construction, so
the pore geometry that the Stokes solve sees is the geometry the DEM packing has.

This test pins the *porosity* invariant (the quantity that drives the
permeability error); the full k_int-vs-K-C gate is the benchmark itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# benchmark runner is the case implementation under test
_BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "DEM-SEEPAGE-KOZENY-CARMAN"
sys.path.insert(0, str(_BENCH))

from run import PackingBounceBack  # noqa: E402
from tensordem.lbmdem import Lattice, LatticeShape, Sphere, solid_fraction  # noqa: E402


def _effective_porosity(bb: PackingBounceBack, L: int) -> float:
    """Effective fluid fraction 1 - B averaged over the whole lattice."""
    # B is 0 on every non-interface cell; only the interface cells carry B
    return 1.0 - float(bb.blending.sum().item()) / (L**3)


def test_simple_blending_preserves_porosity() -> None:
    """B = eps: effective porosity == true porosity (the fix)."""
    L = 16
    r = 4.0
    eps = solid_fraction((L, L, L), Sphere((L / 2, L / 2, L / 2), r), sub=4)
    phi_true = float((1.0 - eps).mean().item())
    for tau0 in (0.51, 0.8, 1.0):
        lat = Lattice(LatticeShape(L, L, L), tau0=tau0)
        bb = PackingBounceBack(lat, eps, blending="simple")
        phi_eff = _effective_porosity(bb, L)
        assert abs(phi_eff - phi_true) < 1e-12, (
            f"simple blend must preserve porosity: phi_eff={phi_eff} vs phi_true={phi_true}"
        )


def test_nt_blending_inflates_porosity() -> None:
    """Noble--Torczynski blend inflates the effective porosity (the bug)."""
    L = 16
    r = 4.0
    eps = solid_fraction((L, L, L), Sphere((L / 2, L / 2, L / 2), r), sub=4)
    phi_true = float((1.0 - eps).mean().item())
    lat = Lattice(LatticeShape(L, L, L), tau0=0.8)
    bb = PackingBounceBack(lat, eps, blending="nt")
    phi_eff_nt = _effective_porosity(bb, L)
    # the NT blend must be strictly more porous than the true geometry
    assert phi_eff_nt > phi_true + 1e-3, (
        f"NT blend should inflate porosity: phi_eff={phi_eff_nt} vs phi_true={phi_true}"
    )
    # and the inflation must be the ~0.05 magnitude that drove the 1.2-1.3x k error
    assert 0.01 < phi_eff_nt - phi_true < 0.15


def test_nt_blending_less_than_eps_everywhere() -> None:
    """B_NT < eps for every interface cell (the algebraic root cause)."""
    L = 16
    r = 4.0
    eps = solid_fraction((L, L, L), Sphere((L / 2, L / 2, L / 2), r), sub=4)
    tt = 0.8 - 0.5
    B_nt = eps * tt / ((1.0 - eps) + tt)
    iface = (eps > 1e-12) & (eps < 1.0 - 1e-12)
    assert bool(iface.any())
    assert bool((B_nt[iface] < eps[iface]).all()), "B_NT must be < eps on every interface cell"
