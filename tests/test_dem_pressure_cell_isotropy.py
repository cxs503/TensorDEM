"""Regression test for DEM-PRESSURE-CELL-ISOTROPY (m31142 R1).

The R0 harness seeded a 10x10x10 lattice with cell = L/10 = 10 diameters and
no perturbation.  The particles then fell in vertical columns with no
horizontal interaction, so the bulk stress was degenerate (P_xx = P_yy = 0
exactly, K = nan) and the anisotropy was a vacuous 0/0 -> 0 "PASS".

The R1 fix seeds a dense block (cell = 2.2R) at the bottom centre with a
small deterministic perturbation that is symmetric under x<->y, so the
particles interact horizontally and consolidate into a proper packing with
P_xx = P_yy != 0.

This test runs a short (2000-step) consolidation and asserts that the bulk
region is non-degenerate (has contacts, non-vanishing horizontal stress) and
x<->y symmetric (P_xx == P_yy).  It FAILs on the R0 seeding (no contacts,
degenerate stress) and PASSes on the R1 seeding.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(
    REPO, "benchmarks", "DEM-PRESSURE-CELL-ISOTROPY"))

from run import build_case, bulk_virial_stress  # noqa: E402


def _case_params() -> dict:
    with open(os.path.join(
            REPO, "benchmarks", "DEM-PRESSURE-CELL-ISOTROPY", "case.json")) as fh:
        return json.load(fh)["params"]


def test_seeding_produces_non_degenerate_symmetric_bulk_stress():
    params = _case_params()
    pack, L, R, wl = build_case(params)

    # short consolidation: enough to establish contacts, not a full run
    for _ in range(2000):
        pack.step()

    sig, n_bulk = bulk_virial_stress(pack, L, wl)
    Pxx, Pyy, Pzz = -sig[0, 0], -sig[1, 1], -sig[2, 2]

    # 1. the bulk region must contain contacts (not an empty slice)
    assert n_bulk > 0, (
        f"bulk region empty (n_bulk={n_bulk}): the wall layer is comparable "
        f"to the pile height, or the particles never interacted horizontally")

    # 2. the horizontal stress must be non-vanishing (not a degenerate 0/0)
    scale = max(1.0, abs(Pzz))
    assert abs(Pxx + Pyy) > 1e-6 * scale, (
        f"degenerate horizontal stress Pxx+Pyy={Pxx + Pyy:.3e} "
        f"(Pxx={Pxx:.3e}, Pyy={Pyy:.3e}, Pzz={Pzz:.3e}): the particles "
        f"settled in vertical columns with no horizontal contacts")

    # 3. the protocol is symmetric under x<->y, so Pxx must equal Pyy
    #    (the anisotropy must be at the noise level, not a directional bias)
    denom = 0.5 * (Pxx + Pyy)
    aniso = (Pxx - Pyy) / denom if abs(denom) > 1e-30 else 0.0
    assert abs(aniso) <= 0.1, (
        f"horizontal anisotropy {aniso:.3f} exceeds the 0.1 tolerance: "
        f"Pxx={Pxx:.3e}, Pyy={Pyy:.3e}")


if __name__ == "__main__":
    test_seeding_produces_non_degenerate_symmetric_bulk_stress()
    print("PASS")
