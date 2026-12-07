"""Regression test for the round-35 (m30633) lattice-seed fix.

The monodisperse ``_lattice_packing`` branch used to skip the overlap
projection that the polydisperse branch (and ``_random_packing``) always ran.
A 5 %-of-diameter jitter on a lattice whose inter-grain gap is only 0.1 % of a
diameter therefore left ~150 overlapping pairs in the *seeded* state: the
first settle step read a 20x-P spike and the constant-P servo spent the whole
compaction phase chasing it (the round-1 quick benchmark measured
``p_bulk ~ 70 Pa`` against a 1000 Pa target).

This test asserts the seeded monodisperse lattice is contact-free (the same
hard precondition the polydisperse branch already had).  It fails on the
pre-fix code (149 overlapping pairs) and passes on the fixed code (0).
"""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from plane_shear_2d import PlaneShear2DCase, _lattice_packing, _wall_row


def _count_overlaps(pos, rad, width, y_lo, y_hi) -> int:
    """#pairs closer than r_i + r_j (periodic in x), mirroring _relax_overlaps."""
    tree = cKDTree(pos, boxsize=(width, 10.0 * (y_hi - y_lo + 0.1)))
    pairs = tree.query_pairs(r=2.0 * float(rad.max()) * 1.001,
                             output_type="ndarray")
    n = 0
    for i, j in pairs:
        dx = pos[j, 0] - pos[i, 0]
        dx -= width * np.round(dx / width)
        dy = pos[j, 1] - pos[i, 1]
        if np.hypot(dx, dy) < rad[i] + rad[j]:
            n += 1
    return n


def test_monodisperse_lattice_seed_is_contact_free():
    case = PlaneShear2DCase(
        I_target=0.05, seed=20261112, n_particles=200,
        radius=0.005, width=0.24, gap=0.092,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=10.0, shear_settle_strain=0.2,
        strain_measure=0.3, sample_every=20,
        init_mode="lattice", polydispersity=0.0,
        wall_translate=True,
    )
    bottom, _ = _wall_row(case, 1.0 * case.radius, 0.0)
    top, _ = _wall_row(case, 1.0 * case.radius + case.gap + 2.0 * case.radius, 0.5)
    y_lo = bottom[0, 1] + case.radius + case.radius
    y_hi = top[0, 1] - case.radius - case.radius
    pos, rad = _lattice_packing(case, y_lo, y_hi)
    assert len(pos) == case.n_particles
    n_overlap = _count_overlaps(pos, rad, case.width, y_lo, y_hi)
    assert n_overlap == 0, (
        f"monodisperse lattice seed has {n_overlap} overlapping pairs; "
        f"the constant-P servo cannot start from a pre-loaded seed")


def test_polydisperse_lattice_seed_is_contact_free():
    """The w>0 branch already projected; keep it green as a guard."""
    case = PlaneShear2DCase(
        I_target=0.05, seed=20261112, n_particles=200,
        radius=0.005, width=0.24, gap=0.092,
        normal_stress=1000.0, density=2500.0,
        kn=1.0e5, kt_ratio=0.5, zeta=0.2,
        mu_p=0.4, mu_rolling=0.0,
        settle_time_units=10.0, shear_settle_strain=0.2,
        strain_measure=0.3, sample_every=20,
        init_mode="lattice", polydispersity=0.25,
        wall_translate=True,
    )
    bottom, _ = _wall_row(case, 1.0 * case.radius, 0.0)
    top, _ = _wall_row(case, 1.0 * case.radius + case.gap + 2.0 * case.radius, 0.5)
    y_lo = bottom[0, 1] + case.radius + case.radius
    y_hi = top[0, 1] - case.radius - case.radius
    pos, rad = _lattice_packing(case, y_lo, y_hi)
    n_overlap = _count_overlaps(pos, rad, case.width, y_lo, y_hi)
    assert n_overlap == 0
