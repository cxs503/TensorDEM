"""Regression: wall-contact tangential-spring history must be keyed by
physical contact identity (disk, segment), not by position in the contact
list.

Root cause of the DEM-TAYLOR-COUETTE-GRANULAR plug-flow failure (m30920):
the granular2d engine keyed wall/hull contacts by their position in the
contact list (``n*n + arange``).  As a rotating wall's segment contacts
enter and leave every step, the list shuffles and a persistent contact's
Cundall-Strack tangential-spring displacement ``xi`` is silently reset to
zero, so the wall friction drive is far weaker than a true Cundall-Strack
wall.  The granular assembly then rotates quasi-rigidly (plug flow) instead
of sustaining the Couette shear profile.

Discriminator used here: disk A (higher index) is dragged by a moving floor
until its tangential spring saturates at the Coulomb cap.  Disk B (lower
index) is then dropped into the floor, so the contact list becomes
``[B, A]`` and A's list position shifts from 0 to 1.  With identity-based
keying A's tangential force is continuous; with position-based keying it
collapses to ~0 for the ~20-step spring rebuild time.
"""
from __future__ import annotations

import numpy as np

from tensordem.granular2d.engine import DiskConfig, DiskSystem


def _config() -> DiskConfig:
    return DiskConfig(kn=1.0e4, kt_ratio=0.5, zeta=0.3, mu=0.5,
                      mu_rolling=0.0, density=2500.0, thickness=0.01,
                      gravity=(0.0, -9.81), dt=1.0e-5)


def _wall_ft(sys_: DiskSystem, disk: int) -> float:
    """Tangential force magnitude on ``disk`` from wall contacts."""
    c = sys_.contacts
    m = (c["i"] == disk) & (c["kind"] == 1)
    return float(c["ft"][m].sum()) if m.any() else 0.0


def test_wall_tangential_memory_survives_contact_shuffle():
    r = 0.05
    floor = np.array([[[-1.0, 0.0], [1.0, 0.0]]])
    # disk A = index 1 (x=+0.5, settles onto the floor), disk B = index 0
    # (x=-0.5, starts high, not in contact)
    sys_ = DiskSystem([[-0.5, 2.0 * r], [0.5, r]], [r, r], _config(),
                      walls=floor, wall_velocity=[[0.1, 0.0]])
    sys_.step(200)  # A settles; tangential spring saturates at the cap
    f_before = _wall_ft(sys_, 1)
    # sanity: A is in contact and being dragged (force near the Coulomb cap)
    m_a = 2500.0 * np.pi * r**2 * 0.01
    assert f_before > 0.3 * (0.5 * m_a * 9.81)

    # drop B (lower index) into the floor: contact list becomes [B, A],
    # shuffling A's list position from 0 to 1
    sys_.pos[0] = [-0.5, r - 0.002]
    sys_.vel[0] = [0.0, 0.0]
    sys_.step(1)
    f_after = _wall_ft(sys_, 1)

    # identity-keyed history is preserved; position-keyed history resets
    # (f_after/f_before ~ 1.0 fixed vs ~ 0.02 with the old keying)
    assert f_after > 0.5 * f_before, (
        f"wall tangential memory lost on contact shuffle: "
        f"f_before={f_before:.5g} f_after={f_after:.5g}")
