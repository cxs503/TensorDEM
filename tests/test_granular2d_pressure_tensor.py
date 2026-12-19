"""Regression tests for ``tensordem.granular2d.stress.pressure_tensor``.

The estimator was introduced for the DEM-GRANULAR-GAS-SOUND-SPEED benchmark.
The defect it fixes: a *contact-only* virial estimator (``virial_tensor`` alone,
which is what the first version of that benchmark used to measure "P") returns
only the excess (Z-1) part of the pressure of a dilute gas -- it misses the
kinetic (ideal-gas) momentum flux, so ``c_s = sqrt(2 P / rho)`` came out ~60 %
too low and could even be negative.  ``pressure_tensor`` returns the full
momentum-flux tensor P = P_kinetic + P_contact, compression positive (same sign
convention as ``stress_invariants``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordem.granular2d.engine import DiskConfig, DiskSystem
from tensordem.granular2d.stress import (
    pressure_tensor,
    stress_invariants,
    virial_tensor,
)

KT = 1e-6  # J
MASS = 1e-6  # kg
THICKNESS = 1e-3  # m


def _config(diameter: float, kn: float = 1e3) -> DiskConfig:
    radius = 0.5 * diameter
    density = MASS / (math.pi * radius**2 * THICKNESS)
    return DiskConfig(
        kn=kn, kt_ratio=0.5, zeta=0.0, mu=0.0, mu_rolling=0.0,
        density=density, thickness=THICKNESS, gravity=(0.0, 0.0), dt=None,
    )


def _non_overlapping_positions(n: int, box: float, diameter: float, seed: int = 5):
    rng = np.random.default_rng(seed)
    pos: list[list[float]] = []
    for _ in range(n):
        for _try in range(2000):
            candidate = rng.uniform(0.0, box, size=2)
            if not pos:
                pos.append(list(candidate))
                break
            pts = np.asarray(pos)
            d = pts - candidate[None, :]
            d -= box * np.round(d / box)
            if np.min(np.linalg.norm(d, axis=1)) > diameter:
                pos.append(list(candidate))
                break
        else:  # pragma: no cover - only for impossible packings
            raise RuntimeError("could not place particle")
    return np.asarray(pos)


def _maxwellian(n: int, kT: float, mass: float, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, math.sqrt(kT / mass), size=(n, 2))
    v -= v.mean(axis=0)
    # rescale so the 2-D kinetic energy is exactly N k T  =>  v_rms^2 = 2 k T / m
    ke = 0.5 * mass * float(np.sum(v**2))
    return v * math.sqrt(n * kT / ke)


def test_two_disk_contact_pressure_matches_analytic_virial():
    """Single overlapping pair: P_contact = kn * delta * (d - delta) / (2 A)."""
    diameter, kn, area = 0.01, 1e3, 1.0
    delta = 1e-5
    sep = diameter - delta
    pos = np.array([[0.5 - 0.5 * sep, 0.5], [0.5 + 0.5 * sep, 0.5]])
    system = DiskSystem(
        pos, np.full(2, 0.5 * diameter), _config(diameter, kn),
        periodic_x=1.0, periodic_y=1.0,
    )
    system.vel = np.zeros((2, 2))
    expected = kn * delta * sep / (2.0 * area)

    tensor = pressure_tensor(system, area=area)
    p_total = 0.5 * float(np.trace(tensor))
    assert p_total == pytest.approx(expected, rel=1e-10)
    # the pair is aligned with x, so the uniaxial virial lands in P_xx only
    assert tensor[0, 0] == pytest.approx(2.0 * expected, rel=1e-10)
    assert tensor[1, 1] == pytest.approx(0.0, abs=1e-16)
    # no kinetic term here, so contact-only and full estimators agree
    p_contact = pressure_tensor(system, area=area, kinetic=False)
    assert 0.5 * float(np.trace(p_contact)) == pytest.approx(expected, rel=1e-10)
    # and the sign convention matches the shipped contact-stress invariant
    assert stress_invariants(virial_tensor(system, area=area))["pressure"] == pytest.approx(
        expected, rel=1e-10
    )
    # kinetic=False tensor is the sign-flipped virial stress
    np.testing.assert_allclose(tensor, -virial_tensor(system, area=area), rtol=1e-10)


def test_dilute_gas_pressure_equals_n_kT_at_zero_coordination():
    """Contact-free dilute gas: P = n k T exactly (ideal-gas equation of state)."""
    n, diameter, box = 300, 0.01, 1.0
    area = box * box
    system = DiskSystem(
        _non_overlapping_positions(n, box, diameter), np.full(n, 0.5 * diameter),
        _config(diameter), periodic_x=box, periodic_y=box,
    )
    system.vel = _maxwellian(n, KT, MASS)
    assert len(system.contact_forces()["i"]) == 0
    nkt = (n / area) * KT
    tensor = pressure_tensor(system, area=area)
    assert 0.5 * float(np.trace(tensor)) == pytest.approx(nkt, rel=1e-12)
    # the total kinetic energy is exact, so the trace is exact; the x/y split
    # carries the O(1/sqrt(N)) statistical scatter of one Maxwellian sample
    assert abs(tensor[0, 0] - tensor[1, 1]) < 0.15 * nkt
    assert tensor[0, 0] > 0.0 and tensor[1, 1] > 0.0


def test_contact_only_estimator_misses_kinetic_pressure_of_dilute_gas():
    """Regression: virial-only pressure is only the (Z-1) excess of a dilute gas."""
    n, diameter, box = 360, 0.01, 1.0
    area = box * box
    system = DiskSystem(
        _non_overlapping_positions(n, box, diameter), np.full(n, 0.5 * diameter),
        _config(diameter), periodic_x=box, periodic_y=box,
    )
    system.vel = _maxwellian(n, KT, MASS)
    nkt = (n / area) * KT
    phi = n * math.pi * (0.5 * diameter) ** 2 / area
    assert phi < 0.05  # dilute gate

    system.step(int(0.01 / system.dt))  # ~ one collision time per particle
    p_contact = stress_invariants(virial_tensor(system, area=area))["pressure"]
    p_total = 0.5 * float(np.trace(pressure_tensor(system, area=area)))
    p_kinetic = 0.5 * float(np.trace(pressure_tensor(system, area=area, kinetic=False)))

    # the contact part is the small excess pressure ~ 2 phi n k T, and it is
    # positive once collisions occur
    assert p_contact == pytest.approx(p_kinetic, rel=1e-10)
    assert 0.0 <= p_contact < 0.5 * nkt
    # the old estimator alone underestimates the pressure by > 80 %
    assert p_contact < 0.2 * nkt
    # the full estimator recovers P = n k T Z with Z = 1 + O(phi)
    assert p_total == pytest.approx(nkt, rel=0.15)
    assert p_total > p_contact


def test_pressure_tensor_is_symmetric_and_anisotropy_is_small():
    n, diameter, box = 360, 0.01, 1.0
    area = box * box
    system = DiskSystem(
        _non_overlapping_positions(n, box, diameter), np.full(n, 0.5 * diameter),
        _config(diameter), periodic_x=box, periodic_y=box,
    )
    system.vel = _maxwellian(n, KT, MASS)
    system.step(int(0.005 / system.dt))
    tensor = pressure_tensor(system, area=area)
    np.testing.assert_allclose(tensor, tensor.T, rtol=1e-14, atol=1e-12)
    p_kin = (n / area) * KT
    assert abs(tensor[0, 0] - tensor[1, 1]) < 0.15 * p_kin
    assert abs(tensor[0, 1]) < 0.10 * p_kin
