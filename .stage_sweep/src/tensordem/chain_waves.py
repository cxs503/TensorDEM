"""1-D linear-spring chain: exact finite-chain normal modes and wave-speed probes.

Why this module exists
----------------------
The ``DEM-1D-WAVE-CHAIN-SPEED`` benchmark asks for the long-wavelength sound
speed ``c = d sqrt(k_n/m)`` of a 1-D chain of ``N`` identical spheres joined by
linear springs, measured as the *crest arrival time* at the far end (particle
``N-1``) of a velocity impulse launched at particle 0.

The exact monatomic-chain dispersion is

    omega(q) = 2 sqrt(k_n/m) |sin(q d/2)|,

whose ``q -> 0`` group velocity is ``c``.  For a *finite* free-free chain the
correct reference is not the plane-wave sum over the full Brillouin zone (that
is the infinite-chain solution and does not respect the free boundaries): it is
the discrete normal-mode expansion

    v_{N-1}(t) = sum_{m=1}^{N-1} A_m phi_m(N-1) cos(omega_m t),

with wavenumbers ``q_m = m pi/(N d)``, mode shapes
``phi_m(n) = cos(q_m (n + 1/2) d)`` and amplitudes
``A_m = (2/N) sum_n v0(n) phi_m(n)`` (the ``m = 0`` mode is the rigid
translation, not a wave).  The crest arrival time is the global maximum of
``|v_{N-1}(t)|``; for a smooth packet this is ``t ~ pi/omega_1 = N d / c`` (the
half-period of the fundamental mode), so the measured crest speed converges to
``c`` as ``c (1 - 1/N)``.

The chain is integrated with the *same* bond law (``F = k_n * extension``) and
the *same* symplectic-Euler stepper (``v += (F/m) dt; x += v dt``) that
``tensordem.dem3d.IceDEM3D`` uses for its ``bond_model="linear"`` bonds, so the
solver-vs-theory comparison is faithful.

Conventions: SI units, centre spacing ``d = 2 * radius``, particle mass
``m = density * (4/3) pi R^3``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def particle_mass(radius: float, density: float) -> float:
    """Mass of one sphere: ``m = rho (4/3) pi R^3``."""
    return density * (4.0 / 3.0) * math.pi * radius ** 3


def long_wavelength_speed(k_n: float, mass: float, spacing: float) -> float:
    """``c = d sqrt(k_n/m)``: the ``q -> 0`` group velocity of the monatomic chain."""
    return spacing * math.sqrt(k_n / mass)


def monatomic_omega(q: np.ndarray, k_n: float, mass: float, spacing: float) -> np.ndarray:
    """Exact dispersion ``omega(q) = 2 sqrt(k_n/m) |sin(q d/2)|`` (vectorised)."""
    return 2.0 * math.sqrt(k_n / mass) * np.abs(np.sin(q * spacing / 2.0))


def recommended_dt_1d(k_n: float, mass: float) -> float:
    """Stable explicit step for a 1-D chain (mirror of ``DEM3DConfig.recommended_dt``).

    Each interior particle has ``degree = 2`` bonds, so the stiff-set bound is
    ``k = (2*2 + 1) k_n`` and the elastic limit is ``0.15 sqrt(m / k)``.
    """
    degree_bound = 2
    k = (2 * degree_bound + 1) * k_n
    return 0.15 * math.sqrt(mass / k)


def gaussian_velocity_profile(n: int, *, centre: float = 0.0,
                              width: float = 3.0, amplitude: float = 1.0) -> np.ndarray:
    """Smooth (long-wavelength) velocity packet centred on particle ``centre``.

    ``width`` is in particle indices; a small width means the packet is dominated
    by low wavenumbers, so its crest propagates at the long-wavelength group
    velocity ``c = d sqrt(k_n/m)``.
    """
    i = np.arange(n, dtype=np.float64)
    return amplitude * np.exp(-((i - centre) / width) ** 2)


def finite_chain_modes(
    n: int,
    *,
    radius: float,
    density: float,
    k_n: float,
) -> dict[str, Any]:
    """Exact normal modes (``m = 1..N-1``) of a finite free-free 1-D chain.

    Returns the discrete wavenumbers ``q_m = m pi/(N d)``, the exact frequencies
    ``omega_m = 2 sqrt(k_n/m) |sin(q_m d/2)|`` and the mode-shape matrix
    ``phi[m, n] = cos(q_m (n + 1/2) d)``.  The ``m = 0`` rigid mode (uniform
    translation, ``omega = 0``) is *not* a wave and is excluded.
    """
    if n < 2:
        raise ValueError("a 1-D chain needs at least 2 particles")
    mass = particle_mass(radius, density)
    d = 2.0 * radius
    m = np.arange(1, n, dtype=np.float64)
    q = m * math.pi / (n * d)
    omega = monatomic_omega(q, k_n, mass, d)
    i_idx = np.arange(n, dtype=np.float64)
    phi = np.cos(np.outer(q, (i_idx + 0.5) * d))  # (n-1, n)
    return {
        "n": n,
        "mass_kg": mass,
        "spacing_m": d,
        "q_rad_per_m": q,
        "omega_rad_s": omega,
        "phi": phi,
    }


def mode_amplitudes(v0: np.ndarray, modes: dict[str, Any]) -> np.ndarray:
    """Project the initial velocity ``v0`` (length ``n``) onto the normal modes.

    ``A_m = (2/N) sum_n v0(n) phi_m(n)`` for ``m = 1..N-1`` (the ``m = 0`` rigid
    mode is excluded; it only adds a uniform translation to the far-end signal).
    """
    n = modes["n"]
    if v0.shape != (n,):
        raise ValueError(f"v0 must have length {n}, got {v0.shape}")
    return (2.0 / n) * (modes["phi"] @ np.asarray(v0, dtype=np.float64))


def far_end_velocity(
    t: np.ndarray,
    *,
    n: int,
    radius: float,
    density: float,
    k_n: float,
    v0: np.ndarray,
) -> np.ndarray:
    """Linear-superposition prediction of the far-end velocity ``v_{N-1}(t)``.

    ``v_{N-1}(t) = sum_m A_m phi_m(N-1) cos(omega_m t)`` built from the exact
    finite-chain dispersion (the ``m = 0`` rigid translation is dropped: it does
    not change the *crest* time of the wave packet).
    """
    modes = finite_chain_modes(n, radius=radius, density=density, k_n=k_n)
    A = mode_amplitudes(v0, modes)
    phi_far = modes["phi"][:, n - 1]          # (n-1,)
    omega = modes["omega_rad_s"]              # (n-1,)
    # Vectorised: v(t) = sum_m A_m phi_far_m cos(omega_m t).
    return (A * phi_far) @ np.cos(np.outer(omega, np.asarray(t, dtype=np.float64)))


def crest_arrival_time(t: np.ndarray, signal: np.ndarray) -> float:
    """Global maximum of ``|signal|`` with parabolic interpolation around the peak.

    This is the *crest* of the wave packet: for a smooth velocity packet the
    global maximum is the first (and only) significant peak, so it is robust to
    the tiny numerical fluctuations that a "first local maximum" scan would
    otherwise mistake for a crest.
    """
    a = np.abs(signal)
    i = int(np.argmax(a))
    if 0 < i < len(a) - 1:
        y0, y1, y2 = a[i - 1], a[i], a[i + 1]
        denom = y0 - 2.0 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
        step = float(t[1] - t[0])
        return float(t[i] + offset * step)
    return float(t[i])


def run_chain_1d(
    n: int,
    *,
    radius: float,
    density: float,
    k_n: float,
    v0: np.ndarray,
    dt: float,
    t_end: float,
    record_field: bool = False,
    field_every: int = 1,
) -> dict[str, Any]:
    """Integrate the 1-D chain and return the far-end *velocity* trace.

    Bond law and stepper are identical to ``IceDEM3D`` (linear bond,
    symplectic Euler).  ``v0`` is the initial velocity profile (length ``n``);
    a narrow Gaussian centred on particle 0 is the long-wavelength excitation.

    With ``record_field=True`` the full velocity field ``v_field[k, i]`` is
    also returned (sampled every ``field_every`` step; shape
    ``(n_steps_sampled, n)``) together with the sampled times ``field_t`` --
    a diagnostic for space-time visualisations.  Off by default so existing
    callers are unaffected.
    """
    mass = particle_mass(radius, density)
    d = 2.0 * radius
    x = np.arange(n, dtype=np.float64) * d
    v = np.asarray(v0, dtype=np.float64).copy()
    x0 = x.copy()

    steps = int(round(t_end / dt))
    t = 0.0
    trace_t = [0.0]
    trace_v = [float(v[-1])]
    field_t = [0.0] if record_field else None
    field_v = [v.copy()] if record_field else None
    for s in range(steps):
        # Bond i connects particles i and i+1; extension_i = (x_{i+1}-x_i) - d.
        ext = np.diff(x) - d
        f = np.zeros(n, dtype=np.float64)
        f[:-1] += k_n * ext
        f[1:] -= k_n * ext
        acc = f / mass
        v += acc * dt
        x += v * dt
        t += dt
        trace_t.append(t)
        trace_v.append(float(v[-1]))
        if record_field and (s % field_every == 0):
            field_t.append(t)
            field_v.append(v.copy())
    out = {
        "n": n,
        "dt": dt,
        "steps": steps,
        "t_end": t,
        "time": np.asarray(trace_t, dtype=np.float64),
        "v_far": np.asarray(trace_v, dtype=np.float64),
        "mass": mass,
        "spacing": d,
    }
    if record_field:
        out["field_t"] = np.asarray(field_t, dtype=np.float64)
        out["v_field"] = np.asarray(field_v, dtype=np.float64)  # (n_sampled, n)
    return out
