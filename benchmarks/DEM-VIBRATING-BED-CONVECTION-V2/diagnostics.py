"""Integer-period diagnostics for the vibrating-bed convection benchmark.

The functions in this module deliberately separate three quantities that the
original benchmark conflated: microscopic vibration, period-averaged
convection, and coherent-roll topology.  ``run.py`` supplies velocities from
particle displacement over one full vibration period, which cancels periodic
motion just as phase-matched PIV does.  All inputs are SI arrays.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.fft import dstn, idstn


def hex_bed(
    width: float,
    radius: float,
    n_rows: int,
    *,
    opening: float = 1.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic hexagonal bed with ``n_rows`` particle rows."""
    if width <= 0.0 or radius <= 0.0 or n_rows <= 0:
        raise ValueError("width, radius, and n_rows must be positive")
    dx = 2.0 * radius * opening
    dy = math.sqrt(3.0) * radius * opening
    rows: list[list[tuple[float, float]]] = []
    for row in range(n_rows):
        offset = 0.5 * dx if row % 2 else 0.0
        x = radius + offset
        current: list[tuple[float, float]] = []
        while x <= width - radius + 1.0e-15:
            current.append((x, radius + row * dy))
            x += dx
        if not current:
            raise ValueError("no particle fits in the requested width")
        rows.append(current)
    pos = np.asarray([p for row in rows for p in row], dtype=np.float64)
    radii = np.full(len(pos), radius, dtype=np.float64)
    return pos, radii


def period_displacement_velocity(pos: np.ndarray, period: float) -> np.ndarray:
    """Return ``Delta r / T`` between consecutive vibration-period snapshots.

    A periodic displacement has zero integer-period increment, so this
    operation removes the imposed vibration while retaining secular convection.
    """
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[2] != 2 or len(pos) < 2:
        raise ValueError("pos must have shape (n_snapshots, n_particles, 2)")
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be finite and positive")
    return np.diff(pos, axis=0) / period


def literature_reference(
    *,
    width: float,
    bed_height: float,
    diameter: float,
    frequency_hz: float,
    gamma: float,
    gravity: float = 9.81,
) -> dict[str, float]:
    """Yamada--Katsuragi (2014) Eq. (7) transferred to a quasi-2D cell.

    The paper uses a cylindrical cell of radius ``R``.  The quasi-2D cell width
    is identified with the cylinder diameter, hence ``R = width / 2``.  The
    measured quantity is the maximum period-averaged vertical velocity near a
    side wall, matching the paper's PIV definition.
    """
    radius = 0.5 * width
    omega = 2.0 * math.pi * frequency_hz
    amplitude = gamma * gravity / omega**2
    wall_velocity = omega * amplitude
    shaking = wall_velocity**2 / (gravity * diameter)
    system_size = math.sqrt(radius * bed_height) / diameter
    alpha, beta, prefactor = 0.47, 0.82, 3.6e-3
    velocity = (
        prefactor
        * shaking**alpha
        * system_size**beta
        * math.sqrt(gravity * diameter)
    )
    return {
        "amplitude_m": amplitude,
        "wall_velocity_amplitude_m_per_s": wall_velocity,
        "shaking_parameter_S": shaking,
        "system_size_L": system_size,
        "v_conv_ref_m_per_s": velocity,
    }


def sidewall_profile(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    width: float,
    bed_height: float,
    diameter: float,
    n_bins: int = 24,
    band_width: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Phase-averaged vertical-velocity profiles in a side-wall band."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(vel, dtype=np.float64).reshape(-1, 2)
    if len(pos) != len(vel):
        raise ValueError("pos and vel must contain the same particles")
    band = 3.0 * diameter if band_width is None else float(band_width)
    # The reference excludes saltation above the static bed surface.  Using
    # the expanded/airborne region here lets a few ballistic particles
    # masquerade as convection.
    y_max = bed_height
    edges = np.linspace(0.0, y_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profiles: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    for side in (pos[:, 0] <= band, pos[:, 0] >= width - band):
        idx = np.flatnonzero(side & (pos[:, 1] >= 0.0) & (pos[:, 1] <= y_max))
        bins = np.clip(np.searchsorted(edges, pos[idx, 1], side="right") - 1, 0, n_bins - 1)
        count = np.bincount(bins, minlength=n_bins).astype(np.float64)
        total = np.bincount(bins, weights=vel[idx, 1], minlength=n_bins)
        count_s = ndimage.gaussian_filter1d(count, sigma=1.0, mode="nearest")
        total_s = ndimage.gaussian_filter1d(total, sigma=1.0, mode="nearest")
        # A period-averaged side-wall velocity is only defined where the
        # smoothed bin contains at least one particle on average.  Sparse
        # airborne bins above the bed are interpolated from the dense profile
        # rather than being allowed to dominate the maximum.
        valid = count_s >= 1.0
        profile = np.divide(total_s, count_s, out=np.zeros(n_bins), where=valid)
        if valid.any():
            profile[~valid] = np.interp(centers[~valid], centers[valid], profile[valid])
        profiles.append(profile)
        counts.append(count)
    left, right = profiles
    vmax = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
    return {
        "y_centers": centers,
        "left_vz": left,
        "right_vz": right,
        "left_count": counts[0],
        "right_count": counts[1],
        "v_conv": vmax,
    }


def velocity_field(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    width: float,
    y_max: float,
    nx: int = 66,
    ny: int | None = None,
    sigma: float = 1.0,
) -> dict[str, np.ndarray]:
    """Gaussian particle-to-grid interpolation of a period-averaged field."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(vel, dtype=np.float64).reshape(-1, 2)
    if len(pos) != len(vel):
        raise ValueError("pos and vel must contain the same particles")
    if ny is None:
        ny = max(40, int(round(y_max / width * (nx - 1))))
    x_edges = np.linspace(0.0, width, nx + 1)
    y_edges = np.linspace(0.0, y_max, ny + 1)
    ix = np.clip(np.searchsorted(x_edges, pos[:, 0], side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(y_edges, pos[:, 1], side="right") - 1, 0, ny - 1)
    flat = iy * nx + ix
    count = np.bincount(flat, minlength=nx * ny).reshape(ny, nx).astype(np.float64)
    sum_u = np.bincount(flat, weights=vel[:, 0], minlength=nx * ny).reshape(ny, nx)
    sum_v = np.bincount(flat, weights=vel[:, 1], minlength=nx * ny).reshape(ny, nx)
    count_s = ndimage.gaussian_filter(count, sigma=sigma, mode="constant")
    u_s = ndimage.gaussian_filter(sum_u, sigma=sigma, mode="constant")
    v_s = ndimage.gaussian_filter(sum_v, sigma=sigma, mode="constant")
    valid = count_s > 1.0e-10
    u = np.divide(u_s, count_s, out=np.zeros_like(u_s), where=valid)
    v = np.divide(v_s, count_s, out=np.zeros_like(v_s), where=valid)
    if not valid.all():
        indices = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        u = u[tuple(indices)]
        v = v[tuple(indices)]
    x = 0.5 * (x_edges[:-1] + x_edges[1:])
    y = 0.5 * (y_edges[:-1] + y_edges[1:])
    return {"x": x, "y": y, "u": u, "v": v, "count": count_s, "valid": valid}


def streamfunction(field: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``Laplacian(psi) = -vorticity`` with zero wall streamfunction."""
    x, y = field["x"], field["y"]
    u, v = field["u"], field["v"]
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    omega = np.gradient(v, dx, axis=1) - np.gradient(u, dy, axis=0)
    rhs = -omega[1:-1, 1:-1]
    ny, nx = rhs.shape
    kx = np.arange(1, nx + 1, dtype=np.float64)
    ky = np.arange(1, ny + 1, dtype=np.float64)
    eigen_x = -4.0 * np.sin(kx * math.pi / (2.0 * (nx + 1))) ** 2 / dx**2
    eigen_y = -4.0 * np.sin(ky * math.pi / (2.0 * (ny + 1))) ** 2 / dy**2
    denominator = eigen_y[:, None] + eigen_x[None, :]
    psi_hat = dstn(rhs, type=1, norm="ortho") / denominator
    psi = np.zeros_like(omega)
    psi[1:-1, 1:-1] = idstn(psi_hat, type=1, norm="ortho")
    psi = ndimage.gaussian_filter(psi, sigma=1.0, mode="nearest")
    psi[0, :] = psi[-1, :] = 0.0
    psi[:, 0] = psi[:, -1] = 0.0
    return psi, omega


def _sample(field: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xg, yg = field["x"], field["y"]
    ix = np.interp(x, xg, np.arange(len(xg)))
    iy = np.interp(y, yg, np.arange(len(yg)))
    coords = np.vstack([iy, ix])
    u = ndimage.map_coordinates(field["u"], coords, order=1, mode="nearest")
    v = ndimage.map_coordinates(field["v"], coords, order=1, mode="nearest")
    return np.column_stack([u, v])


def detect_rolls(
    field: dict[str, np.ndarray],
    psi: np.ndarray,
    *,
    min_prominence: float = 0.10,
) -> list[dict[str, Any]]:
    """Locate signed streamfunction extrema and integrate their circulation."""
    x, y = field["x"], field["y"]
    width = float(x[-1] - x[0])
    height = float(y[-1] - y[0])
    radius = 0.30 * min(width, height)
    size = 5
    maxima = psi == ndimage.maximum_filter(psi, size=size, mode="nearest")
    minima = psi == ndimage.minimum_filter(psi, size=size, mode="nearest")
    boundary = np.zeros_like(psi, dtype=bool)
    boundary[:2, :] = boundary[-2:, :] = True
    boundary[:, :2] = boundary[:, -2:] = True
    max_abs = float(np.max(np.abs(psi)))
    candidates: list[tuple[float, int, int]] = []
    for mask, sign in ((maxima, 1.0), (minima, -1.0)):
        idx = np.argwhere(mask & ~boundary & (np.abs(psi) >= min_prominence * max_abs))
        for iy, ix in idx:
            candidates.append((sign * float(psi[iy, ix]), int(iy), int(ix)))
    candidates.sort(reverse=True)
    selected: list[tuple[float, int, int]] = []
    min_distance = 4.0
    for candidate in candidates:
        _, iy, ix = candidate
        if all(math.hypot(ix - jx, iy - jy) >= min_distance for _, jy, jx in selected):
            selected.append(candidate)
    rolls: list[dict[str, Any]] = []
    theta = np.linspace(0.0, 2.0 * math.pi, 97)
    for signed_value, iy, ix in selected:
        cx, cy = float(x[ix]), float(y[iy])
        xc = cx + radius * np.cos(theta)
        yc = cy + radius * np.sin(theta)
        velocities = _sample(field, xc, yc)
        dx = np.diff(xc)
        dy = np.diff(yc)
        circulation = float(
            np.sum(0.5 * (velocities[:-1, 0] + velocities[1:, 0]) * dx)
            + np.sum(0.5 * (velocities[:-1, 1] + velocities[1:, 1]) * dy)
        )
        rolls.append(
            {
                "x_m": cx,
                "y_m": cy,
                "streamfunction_extremum_m2_per_s": signed_value,
                "circulation_m2_per_s": circulation,
                "direction": "CCW" if circulation > 0.0 else "CW",
                "contour_radius_m": radius,
            }
        )
    return rolls


def cycle_metrics(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    width: float,
    bed_height: float,
    diameter: float,
) -> dict[str, Any]:
    """Compute one phase-matched convection snapshot."""
    profile = sidewall_profile(
        pos,
        vel,
        width=width,
        bed_height=bed_height,
        diameter=diameter,
    )
    field = velocity_field(pos, vel, width=width, y_max=1.30 * bed_height)
    psi, omega = streamfunction(field)
    rolls = detect_rolls(field, psi)
    circulation = max((abs(r["circulation_m2_per_s"]) for r in rolls), default=0.0)
    return {
        "v_conv": float(profile["v_conv"]),
        "mean_abs_vx": float(np.mean(np.abs(vel[:, 0]))),
        "rms_speed": float(np.sqrt(np.mean(np.sum(vel**2, axis=1)))),
        "roll_count": len(rolls),
        "max_abs_circulation": float(circulation),
        "roll_directions": [r["direction"] for r in rolls],
        "max_abs_vorticity": float(np.max(np.abs(omega))),
        "integrated_abs_vorticity": float(np.sum(np.abs(omega)) * (field["x"][1] - field["x"][0]) * (field["y"][1] - field["y"][0])),
    }


def summarize_series(values: np.ndarray, *, max_cv: float, max_half_change: float) -> dict[str, Any]:
    """Predeclared stationarity summary for a measured cycle series."""
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values))
    cv = std / mean if abs(mean) > 1.0e-15 else math.inf
    half = len(values) // 2
    first = float(np.mean(values[:half]))
    second = float(np.mean(values[half:]))
    half_change = abs(second - first) / mean if abs(mean) > 1.0e-15 else math.inf
    slope = float(np.polyfit(np.arange(len(values)), values, 1)[0]) if len(values) > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "cv": float(cv),
        "first_half_mean": first,
        "second_half_mean": second,
        "half_change": float(half_change),
        "slope_per_cycle": slope,
        "max_cv": float(max_cv),
        "max_half_change": float(max_half_change),
        "stationary": bool(cv <= max_cv and half_change <= max_half_change),
    }
