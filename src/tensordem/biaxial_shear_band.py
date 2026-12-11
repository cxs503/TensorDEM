"""Shear-band inclination in a plane-strain biaxial compression test.

Physics problem
---------------
A rectangular, freeze-bonded disc specimen is compressed in plane strain between
a displacement-driven top platen and a fixed bottom wall, while the two lateral
walls servo to a constant confining pressure ``sigma_3``.  A dense, bonded
frictional material localises its deformation into one (or a conjugate pair of)
narrow shear band(s) at/after the peak deviator stress.  The inclination of the
band with respect to the minor principal stress axis ``sigma_3`` is a classical
validation quantity because three competing relations predict it from only the
internal friction angle ``phi`` and the dilation angle ``psi``:

=============================  ============================================
Mohr-Coulomb (plasticity)      ``theta = 45 deg + phi/2``
Roscoe (1970, Geotechnique)    ``theta = 45 deg + psi/2``
Arthur et al. (1977, Geotech.) ``theta = 45 deg + (phi + psi)/4``
=============================  ============================================

``theta`` is measured from the ``sigma_3`` axis, which is horizontal in this
cell (``sigma_1`` is vertical).  Both ``phi`` and ``psi`` are *measured in the
same run* (secant friction angle at the deviator peak; post-peak volumetric
rate), so no parameter is borrowed from the theory that predicts the angle.

Measurement operator
--------------------
The band angle is measured from the particle displacement field, not read off
a picture:

1. a local deformation gradient is fitted by least squares to the ``k``
   nearest neighbours of every particle, giving the local maximum shear strain
   ``gamma = sqrt((e_xx - e_yy)**2 + (2 e_xy)**2)``;
2. the orientation of the ridge of ``gamma`` is found by a Radon projection:
   for each candidate inclination ``alpha`` the particles are projected onto
   the band normal ``n(alpha)``.  A planar band collapses into a single
   projection bin, so the fraction ``eta2`` of the weighted variance explained
   by the bin means peaks at the band orientation (the standard
   projection/radon localisation estimator; cf. Roscoe 1970 for the biaxial
   criterion, Desrues & Viggiani 2004 for the experimental methodology).  The
   operator is validated on synthetic bands of known angle in
   ``tests/test_biaxial_shear_band.py``;
3. the measurement is applied to the *incremental* displacement between
   successive strain snapshots, so the elastic + homogeneous compression
   background of the whole test is not carried into the orientation estimate;
4. conjugate bands (``alpha`` and ``180 - alpha``) are geometrically the same
   inclination to the vertical, so the reported angle is folded into
   ``[0, 90)`` degrees from the ``sigma_3`` axis.

Everything is SI.  The specimen is a jittered triangular disc lattice with the
same contact/bond laws as :mod:`tensordem.ridge_dem` (``Plane``, frozen bonds),
so this module adds a *test and a measurement*, not a second contact model.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch

from .ridge_dem import Plane, RidgeAssembly, RidgeMaterial, _advance_planes

__all__ = [
    "BandMeasurementError",
    "theory_angles_deg",
    "fold_angle_deg",
    "local_shear_strain",
    "radon_band_angle",
    "measure_band",
    "run_biaxial_shear_band",
]


class BandMeasurementError(ValueError):
    """Raised when a band angle cannot be measured from the supplied field."""


# ---------------------------------------------------------------------------
# theory
# ---------------------------------------------------------------------------
def theory_angles_deg(phi_deg: float, psi_deg: float) -> dict[str, float]:
    """Inclination (deg from the ``sigma_3`` axis) predicted by the three laws."""
    phi = float(phi_deg)
    psi = float(psi_deg)
    return {
        "mohr_coulomb": 45.0 + 0.5 * phi,
        "roscoe": 45.0 + 0.5 * psi,
        "arthur": 45.0 + 0.25 * (phi + psi),
    }


def fold_angle_deg(angle_deg: float) -> float:
    """Fold a band inclination into ``[0, 90]``; conjugates share the inclination.

    A band at ``alpha`` and its conjugate at ``180 - alpha`` are mirror images
    about the vertical and have the same angle to the vertical axis, hence the
    same physical inclination to ``sigma_3`` once expressed in ``[0, 90]``.
    """
    a = float(angle_deg) % 180.0
    return 180.0 - a if a > 90.0 else a


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------
def _affine_residual(x_ref: np.ndarray, x_now: np.ndarray) -> np.ndarray:
    """Displacement with the best-fit rigid-body + homogeneous part removed."""
    disp = x_now - x_ref
    centre = x_ref.mean(axis=0)
    d = x_ref - centre
    u = disp - disp.mean(axis=0)
    grad, *_ = np.linalg.lstsq(d, u, rcond=None)          # (2, 2): u = d @ grad
    return u - d @ grad


def local_shear_strain(x_ref: np.ndarray, x_now: np.ndarray, *, k: int = 8,
                       regularisation: float = 1e-9) -> np.ndarray:
    """Local maximum shear strain of the displacement field ``x_ref -> x_now``.

    A deformation gradient ``G`` (``u = G X``) is fitted by least squares to the
    ``k`` nearest neighbours of every particle; the returned value is the local
    maximum shear strain ``sqrt((e_xx - e_yy)**2 + (2 e_xy)**2)`` of the
    symmetric part ``e = (G + G^T)/2``.
    """
    ref = np.asarray(x_ref, dtype=np.float64)
    now = np.asarray(x_now, dtype=np.float64)
    if ref.shape != now.shape or ref.ndim != 2 or ref.shape[1] != 2:
        raise BandMeasurementError("x_ref and x_now must both be (N, 2)")
    count = ref.shape[0]
    if count < k + 1:
        raise BandMeasurementError(f"need at least {k + 1} particles, got {count}")
    disp = _affine_residual(ref, now)

    xt = torch.as_tensor(ref)
    dist = torch.cdist(xt, xt)
    kk = min(max(int(k), 3), count)
    idx = torch.topk(dist, kk, largest=False).indices          # (N, k)
    neighbours = ref[idx]                                      # (N, k, 2)
    dx = neighbours - neighbours.mean(axis=1, keepdims=True)
    du = disp[idx] - disp[idx].mean(axis=1, keepdims=True)
    a = np.einsum("nki,nkj->nij", dx, dx)
    b = np.einsum("nki,nkj->nij", du, dx)
    trace = np.trace(a, axis1=1, axis2=2)[:, None, None]
    a = a + regularisation * np.eye(2)[None, :, :] * np.where(trace > 0, trace, 1.0)
    grad = np.linalg.solve(a.transpose(0, 2, 1), b.transpose(0, 2, 1)).transpose(0, 2, 1)
    e_xx = grad[:, 0, 0]
    e_xy = 0.5 * (grad[:, 0, 1] + grad[:, 1, 0])
    e_yy = grad[:, 1, 1]
    return np.sqrt((e_xx - e_yy) ** 2 + 4.0 * e_xy ** 2)


def radon_band_angle(x: Sequence[float], y: Sequence[float],
                     weight: Sequence[float], *,
                     n_bins: int | None = None,
                     resolution_deg: float = 1.0,
                     binning: str = "equal_count") -> dict[str, Any]:
    """Band inclination (deg from +x) from a Radon/projection focus search.

    For every candidate inclination ``alpha`` the samples are projected on the
    band normal ``n = (-sin alpha, cos alpha)``; a band at ``alpha`` collapses
    into one bin, maximising the fraction ``eta2`` of the weighted variance
    explained by the bin means.  A conjugate peak at least 10 deg away is
    reported when it carries at least 60 % of the dominant score.

    ``binning`` selects how the projection coordinate ``s`` is partitioned:

    ``"equal_count"`` (default)
        quantile bins -- every bin holds the same number of samples
        (``s`` sorted, then split into ``n_bins`` contiguous groups).
    ``"equal_width"``
        legacy equal-width bins in the min-max-normalised ``s``.

    Why the default changed (CASE-BIAXIAL-SHEAR-BAND, R2 diagnosis): ``eta2``
    is a *count weighted* between-bin variance.  With equal-width bins the bin
    occupancy is itself a function of the projection direction whenever the
    point set is anisotropic -- and the biaxial specimen is an elongated
    rectangular lattice (24 x 48 spacings).  The occupancy term then competes
    with the strain ridge: a synthetic band of *known* 60 deg inclination placed
    on that lattice was recovered as **44 deg** (an 18 deg bias, and largest for
    bands near 50-55 deg), while the same band on a square or uniformly random
    point set was recovered exactly.  Equal-count bins make the comparison of
    bin means fair by construction and recover 30/45/60/70 deg to <= 1 deg on
    the same lattice (``tensordem.biaxial_band_diagnostics.estimator_bias_sweep``
    and ``tests/test_biaxial_band_diagnostics.py``).
    """
    if binning not in ("equal_count", "equal_width"):
        raise BandMeasurementError(f"unknown binning {binning!r}")
    xs = np.asarray(x, dtype=np.float64).ravel()
    ys = np.asarray(y, dtype=np.float64).ravel()
    w = np.asarray(weight, dtype=np.float64).ravel()
    if not (xs.shape == ys.shape == w.shape):
        raise BandMeasurementError("x, y and weight must have the same length")
    if xs.size < 20:
        raise BandMeasurementError("at least 20 samples are needed")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(w).all()):
        raise BandMeasurementError("samples must be finite")
    w = np.clip(w, 0.0, None)
    if not w.sum() > 0.0:
        raise BandMeasurementError("weights sum to zero")
    w = w / w.sum()

    angles = np.arange(0.0, 180.0, float(resolution_deg))
    bins = int(n_bins) if n_bins else max(8, min(40, int(round(math.sqrt(xs.size)))))
    # NOTE: x and y are *not* rescaled independently.  Rescaling each axis by its
    # own min-max range is an anisotropic (non-conformal) map: a physical
    # direction (cos a, sin a) becomes (cos a / W, sin a / H), so the reported
    # angle obeys tan(theta_reported) = (W / H) tan(theta_true) and an elongated
    # specimen reports every angle "squashed" towards 45 deg (a 24 x 48 lattice
    # with W/H = 0.567 reported 60 deg as 44.5 deg).  Only the projection
    # coordinate s is normalised below, which is a monotone 1-D map and
    # therefore angle preserving.
    mu = float(w.mean())
    total_ss = float(np.sum((w - mu) ** 2))
    if not total_ss > 0.0:
        raise BandMeasurementError("degenerate (constant) weight field")

    eta = np.empty_like(angles)
    for i, alpha in enumerate(angles):
        rad = math.radians(alpha)
        s = xs * (-math.sin(rad)) + ys * np.cos(rad)
        if binning == "equal_count":
            # quantile bins: equal sample count per bin, so that the count
            # weighting of eta2 cannot encode the point-set anisotropy
            group = np.empty(s.size, dtype=np.int64)
            group[np.argsort(s, kind="stable")] = np.minimum(
                (np.arange(s.size) * bins) // max(s.size, 1), bins - 1)
            index = group
        else:
            s = (s - s.min()) / max(float(np.ptp(s)), 1e-12)
            index = np.minimum((s * bins).astype(np.int64), bins - 1)
        count = np.bincount(index, minlength=bins).astype(np.float64)
        wsum = np.bincount(index, weights=w, minlength=bins)
        occupied = count > 0
        bin_mean = np.zeros(bins)
        bin_mean[occupied] = wsum[occupied] / count[occupied]
        between = float(np.sum(count[occupied] * (bin_mean[occupied] - mu) ** 2))
        eta[i] = between / total_ss

    best = int(np.argmax(eta))
    peak_alpha = float(angles[best])
    peak_eta = float(eta[best])
    separation = np.abs(((angles - peak_alpha + 90.0) % 180.0) - 90.0)
    far = separation > 10.0
    conjugate = None
    if far.any():
        j = int(np.argmax(np.where(far, eta, -np.inf)))
        if eta[j] >= 0.6 * peak_eta:
            conjugate = {"angle_deg": float(angles[j]), "eta2": float(eta[j])}
    rest = eta[far]
    null_mean = float(np.mean(rest))
    null_std = float(np.std(rest))
    return {
        "angle_deg": peak_alpha,
        "folded_angle_deg": fold_angle_deg(peak_alpha),
        "binning": binning,
        "eta2": peak_eta,
        "conjugate": conjugate,
        "null_eta2": null_mean,
        "z_score": (peak_eta - null_mean) / null_std if null_std > 0 else 0.0,
        "angles_deg": angles,
        "eta2_curve": eta,
        "bins": bins,
    }


def measure_band(x_ref: np.ndarray, x_now: np.ndarray, *,
                 bounds: tuple[float, float, float, float] | None = None,
                 k: int = 8) -> dict[str, Any]:
    """Localise and orient the shear band between two configurations.

    ``bounds`` = ``(xmin, xmax, ymin, ymax)`` of the measurement window; a
    boundary layer is normally excluded because the rough walls nucleate their
    own boundary bands that are not the material's shear band.
    """
    ref = np.asarray(x_ref, dtype=np.float64)
    now = np.asarray(x_now, dtype=np.float64)
    if bounds is not None:
        xmin, xmax, ymin, ymax = (float(v) for v in bounds)
        inside = ((ref[:, 0] >= xmin) & (ref[:, 0] <= xmax)
                  & (ref[:, 1] >= ymin) & (ref[:, 1] <= ymax))
    else:
        inside = np.ones(ref.shape[0], dtype=bool)
    if int(inside.sum()) < 30:
        raise BandMeasurementError("too few particles inside the measurement window")
    gamma = local_shear_strain(ref[inside], now[inside], k=k)
    if not np.isfinite(gamma).all() or gamma.mean() <= 0.0:
        raise BandMeasurementError("local strain field is degenerate")
    out = radon_band_angle(ref[inside, 0], ref[inside, 1], gamma)
    out["localisation_index"] = float(gamma.std() / gamma.mean())
    out["particles"] = int(inside.sum())
    out["gamma_mean"] = float(gamma.mean())
    return out


# ---------------------------------------------------------------------------
# specimen
# ---------------------------------------------------------------------------
def _make_specimen(material: RidgeMaterial, *, columns: int, rows: int,
                   confining_stress: float, thickness: float = 1.0,
                   jitter: float = 0.03, relax_iterations: int = 60,
                   lattice_spacing_factor: float = 1.0,
                   bond_cutoff: float = 1.2, servo_gain: float = 1.0e-4,
                   servo_velocity_limit: float = 2.0,
                   wall_friction: float | None = None,
                   axial_servo: bool = False,
                   ) -> tuple[RidgeAssembly, dict[str, Any]]:
    """Jittered triangular disc lattice in a four-plane servo biaxial cell.

    ``wall_friction`` (default ``None`` = the material value) sets the Coulomb
    coefficient of all four walls.  It exists because the lateral servo walls of
    a biaxial cell carry a *vertical shear* traction when they are rough: the
    axis stress measured from the top platen alone then misses the part of the
    axial load that the side walls take, which biases ``phi``.  OSS triaxial
    practice is to make the confining walls frictionless so that the boundary
    traction is a pure normal stress; ``wall_friction=0.0`` is that setting and
    is used by the cross-validation A/B experiment
    (:mod:`tensordem.biaxial_xval`).

    The lattice is dense (discs nominally touching) but the positions are
    jittered by ``jitter`` x spacing and overlaps are relaxed, so the specimen
    has no lattice-aligned failure planes -- a regular lattice would localise
    along its own 60 deg rows and bias the measured band angle.
    """
    radius = material.particle_radius
    # ``lattice_spacing_factor`` scales the nominal (touching) lattice
    # spacing so the initial packing fraction can be set below the
    # hexagonal-close-packing value 0.907 (factor 1.0 = touching,
    # the historical default; factor f gives phi ~ 0.907 / f**2).
    spacing = 2.0 * radius * float(lattice_spacing_factor)
    row_spacing = spacing * math.sqrt(3.0) / 2.0
    width = (columns - 1) * spacing
    height = (rows - 1) * row_spacing
    generator = torch.Generator().manual_seed(material.seed + 101)
    points: list[tuple[float, float]] = []
    for row in range(rows):
        offset = 0.5 * spacing if row % 2 else 0.0
        for column in range(columns):
            x = -0.5 * width + column * spacing + offset
            if abs(x) > 0.5 * width + 1e-9:
                continue
            points.append((x, -0.5 * height + row * row_spacing))
    pos = torch.tensor(points, dtype=torch.float64)
    pos = pos + (jitter * spacing) * torch.randn(pos.shape, dtype=torch.float64,
                                                generator=generator)
    # relax residual overlaps so the contact forces start at zero
    count = int(pos.shape[0])
    pair_i, pair_j = torch.triu_indices(count, count, offset=1)
    for _ in range(int(relax_iterations)):
        delta = pos[pair_j] - pos[pair_i]
        distance = torch.linalg.vector_norm(delta, dim=1).clamp_min(1e-12)
        overlap = (spacing - distance).clamp_min(0.0)
        if not bool(overlap.any()):
            break
        unit = delta / distance[:, None]
        push = 0.5 * overlap[:, None] * unit
        update = torch.zeros_like(pos)
        update.index_add_(0, pair_i, -push)
        update.index_add_(0, pair_j, push)
        pos = pos + update
    delta = pos[pair_j] - pos[pair_i]
    distance = torch.linalg.vector_norm(delta, dim=1)
    keep = distance < bond_cutoff * spacing
    bonds = torch.stack((pair_i[keep], pair_j[keep]), dim=1)
    live_bond = torch.rand(bonds.shape[0], generator=generator) < material.freeze_bond_fraction
    bonds = bonds[live_bond]

    half_w = 0.5 * width + radius
    half_h = 0.5 * height + radius
    wall_stiffness = 4.0 * material.contact_stiffness
    friction = (material.friction_coefficient if wall_friction is None
                else float(wall_friction))
    # ``axial_servo`` turns the top and bottom platens into pressure-controlled
    # boundaries of width ``width`` for the consolidation phase.  Without it
    # (legacy default) the platens are *position* fixed and the specimen is only
    # laterally pressurised, so the end-of-consolidation state is a K0 state
    # (measured sigma_v / sigma_h ~ 0.35 at 100 kPa), not the isotropic state the
    # biaxial/triaxial test definition assumes.  See
    # ``docs/CASE-DEM-BIAXIAL-FRICTION_STRESS_CHAIN_AUDIT.md``.
    axial_servo_kwargs: dict[str, Any] = {}
    if axial_servo:
        axial_servo_kwargs = dict(servo_stress=confining_stress,
                                  servo_width=width,
                                  servo_gain=servo_gain,
                                  servo_velocity_limit=servo_velocity_limit)
    planes = [
        Plane((1.0, 0.0), (-half_w, 0.0), stiffness=wall_stiffness,
              damping=material.contact_damping, friction=friction,
              servo_stress=confining_stress, servo_width=height,
              servo_gain=servo_gain, servo_velocity_limit=servo_velocity_limit),
        Plane((-1.0, 0.0), (half_w, 0.0), stiffness=wall_stiffness,
              damping=material.contact_damping, friction=friction,
              servo_stress=confining_stress, servo_width=height,
              servo_gain=servo_gain, servo_velocity_limit=servo_velocity_limit),
        Plane((0.0, 1.0), (0.0, -half_h), stiffness=wall_stiffness,
              damping=material.contact_damping, friction=friction,
              **axial_servo_kwargs),
        Plane((0.0, -1.0), (0.0, half_h), stiffness=wall_stiffness,
              damping=material.contact_damping, friction=friction,
              **axial_servo_kwargs),
    ]
    assembly = RidgeAssembly(pos, torch.full((count,), radius, dtype=torch.float64),
                             torch.full((count,), material.particle_mass, dtype=torch.float64),
                             bonds, material, planes=planes, thickness=thickness)
    geometry = {"width": width, "height": height, "particles": count,
                "wall_friction": float(friction),
                "axial_servo": bool(axial_servo),
                "bonds": int(bonds.shape[0]), "confining_stress": float(confining_stress),
                "half_w": half_w, "half_h": half_h, "wall_stiffness": wall_stiffness}
    return assembly, geometry


# ---------------------------------------------------------------------------
# late-window protocol arithmetic
# ---------------------------------------------------------------------------
#: Fraction of the post-peak record kept by the *late* window when the caller
#: does not ask for another one.  0.4 of the record is skipped after the peak
#: (R4/R5/R6 used a fixed ``tail_start = peak + 0.4 * span``), i.e. 0.6 kept.
DEFAULT_LATE_WINDOW_FRACTION = 0.6


def late_window_span_cap(late_window_fraction: float,
                         post_peak_strain: float | None) -> float | None:
    """Largest late-window axial-strain span a peak-relative rule can deliver.

    The late window keeps the last ``late_window_fraction`` of the post-peak
    record, and a peak-relative rule stops at most ``post_peak_strain`` after
    the peak, so the delivered span is bounded by
    ``late_window_fraction * post_peak_strain``.  A protocol that predeclares a
    *minimum* late-window span (e.g. ">= 0.02 so that three 0.01-strain
    snapshots fit") is only satisfiable when this cap is at least that minimum;
    R6 of CASE-BIAXIAL-SHEAR-BAND predeclared 0.02 while running
    ``0.6 * 0.03 = 0.018``, which is arithmetically unsatisfiable and therefore
    carried no physical information (its own report §⑦).  The cap is reported
    in ``result["stopping"]["late_window_span_cap_log"]`` so a reader can check
    the protocol before reading the verdict.
    """
    if not 0.0 < float(late_window_fraction) <= 1.0:
        raise ValueError(
            f"late_window_fraction must be in (0, 1], got {late_window_fraction!r}")
    if post_peak_strain is None:
        return None
    return float(late_window_fraction) * float(post_peak_strain)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_biaxial_shear_band(*, confining_stress: float = 100.0e3,
                           columns: int = 20, rows: int = 40,
                           radius: float = 0.75,
                           strain_rate: float = 0.05,
                           strain_target: float = 0.15,
                           post_peak_strain: float | None = None,
                           strain_cap: float | None = None,
                           late_window_fraction: float = DEFAULT_LATE_WINDOW_FRACTION,
                           consolidation_steps: int = 4000,
                           snapshot_strain: float = 0.01,
                           jitter: float = 0.03,
                           lattice_spacing_factor: float = 1.0,
                           wall_margin_diameters: float = 2.0,
                           k_local: int = 8,
                           servo_gain: float = 1.0e-4,
                           servo_velocity_limit: float = 2.0,
                           wall_friction: float | None = None,
                           lateral_control: str = "servo",
                           axial_servo: bool = False,
                           material_overrides: dict[str, Any] | None = None,
                           record_snapshots: bool = False,
                           mobilisation_every: int = 0,
                           ) -> dict[str, Any]:
    """Run one biaxial test (constant pressure or constant volume) and measure its band.

    ``lateral_control`` selects the lateral boundary condition of the shear
    phase:

    ``"servo"``  (legacy) the lateral walls servo to ``confining_stress``.
    ``"isochoric"``  the servo is released after consolidation and both lateral
        walls are driven kinematically so that ``width * height`` stays at its
        consolidation value (``v_lateral = -0.5 * strain_rate * width``).  This
        is the standard constant-volume critical-state test in the DEM
        literature (e.g. Wood 1990; Thornton 2000): it removes the servo from
        the measurement loop entirely, so the stress path cannot be corrupted
        by servo rate limits, and the critical state is approached as a stress
        *ratio* plateau ``q / p`` rather than as a fixed confining pressure.
        The lateral stress then becomes an output (measured from the wall
        forces), not a prescribed value.

    ``strain_rate`` (1/s) is applied on the *current* height, so the axial
    strain rate is constant; the implied inertial number is reported so the
    quasi-static assumption is auditable.  Returns a JSON-serialisable dict.

    ``post_peak_strain`` (log strain, ``None`` = off) adds a *peak-relative*
    stopping rule: ``strain_target`` becomes a minimum and the shear phase
    continues until the running deviator peak is at least ``post_peak_strain``
    behind, bounded by ``strain_cap`` (defaults to
    ``strain_target + 2 * post_peak_strain``).  A fixed budget alone truncates the
    post-peak window of specimens whose peak arrives late, which is what made
    the R5 band ensemble fail its resolution-count half.  The decision is
    reported in ``result["stopping"]`` (never silently).

    ``late_window_fraction`` (default 0.6 = the R4/R5/R6 window) is the
    fraction of the post-peak record kept by the *late* window used for the
    band estimate; the skipped part is the first ``1 - fraction``.  It exists
    because a peak-relative rule and a late-window definition must be declared
    *together*: a rule of width ``w`` with a kept fraction ``f`` can only ever
    deliver ``f * w`` of window span (see :func:`late_window_span_cap`).  The
    default reproduces the published rounds bit-identically.

    ``record_snapshots`` additionally keeps every strain snapshot
    (``[{"strain": float, "positions": (N, 2) ndarray}, ...]``) under
    ``result["snapshots"]`` so a *local* (band-resolved) measurement can be run
    offline, e.g. by :mod:`tensordem.biaxial_band_diagnostics`.  It is off by
    default because the snapshots are not JSON-serialisable and are ~0.5 MB
    each.

    ``mobilisation_every`` (steps, 0 = off) additionally samples the
    unbonded-contact friction mobilisation meter
    (:meth:`tensordem.ridge_dem.RidgeAssembly.enable_friction_meter`) every
    ``mobilisation_every`` steps and appends the window mean to
    ``result["mobilisation"]`` together with the axial strain.  This makes the
    measured macro friction angle traceable to the contact law
    ``F_t = -mu F_n tanh(v_t/v_reg)``; it is diagnostic only and cannot change
    a single force.
    """
    if lateral_control not in ("servo", "isochoric"):
        raise ValueError(
            f"lateral_control must be 'servo' or 'isochoric', got {lateral_control!r}")
    if not 0.0 < float(late_window_fraction) <= 1.0:
        raise ValueError("late_window_fraction must be in (0, 1], got "
                         f"{late_window_fraction!r}")
    if post_peak_strain is not None and not post_peak_strain > 0.0:
        raise ValueError(
            f"post_peak_strain must be positive when given, got {post_peak_strain!r}")
    if post_peak_strain is not None and strain_cap is None:
        # default cap = target + two rule widths: one width for the post-peak
        # window plus one for a peak that arrives up to a rule width past the
        # target (the R5 failure mode), so the rule is never self-truncating
        # while the run stays bounded
        strain_cap = strain_target + 2.0 * post_peak_strain
    if strain_cap is not None:
        if post_peak_strain is None:
            raise ValueError("strain_cap requires post_peak_strain (a cap alone is no rule)")
        if strain_cap < strain_target:
            raise ValueError(
                f"strain_cap ({strain_cap}) must not be below strain_target ({strain_target})")
    overrides = dict(material_overrides or {})
    overrides.setdefault("particle_radius", float(radius))
    material = RidgeMaterial(**overrides)
    assembly, geometry = _make_specimen(
        material, columns=columns, rows=rows, confining_stress=confining_stress,
        jitter=jitter, lattice_spacing_factor=lattice_spacing_factor, servo_gain=servo_gain,
        servo_velocity_limit=servo_velocity_limit,
        wall_friction=wall_friction, axial_servo=axial_servo)
    dt = material.recommended_dt
    thickness = assembly.thickness

    for _ in range(int(consolidation_steps)):
        if axial_servo:
            # The platen servo reads force / (servo_width * thickness); keep the
            # width reference current so the prescribed axial stress is the true
            # stress during consolidation (same defect class as the lateral servo
            # stale servo_width fixed in m20304).
            _l, _r, _b, _t = assembly.planes
            _w = max(float(_r.point[0] - _l.point[0]), 1e-9)
            for _k in (2, 3):
                _plane = assembly.planes[_k]
                if (_plane.servo_stress is not None
                        and abs(_plane.servo_width - _w) > 1e-12):
                    assembly.planes[_k] = replace(_plane, servo_width=_w)
        out = assembly.step(dt)
        assembly.last_plane_forces = out["plane_forces"]
        _advance_planes(assembly, dt)

    left, right, bottom, top = assembly.planes
    width0 = float(right.point[0] - left.point[0])
    height0 = float(top.point[1] - bottom.point[1])

    # End-of-consolidation stress state.  Recorded *before* any release of the
    # axial servo so that an under-pressurised (K0-like) consolidation is
    # visible in the output record instead of being silently assumed isotropic.
    # With ``axial_servo=False`` (legacy) the platens are position fixed and only
    # the lateral walls are pressure controlled, so sigma_v < sigma_h is the
    # expected outcome of the boundary conditions, not a numerical error.
    _pf: Any = assembly.last_plane_forces
    _sv_cons = -float(_pf[2][1]) / (width0 * thickness)
    _sh_cons = 0.5 * (-float(_pf[0][0]) / (height0 * thickness)
                      + float(_pf[1][0]) / (height0 * thickness))
    _virial_cons = out.get("virial")
    _vol_cons = max(width0 * height0 * thickness, 1e-12)
    _svi_cons = (-float(_virial_cons[1, 1]) / _vol_cons
                 if _virial_cons is not None else float("nan"))
    _shi_cons = (-float(_virial_cons[0, 0]) / _vol_cons
                 if _virial_cons is not None else float("nan"))
    consolidation_state = {
        "sigma_v": _sv_cons,
        "sigma_h": _sh_cons,
        "sigma_v_over_sigma_h": (_sv_cons / _sh_cons) if _sh_cons else float("nan"),
        "sigma_v_internal": _svi_cons,
        "sigma_h_internal": _shi_cons,
        # Stress-chain consistency at rest: the externally instrumented wall
        # traction and the Love-Weber virial must agree in a quasi-static cell.
        "sigma_v_relative_difference": ((_svi_cons - _sv_cons) / _sv_cons
                                        if _sv_cons else float("nan")),
        "sigma_h_relative_difference": ((_shi_cons - _sh_cons) / _sh_cons
                                        if _sh_cons else float("nan")),
        "platen_asymmetry": (
            (float(_pf[3][1]) / (width0 * thickness) - _sv_cons)
            / (0.5 * (float(_pf[3][1]) / (width0 * thickness) + _sv_cons))
            if _sv_cons else float("nan")),
        "target": float(confining_stress),
        "axial_servo": bool(axial_servo),
        "isotropic_within_10pct": bool(
            _sh_cons and abs(_sv_cons / _sh_cons - 1.0) <= 0.10),
    }
    if axial_servo:
        # The shear phase is displacement controlled on the top platen, so the
        # axial pressure servo must be released (a servo would fight the platen).
        for _k in (2, 3):
            _plane = assembly.planes[_k]
            assembly.planes[_k] = replace(_plane, servo_stress=None, velocity=0.0)
    if mobilisation_every:
        assembly.enable_friction_meter()
    prev = assembly.pos.detach().numpy().copy()
    reference = prev.copy()
    snapshots: list[dict[str, Any]] = []
    mobilisation: list[dict[str, float]] = []
    if record_snapshots:
        snapshots.append({"strain": 0.0, "positions": reference.copy(), "window": None})
    strain = 0.0
    history: list[dict[str, Any]] = []
    bands: list[dict[str, Any]] = []
    next_snapshot = snapshot_strain
    diameter = 2.0 * material.particle_radius
    # step budget: the loop may run past ``strain_target`` up to ``strain_cap``
    _budget = strain_target if strain_cap is None else max(strain_target, strain_cap)
    max_steps = int(math.ceil(_budget / (strain_rate * dt))) + 10
    # online peak tracker for the peak-relative stopping rule: trailing mean of
    # the deviator over a 0.01-strain window (the window the offline smoother
    # uses), so the detected peak is not a single noisy sample.
    _peak_window = max(1, int(round(0.01 / (strain_rate * dt))))
    _dev_tail: deque = deque()
    _dev_sum = 0.0
    _peak_dev_mean = -math.inf
    _peak_row = -1
    stop_reason = "steps_exhausted"
    for _step in range(max_steps):
        left, right, bottom, top = assembly.planes
        height = float(top.point[1] - bottom.point[1])
        width_now = float(right.point[0] - left.point[0])
        if lateral_control == "servo":
            # The lateral servo reads its pressure as force / (servo_width * thickness),
            # so ``servo_width`` must track the *current* specimen height.  Leaving it
            # at the value set at specimen build time makes the servo regulate the
            # initial-height-referenced stress, and the true confining pressure then
            # drifts as 1/(1 - eps_axial): at eps_axial = 0.33 the specimen sits under
            # 1.49 sigma_3 instead of sigma_3 (defect found in m20304, case
            # CASE-DEM-BIAXIAL-FRICTION: measured 174 kPa against a 100 kPa target).
            for _lateral in (0, 1):
                plane = assembly.planes[_lateral]
                if (plane.servo_stress is not None
                        and abs(plane.servo_width - height) > 1e-12):
                    assembly.planes[_lateral] = replace(
                        plane, servo_width=max(height, 1e-9))
        else:
            # isochoric shear: volume-preserving lateral walls.
            #   V = W * H = const  ->  dW/dt = W * strain_rate  (H shrinks at
            #   strain_rate * H, so the walls must open to compensate).
            # Both lateral normals point *into* the specimen, so an outward
            # motion is a negative normal velocity of magnitude dW/dt / 2.
            v_lateral = -0.5 * float(strain_rate) * width_now
            for _lateral in (0, 1):
                plane = assembly.planes[_lateral]
                if plane.servo_stress is not None:
                    plane = replace(plane, servo_stress=None)
                assembly.planes[_lateral] = replace(plane, velocity=v_lateral)
        assembly.planes[3] = replace(top, velocity=float(strain_rate * height))
        out = assembly.step(dt)
        assembly.last_plane_forces = out["plane_forces"]
        _advance_planes(assembly, dt)
        plane_forces = out["plane_forces"]
        left, right, bottom, top = assembly.planes
        width = float(right.point[0] - left.point[0])
        height = float(top.point[1] - bottom.point[1])
        sigma_v = -float(plane_forces[2][1]) / (width * thickness)
        # Both platens are recorded: in a *static* cell they carry the same axial
        # load, so their difference is a direct equilibrium/balance diagnostic.
        # The legacy headline ``sigma_v`` (bottom platen) is kept unchanged so
        # previously published records remain reproducible.
        sigma_v_bottom = sigma_v
        sigma_v_top = float(plane_forces[3][1]) / (width * thickness)
        sigma_v_mean = 0.5 * (sigma_v_bottom + sigma_v_top)
        platen_asymmetry = ((sigma_v_top - sigma_v_bottom) / sigma_v_mean
                            if sigma_v_mean else float("nan"))
        sigma_h = 0.5 * (-float(plane_forces[0][0]) / (height * thickness)
                         + float(plane_forces[1][0]) / (height * thickness))
        strain = (height0 - height) / height0
        e_lat = (width0 - width) / width0
        # Internal (Love-Weber) stress over the *material* volume enclosed by the
        # walls.  The wall-traction stress above is the externally instrumented
        # measure; the two must agree in a quasi-static cell, so recording both
        # makes the stress definition auditable (standard DEM practice: YADE
        # ``stressTensor``, LAMMPS ``compute stress/atom``).
        volume = max(width * height * thickness, 1e-12)
        virial = out.get("virial")
        if virial is not None:
            sigma_v_internal = -float(virial[1, 1]) / volume
            sigma_h_internal = -float(virial[0, 0]) / volume
        else:                                            # pragma: no cover
            sigma_v_internal = float("nan")
            sigma_h_internal = float("nan")
        # Finite-strain (logarithmic) measure of the same increments.  The
        # small-strain sum ``eps_a + eps_lat`` is only an isochoric indicator to
        # first order: at eps_a = 0.3 an exactly volume-preserving cell reports
        # eps_v(small) = -0.13, which would fail an isochoric gate for a purely
        # kinematic reason.  ``ln(H0/H) + ln(W0/W)`` is identically zero when
        # ``W * H = W0 * H0``, so the critical-state gate must be evaluated on
        # this measure for the constant-volume test.
        axial_log = math.log(height0 / max(height, 1e-12))
        lateral_log = math.log(width0 / max(width, 1e-12))
        history.append({"axial_strain": strain, "sigma_v": sigma_v,
                        "sigma_v_top": sigma_v_top,
                        "sigma_v_mean": sigma_v_mean,
                        "platen_asymmetry": platen_asymmetry,
                        "sigma_h": sigma_h, "deviator": sigma_v - sigma_h,
                        "sigma_v_internal": sigma_v_internal,
                        "sigma_h_internal": sigma_h_internal,
                        "deviator_internal": sigma_v_internal - sigma_h_internal,
                        "volumetric_strain": strain + e_lat,
                        "axial_strain_log": axial_log,
                        "volumetric_strain_log": axial_log + lateral_log,
                        "mean_stress": 0.5 * (sigma_v + sigma_h),
                        "stress_ratio": (sigma_v - sigma_h) / max(0.5 * (sigma_v + sigma_h), 1e-12)})
        if mobilisation_every and (_step % mobilisation_every) == 0:
            _sample = assembly.read_friction_meter(reset=True)
            _sample["axial_strain"] = float(strain)
            mobilisation.append(_sample)
        if strain + 1e-12 >= next_snapshot:
            next_snapshot += snapshot_strain
            window = (float(left.point[0]) + wall_margin_diameters * diameter,
                      float(right.point[0]) - wall_margin_diameters * diameter,
                      float(bottom.point[1]) + wall_margin_diameters * diameter,
                      float(top.point[1]) - wall_margin_diameters * diameter)
            current = assembly.pos.detach().numpy().copy()
            if record_snapshots:
                snapshots.append({"strain": float(strain), "positions": current.copy(),
                                  "window": window})
            try:
                band = measure_band(prev, current, bounds=window, k=k_local)
            except BandMeasurementError as exc:      # pragma: no cover - defensive
                band = {"angle_deg": float("nan"), "folded_angle_deg": float("nan"),
                        "eta2": float("nan"), "z_score": 0.0, "error": str(exc)}
            # the cumulative field (affine part removed) carries the whole
            # post-peak history and is the less noisy orientation estimator
            try:
                cumulative = measure_band(reference, current, bounds=window, k=k_local)
            except BandMeasurementError:              # pragma: no cover - defensive
                cumulative = {"folded_angle_deg": float("nan"), "eta2": float("nan"),
                              "z_score": 0.0}
            band["axial_strain"] = strain
            band["cumulative"] = {k: v for k, v in cumulative.items()
                                  if k not in ("angles_deg", "eta2_curve")}
            bands.append(band)
            prev = current
        # ---- peak-relative stopping rule (R6) --------------------------
        # R5 (CASE_BIAXIAL_SHEAR_BAND) found the *fixed* strain budget to be the
        # binding constraint on the post-peak band measurement: a specimen whose
        # deviator peak arrives near the budget end has no post-peak window at
        # all.  ``post_peak_strain`` therefore makes ``strain_target`` a
        # *minimum* and keeps loading until the deviator peak lies this far
        # behind, bounded by ``strain_cap``.  The peak is tracked online on the
        # 0.01-strain trailing mean of the deviator (the full record is not
        # available yet) and is located at the *first* row of the trailing
        # window, i.e. at or before the raw peak, so the extension errs long.
        if post_peak_strain is not None:
            dev_now = float(history[-1]["deviator"])
            _dev_tail.append((len(history) - 1, dev_now))
            _dev_sum += dev_now
            while len(_dev_tail) > _peak_window:
                _, _dropped = _dev_tail.popleft()
                _dev_sum -= _dropped
            if len(_dev_tail) == _peak_window:
                _dev_mean = _dev_sum / _peak_window
                if _dev_mean > _peak_dev_mean:
                    _peak_dev_mean = _dev_mean
                    _peak_row = _dev_tail[0][0]
        # ``strain_target`` is a *true* (logarithmic) strain budget, and the step
        # budget above is derived from it (``t = strain_target / strain_rate``),
        # because the platen velocity is proportional to the *current* height.
        # Stopping on the engineering strain instead made every run end short of
        # the declared target without saying so: a run asked for ``eps_a = 0.60``
        # stopped at engineering 0.451 (= log 0.60) when the step budget ran out,
        # which is why earlier rounds reported "eps_a -> 0.45" for a target of
        # 0.60.  Breaking on the logarithmic measure makes the declared target and
        # the delivered path the same number (deviation <= one step).
        _bound, _reason = strain_target, "strain_target"
        if post_peak_strain is not None and _peak_row >= 0:
            _pp_bound = float(history[_peak_row]["axial_strain_log"]) + post_peak_strain
            if _pp_bound > _bound:
                _bound, _reason = _pp_bound, "post_peak"
        if strain_cap is not None and _bound > strain_cap:
            _bound, _reason = strain_cap, "strain_cap"
        if axial_log >= _bound:
            stop_reason = _reason
            break

    hist = {key: np.array([row[key] for row in history]) for key in history[0]}
    window = max(1, int(round(0.01 * hist["axial_strain"].size)))
    smooth = np.convolve(hist["deviator"], np.ones(window) / window, mode="same")
    peak_index = int(np.argmax(smooth))
    sigma1 = float(hist["sigma_v"][peak_index])
    sigma3 = float(hist["sigma_h"][peak_index])
    denom = sigma1 + sigma3
    sin_phi = max(min((sigma1 - sigma3) / denom, 0.95), 0.0) if denom else 0.0
    phi_deg = math.degrees(math.asin(sin_phi))

    # dilation angle: linear fit of eps_v against eps_a over the *late* post-peak
    # window (the first post-peak increments still contain the elastic unloading
    # and the bond-breaking burst and do not represent steady dilation)
    tail = hist["axial_strain"].size - peak_index
    start = peak_index + max(5, int(round(0.4 * tail)))
    eps_a = hist["axial_strain"][start:]
    eps_v = hist["volumetric_strain"][start:]
    slope = float(np.polyfit(eps_a, eps_v, 1)[0]) if eps_a.size >= 5 else 0.0
    psi_deg = math.degrees(math.asin(max(min(-slope, 0.95), -0.95)))

    # same friction angle, but from the internal (Love-Weber) stress
    sigma1_internal = float(hist["sigma_v_internal"][peak_index])
    sigma3_internal = float(hist["sigma_h_internal"][peak_index])
    denom_internal = sigma1_internal + sigma3_internal
    sin_phi_internal = (max(min((sigma1_internal - sigma3_internal) / denom_internal, 0.95), 0.0)
                        if denom_internal else 0.0)
    phi_internal_deg = math.degrees(math.asin(sin_phi_internal))
    wall_vs_internal = {
        "sigma_v": sigma1_internal, "sigma_h": sigma3_internal,
        "sigma_v_relative_difference": ((sigma1_internal - sigma1) / sigma1
                                        if sigma1 else float("nan")),
        "sigma_h_relative_difference": ((sigma3_internal - sigma3) / sigma3
                                        if sigma3 else float("nan")),
        "friction_angle_internal_deg": phi_internal_deg,
        "friction_angle_relative_difference": ((phi_internal_deg - phi_deg) / phi_deg
                                               if phi_deg else float("nan")),
    }

    theory = theory_angles_deg(phi_deg, psi_deg)
    # Representative band: the *late post-peak* window only.  Early snapshots
    # contain a high-eta2 horizontal compaction front driven by the servo
    # (z > 3 even though there is no shear band yet), so selecting the global
    # eta2 maximum would lock onto that transient instead of the band.  The
    # headline angle is the mean of the incremental-field estimates over the
    # last 60 % of the post-peak record and is only declared *resolved* when
    # those snapshots agree (spread < 10 deg over at least three snapshots).
    peak_strain = float(hist["axial_strain"][peak_index])
    final_strain = float(hist["axial_strain"][-1])
    tail_start = peak_strain + (1.0 - float(late_window_fraction)) * max(
        final_strain - peak_strain, 0.0)
    late = [b for b in bands if b["axial_strain"] >= tail_start
            and np.isfinite(b.get("folded_angle_deg", np.nan))]
    post_peak = [float(b["folded_angle_deg"]) for b in late]
    angle_mean = float(np.mean(post_peak)) if post_peak else float("nan")
    angle_std = float(np.std(post_peak)) if post_peak else float("nan")
    resolved = bool(len(post_peak) >= 3 and angle_std < 10.0)
    angle = angle_mean if resolved else float("nan")
    best = max(late, key=lambda b: b.get("cumulative", {}).get("z_score", -np.inf)) \
        if late else None
    clean = lambda b: {k: v for k, v in b.items() if k not in ("angles_deg", "eta2_curve")}
    inertial = strain_rate * diameter * math.sqrt(
        material.ice_density / max(confining_stress, 1.0))
    return {
        "confining_stress": float(confining_stress),
        "specimen": {"columns": int(columns), "rows": int(rows),
                     "particles": int(assembly.pos.shape[0]),
                     "bonds": int(geometry["bonds"]),
                     "radius": float(material.particle_radius),
                     "jitter": float(jitter),
                     "width0": width0, "height0": height0, "dt": float(dt)},
        "stopping": {
            "strain_target": float(strain_target),
            "post_peak_strain": (None if post_peak_strain is None
                                 else float(post_peak_strain)),
            "strain_cap": None if strain_cap is None else float(strain_cap),
            "stop_reason": stop_reason,
            "online_peak_axial_strain_log": (float(history[_peak_row]["axial_strain_log"])
                                             if _peak_row >= 0 else None),
            "final_axial_strain_log": float(axial_log),
            "post_peak_span_log": (float(axial_log)
                                   - float(history[_peak_row]["axial_strain_log"])
                                   if _peak_row >= 0 else None),
            "peak_window_rows": int(_peak_window),
            "late_window_fraction": float(late_window_fraction),
            "late_window_span_cap_log": late_window_span_cap(
                late_window_fraction, post_peak_strain),
        },
        "loading": {"axial_strain_rate": float(strain_rate),
                    "final_axial_strain": float(strain),
                    "steps": int(len(hist["axial_strain"])),
                    "inertial_number": float(inertial)},
        "peak": {"axial_strain": float(hist["axial_strain"][peak_index]),
                 "sigma_v": sigma1, "sigma_h": sigma3,
                 "deviator": float(sigma1 - sigma3),
                 "friction_angle_deg": phi_deg,
                 "dilation_angle_deg": psi_deg,
                 "sin_phi": sin_phi,
                 "post_peak_d_eps_v_d_eps_a": slope},
        "band": {"angle_deg": angle, "angle_mean_deg": angle_mean,
                 "late_window_fraction": float(late_window_fraction),
                 "angle_std_deg": angle_std, "resolved": resolved,
                 "late_snapshots": len(post_peak),
                 "representative": clean(best) if best else None,
                 "history": [clean(b) for b in bands]},
        "stress_definitions": wall_vs_internal,
        "theory": theory,
        "theory_relative_error": {k: (angle - v) / v for k, v in theory.items()},
        "broken_bonds": int(assembly.broken_bonds),
        "stress_path": hist,
        "note": ("plane-strain biaxial, "
                 + ("constant confining pressure (servo walls)" if lateral_control == "servo"
                    else "constant volume (kinematic volume-preserving walls)")
                 + ", top platen displacement driven; gravity neglected"),
        "lateral_control": lateral_control,
        "mobilisation_every": int(mobilisation_every),
        "mobilisation": mobilisation,
        "consolidation_state": consolidation_state,
        "snapshots": snapshots,
    }