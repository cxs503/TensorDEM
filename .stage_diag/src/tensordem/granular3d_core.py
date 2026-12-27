"""3-D granular DEM core: spatial-hash neighbour search + contact laws.

Shared numerical kernel for the m5481 granular-flow benchmarks (Beverloo silo
discharge, direct-shear mu(I) rheology).  Deliberately a standalone,
dependency-light kernel (numpy + scipy cKDTree) so the heavy runs can be
sharded across cores without a torch dependency.

Contact laws (identical convention to ``tensordem.repose_calibration``):

* normal: linear spring-dashpot, ``F_n = max(k_n delta - gamma v_n, 0)`` with
  the dashpot ``gamma`` derived from the coefficient of restitution;
* tangential: Cundall-Strack incremental spring, saturated at ``mu |F_n|``;
* rolling: isotropic rolling spring saturated at ``mu_r R_eff |F_n|``.

All quantities are SI (m, kg, s, N, rad).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def damping_ratio(restitution: float) -> float:
    """zeta = |ln e| / sqrt(pi^2 + ln^2 e) (dashpot from restitution)."""
    e = max(min(restitution, 1.0 - 1e-12), 1e-6)
    ln_e = math.log(e)
    return abs(ln_e) / math.sqrt(math.pi ** 2 + ln_e ** 2)


@dataclass(frozen=True)
class Material3D:
    """Monodisperse-sphere material + contact parameters (SI)."""
    radius: float = 0.005
    density: float = 2500.0
    mu: float = 0.5
    mu_rolling: float = 0.05
    restitution: float = 0.3
    kn: float = 1.0e5
    kt_ratio: float = 0.5
    gravity: float = 9.81
    #: rolling-resistance lever convention (cross-validated against the
    #: LIGGGHTS EPSD2 model, ``docs/XVAL_DEM_ROUND2_METHOD_SELECTION.md``):
    #: ``"particle_radius"`` (legacy TensorDEM, lever = r for every contact
    #: kind) or ``"reduced_radius"`` (LIGGGHTS ``reff``: r for a wall,
    #: radi*radj/(radi+radj) = r/2 for equal spheres).  Default keeps every
    #: historical result bit for bit.
    rolling_lever: str = "particle_radius"
    #: include the normal (torsion / drilling) part of the relative spin in the
    #: rolling spring.  LIGGGHTS removes it unless ``torsionTorque`` is on;
    #: ``True`` (default) is the legacy TensorDEM behaviour.
    rolling_torsion: bool = True
    #: viscous damping ratio of the *tangential* contact mode (Cundall-Strack
    #: shear dashpot).  ``0.0`` (default) keeps the historical undamped
    #: tangential spring, bit for bit.  A value > 0 dissipates the tangential
    #: contact oscillation, which otherwise never decays and aliases against
    #: the traction sampling (see ``tensordem.shear_cell``).
    tangential_damping_ratio: float = 0.0
    #: use the *normal* dashpot's damping ratio for the tangential mode as
    #: well (Cundall-Strack viscous damping with one coefficient ratio for
    #: both directions).  Takes precedence over ``tangential_damping_ratio``.
    tangential_damping_match_normal: bool = False

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    @property
    def mass(self) -> float:
        return self.density * 4.0 / 3.0 * math.pi * self.radius ** 3

    @property
    def inertia(self) -> float:
        return 0.4 * self.mass * self.radius ** 2

    @property
    def kt(self) -> float:
        return self.kt_ratio * self.kn

    @property
    def kr(self) -> float:
        return self.kt * self.radius ** 2

    @property
    def pair_rolling_reff(self) -> float:
        """Rolling lever arm of a grain-grain contact under the active convention."""
        if self.rolling_lever == "particle_radius":
            return self.radius
        if self.rolling_lever == "reduced_radius":
            return 0.5 * self.radius          # radi*radj/(radi+radj), equal spheres
        raise ValueError(f"unknown rolling_lever {self.rolling_lever!r}")

    @property
    def wall_rolling_reff(self) -> float:
        """Rolling lever arm of a grain-wall contact (both conventions: ``r``)."""
        if self.rolling_lever not in ("particle_radius", "reduced_radius"):
            raise ValueError(f"unknown rolling_lever {self.rolling_lever!r}")
        return self.radius

    @property
    def pair_rolling_kr(self) -> float:
        """Rolling spring stiffness matching :attr:`pair_rolling_reff` (kt reff^2)."""
        return self.kt * self.pair_rolling_reff ** 2

    @property
    def wall_rolling_kr(self) -> float:
        """Rolling spring stiffness of a wall contact (= ``kt r^2`` = :attr:`kr`)."""
        return self.kt * self.wall_rolling_reff ** 2

    @property
    def zeta(self) -> float:
        return damping_ratio(self.restitution)

    @property
    def gamma_pair(self) -> float:
        """Pair dashpot coefficient (reduced mass m/2)."""
        return 2.0 * self.zeta * math.sqrt(self.kn * 0.5 * self.mass)

    @property
    def gamma_wall(self) -> float:
        """Rigid-counterpart dashpot (full mass)."""
        return 2.0 * self.zeta * math.sqrt(self.kn * self.mass)

    @property
    def gamma_t_pair(self) -> float:
        """Tangential (shear) dashpot of a pair contact, ``2 zeta_t sqrt(k_t m_eff)``.

        ``m_eff = m/2`` for two equal spheres, ``k_t = kt``.  Zero when the
        tangential mode is left undamped (historical behaviour).
        """
        zeta_t = self.zeta if self.tangential_damping_match_normal else self.tangential_damping_ratio
        if zeta_t <= 0.0:
            return 0.0
        return 2.0 * zeta_t * math.sqrt(self.kt * 0.5 * self.mass)

    @property
    def timestep(self) -> float:
        """Resolve the stiffest linear spring by 20 steps per period."""
        period = 2.0 * math.pi * math.sqrt((0.5 * self.mass) / self.kn)
        return period / 20.0


def hcp_positions_in_cylinder(radius: float, cylinder_radius: float,
                             fill_height: float, *, packing_gap: float = 0.02,
                             jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """Deterministic HCP column inside a cylinder (same lattice as the
    torch reference solver, so the two are directly comparable)."""
    r = radius
    spacing = 2.0 * r * (1.0 + packing_gap)
    layer_dz = spacing * math.sqrt(2.0 / 3.0)
    n_layers = max(1, int(math.floor((fill_height - r) / layer_dz)) + 1)
    r_max = cylinder_radius - r * 1.02
    row_pitch = spacing * math.sqrt(3.0) / 2.0
    shift_x = 0.5 * spacing
    shift_y = spacing / (2.0 * math.sqrt(3.0))
    pts: list[tuple[float, float, float]] = []
    for layer in range(n_layers):
        z = r + layer * layer_dz
        odd = layer % 2 == 1
        span = int(math.ceil((cylinder_radius + spacing) / spacing))
        for ix in range(-span, span + 1):
            for iy in range(-span, span + 1):
                x = ix * spacing + 0.5 * spacing * (iy % 2)
                y = iy * row_pitch
                if odd:
                    x += shift_x
                    y += shift_y
                if math.hypot(x, y) <= r_max:
                    pts.append((x, y, z))
    pos = np.asarray(pts, dtype=np.float64)
    if pos.size == 0:
        raise ValueError("packing produced no particles")
    if jitter:
        rng = np.random.default_rng(seed)
        pos = pos + rng.standard_normal(pos.shape) * (jitter * r)
    pos[:, 2] = np.maximum(pos[:, 2], r * 1.001)
    return pos


def hcp_positions_in_box(radius: float, box_width: float, box_depth: float,
                         fill_height: float, *, packing_gap: float = 0.02,
                         jitter: float = 0.0, seed: int = 0,
                         margin: float | None = None) -> np.ndarray:
    """Deterministic HCP packing inside a rectangular box (shear cell).

    ``margin`` is the wall clearance; the legacy default is an absolute 1 mm,
    which is *not* scale invariant -- pass a fraction of ``radius`` (the
    coarse-graining device uses ``0.2 r``) when comparing geometrically scaled
    systems, otherwise the lattice registration and the particle count change
    with the scale and contaminate the comparison.
    """
    r = radius
    if margin is None:
        margin = 1.0e-3
    spacing = 2.0 * r * (1.0 + packing_gap)
    layer_dz = spacing * math.sqrt(2.0 / 3.0)
    n_layers = max(1, int(math.floor((fill_height - r) / layer_dz)) + 1)
    row_pitch = spacing * math.sqrt(3.0) / 2.0
    shift_x = 0.5 * spacing
    shift_y = spacing / (2.0 * math.sqrt(3.0))
    x_min, x_max = r + margin, box_width - r - margin
    y_min, y_max = r + margin, box_depth - r - margin
    pts: list[tuple[float, float, float]] = []
    for layer in range(n_layers):
        z = r + layer * layer_dz
        odd = layer % 2 == 1
        span_x = int(math.ceil((box_width + spacing) / spacing))
        span_y = int(math.ceil((box_depth + spacing) / spacing))
        for ix in range(-span_x, span_x + 1):
            for iy in range(-span_y, span_y + 1):
                    x = ix * spacing + 0.5 * spacing * (iy % 2)
                    y = iy * row_pitch
                    if odd:
                        x += shift_x
                        y += shift_y
                    if x_min <= x <= x_max and y_min <= y <= y_max:
                        pts.append((x, y, z))
    pos = np.asarray(pts, dtype=np.float64)
    if pos.size == 0:
        raise ValueError("packing produced no particles")
    if jitter:
        rng = np.random.default_rng(seed)
        pos = pos + rng.standard_normal(pos.shape) * (jitter * r)
    pos[:, 2] = np.maximum(pos[:, 2], r * 1.001)
    return pos


class ContactState:
    """Per-pair tangential/rolling state, keyed by (i, j) with i < j.

    The pair list changes every step as particles move; the state is carried
    across steps by pair key so that a contact that persists keeps its
    incremental displacement, and a broken contact is dropped.
    """
    __slots__ = ("tang", "roll")

    def __init__(self) -> None:
        self.tang: dict[tuple[int, int], np.ndarray] = {}
        self.roll: dict[tuple[int, int], np.ndarray] = {}


def minimum_image(dvec: np.ndarray, box) -> np.ndarray:
    """Wrap pair separations into the minimum image of a (partially) periodic box.

    ``box`` is ``(Lx, Ly, Lz)``; an entry that is ``None``, ``inf`` or ``<= 0``
    means that axis is non-periodic (open) and is left untouched.  This is the
    convention used by :func:`build_pairs` / :func:`contact_forces` when
    ``box`` is given (e.g. chute flow: periodic down-slope + spanwise, open
    free surface).
    """
    dvec = np.asarray(dvec, dtype=np.float64)
    if box is None:
        return dvec
    out = dvec
    for axis in range(min(3, out.shape[1])):
        length = box[axis] if axis < len(box) else None
        if length is None or not np.isfinite(length) or length <= 0.0:
            continue
        out[:, axis] -= length * np.round(out[:, axis] / length)
    return out


def build_pairs(pos: np.ndarray, radius: float,
                box=None) -> tuple[np.ndarray, np.ndarray]:
    """All pairs within 2r (candidate contacts), via a cKDTree.

    ``box`` (optional) = ``(Lx, Ly, Lz)`` periodic box lengths; ``None``/``inf``
    entries are treated as open (non-periodic) axes.  With a periodic box the
    neighbour search itself uses the minimum image, so contacts that straddle a
    periodic boundary are found (see :func:`minimum_image`).

    Returns (iu, ju) integer arrays with iu < ju.
    """
    n = len(pos)
    if n < 2:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    if box is None:
        tree = cKDTree(pos)
    else:
        boxsize = np.asarray(
            [float(b) if (b is not None and np.isfinite(b) and b > 0.0) else 0.0
             for b in box], dtype=np.float64)
        periodic = boxsize > 0.0
        wrapped = np.array(pos, dtype=np.float64, copy=True)
        values = wrapped[:, periodic] % boxsize[periodic]
        # Rounding a tiny negative coordinate modulo L can return L itself.
        wrapped[:, periodic] = np.where(values == boxsize[periodic], 0.0, values)
        tree = cKDTree(wrapped, boxsize=boxsize)
    pairs = tree.query_pairs(2.0 * radius, output_type="ndarray")
    iu = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    ju = np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    return iu, ju


def contact_forces(pos: np.ndarray, vel: np.ndarray, omega: np.ndarray,
                   iu: np.ndarray, ju: np.ndarray, state: ContactState,
                   mat: Material3D, dt: float,
                   state_keys: np.ndarray | None = None,
                   box=None, return_pairs: bool = False
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised particle-particle contact forces and torques.

    ``iu``/``ju`` index into ``pos``/``vel``/``omega``.  ``state_keys`` is an
    integer array (one per pair) used as the stable key for the per-pair
    tangential/rolling state, so the state survives when the active particle
    set changes (e.g. discharged particles dropped from the silo).  Default:
    ``iu * len(pos) + ju``.

    ``box`` (optional) selects periodic minimum-image separations for the
    pair vector (see :func:`minimum_image`); with ``box`` the pair list must
    also have been built with the same ``box`` (:func:`build_pairs`).

    Updates ``state.tang`` / ``state.roll`` in place.  Returns
    ``(force (n,3), torque (n,3))``.
    """
    n = len(pos)
    if state_keys is None:
        state_keys = iu * n + ju
    force = np.zeros((n, 3), dtype=np.float64)
    torque = np.zeros((n, 3), dtype=np.float64)
    r = mat.radius
    kn, kt = mat.kn, mat.kt
    mu, mu_r = mat.mu, mat.mu_rolling
    gamma = mat.gamma_pair

    dvec = pos[ju] - pos[iu]
    if box is not None:
        dvec = minimum_image(dvec, box)
    dist = np.linalg.norm(dvec, axis=1)
    overlap = 2.0 * r - dist
    active = overlap > 0.0
    if not active.any():
        state.tang.clear()
        state.roll.clear()
        if return_pairs:
            empty = {"iu": np.zeros(0, dtype=np.int64),
                     "ju": np.zeros(0, dtype=np.int64),
                     "force_on_i": np.zeros((0, 3)), "branch": np.zeros((0, 3)),
                     "f_n": np.zeros(0), "f_t": np.zeros((0, 3))}
            return force, torque, empty
        return force, torque

    iu_a, ju_a = iu[active], ju[active]
    dvec_a, overlap_a = dvec[active], overlap[active]
    nvec = dvec_a / np.maximum(np.linalg.norm(dvec_a, axis=1), 1e-30)[:, None]

    v_rel = vel[ju_a] - vel[iu_a]
    v_n = (v_rel * nvec).sum(axis=1)
    f_n = np.maximum(kn * overlap_a - gamma * v_n, 0.0)

    # tangential relative velocity at the contact point (includes rotation)
    v_t = v_rel - v_n[:, None] * nvec
    if mat.mu > 0.0:
        # surface velocity of each body at the contact point
        surf_i = np.cross(omega[iu_a], nvec * r)
        surf_j = np.cross(omega[ju_a], -nvec * r)
        v_t_surf = (v_rel - v_n[:, None] * nvec) + (surf_j - surf_i)
        keys = state_keys[active]
        # avoid allocating a zeros(3) per lookup: fetch, then fill the misses
        cur = [state.tang.get(k) for k in keys]
        if any(c is None for c in cur):
            tang = np.array([np.zeros(3) if c is None else c for c in cur],
                            dtype=np.float64)
        else:
            tang = np.array(cur, dtype=np.float64)
        tang = tang + v_t_surf * dt
        tnorm = np.linalg.norm(tang, axis=1)
        cap = mu * f_n / kt
        scale = np.where(tnorm > cap, cap / np.maximum(tnorm, 1e-30), 1.0)
        tang = tang * scale[:, None]
        f_t = -kt * tang
        if mat.gamma_t_pair > 0.0:
            # Cundall-Strack shear dashpot: the viscous part opposes the
            # tangential slip velocity and is *not* stored in the spring
            # history.  Without it the tangential spring is a lossless
            # oscillator (period ~ 0.7 ms here) that never decays.
            f_t = f_t - mat.gamma_t_pair * v_t_surf
            # LIGGGHTS convention: the *total* tangential force is limited to
            # the Coulomb cone mu * f_n.
            ft_mag = np.linalg.norm(f_t, axis=1)
            ft_max = mu * f_n
            sc = np.where(ft_mag > ft_max, ft_max / np.maximum(ft_mag, 1e-30), 1.0)
            f_t = f_t * sc[:, None]
        for k, key in enumerate(keys):
            state.tang[key] = tang[k]
    else:
        f_t = np.zeros_like(v_t)

    f_total = f_n[:, None] * nvec + f_t
    # n points i -> j; the repulsive force pushes i away from j (-n) and j
    # away from i (+n).  (Same convention as repose_calibration.)
    np.add.at(force, iu_a, -f_total)
    np.add.at(force, ju_a, f_total)
    if return_pairs:
        # per-pair forces for virial / fabric estimators: the *total* force
        # array is a per-particle sum and cannot be used for that purpose.
        pair_out = {"iu": iu_a, "ju": ju_a, "force_on_i": -f_total,
                    "branch": dvec_a, "f_n": f_n, "f_t": f_t}

    if mat.mu > 0.0:
        # torque on i = r_i x f_t ; on j = r_j x (-f_t); both equal r_i x f_t
        t_i = np.cross(-nvec * r, f_t)
        np.add.at(torque, iu_a, t_i)
        np.add.at(torque, ju_a, t_i)

    if mat.mu_rolling > 0.0:
        kr = mat.pair_rolling_kr
        spin = omega[ju_a] - omega[iu_a]
        keys = state_keys[active]
        cur = [state.roll.get(k) for k in keys]
        if any(c is None for c in cur):
            roll = np.array([np.zeros(3) if c is None else c for c in cur],
                            dtype=np.float64)
        else:
            roll = np.array(cur, dtype=np.float64)
        roll = roll + spin * dt
        if not mat.rolling_torsion:
            roll -= (roll * nvec).sum(axis=1)[:, None] * nvec
        rnorm = np.linalg.norm(roll, axis=1)
        cap_r = (mu_r * mat.pair_rolling_reff * f_n) / kr
        scale_r = np.where(rnorm > cap_r, cap_r / np.maximum(rnorm, 1e-30), 1.0)
        roll = roll * scale_r[:, None]
        for k, key in enumerate(keys):
            state.roll[key] = roll[k]
        torque_r = -kr * roll
        np.add.at(torque, iu_a, -torque_r)
        np.add.at(torque, ju_a, torque_r)

    # drop state for pairs that are no longer in contact
    active_keys = set(state_keys[active].tolist())
    for key in list(state.tang.keys()):
        if key not in active_keys:
            del state.tang[key]
    for key in list(state.roll.keys()):
        if key not in active_keys:
            del state.roll[key]

    if return_pairs:
        return force, torque, pair_out
    return force, torque
