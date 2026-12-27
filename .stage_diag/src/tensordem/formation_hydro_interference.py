"""Hydrodynamic interference of a two-ship column formation (potential flow).

Purpose
-------
The ``formation-ice-channel`` research case (see
:mod:`tensordem.ice_channel_formation`) quantifies the *ice* resistance of a
column formation with DEM.  The companion question -- how the lead ship's
wake modifies the follower's *hydrodynamic* resistance as a function of the
longitudinal spacing -- had no benchmark.  This module supplies the missing
piece:

* a **source-only Rankine panel method** (free surface handled by the image
  system) for a rectangular box hull advancing at constant speed;
* a **tandem** configuration in which the lead ship's solved source
  distribution is evaluated at the follower's panels, giving the *induced
  velocity field* that the follower experiences;
* an **interference coefficient** ``C_ij(d)`` -- the area-weighted mean
  axial velocity induced at the follower by the lead, normalised by the ship
  speed.

Formulation (source-only, well-posed for a closed body in steady flow)
-----------------------------------------------------------------------
The velocity potential is a source distribution on the wetted hull,

    phi(x) = sum_j sigma_j G(x, x_j) A_j,   G = 1 / (4 pi r),

and the no-penetration boundary condition ``d(phi)/dn = V . n`` on the hull
gives, at panel ``i`` (limit taken from the fluid side),

    (1/2) sigma_i + sum_{j != i} sigma_j dG/dn_i A_j = V . n_i,

a square ``n x n`` system.  The compatibility condition
``integral(V . n) dS = 0`` (true for any closed surface) guarantees the net
source strength vanishes to leading order, so the far field is a **dipole**
and the induced velocity decays as ``1/d^3`` -- the scaling that tow-tank
ship-ship interference measurements robustly show.

The model is *potential flow* (inviscid, irrotational, free surface).  It
captures the *added-mass / pressure* part of the interference but **not**
the viscous wake deficit; that limitation is stated in the ``grade`` field
of every output and in the report.

All quantities are SI: m, s, kg, N.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = [
    "HullBox",
    "Panel",
    "box_panels",
    "solve_panels",
    "induced_velocity",
    "interference_case",
    "coupling_coefficient",
]

#: Water density (kg/m^3) -- same as the rest of the package.
RHO_WATER = 1025.0
#: Gravity (m/s^2).
GRAVITY = 9.80665


@dataclass(frozen=True)
class HullBox:
    """Rectangular box hull (the formation-ice-channel case hull).

    The box is centred on the origin, its longitudinal axis along +x, and its
    top flush with the free surface ``z = 0`` (the case hull has no
    freeboard).  ``draught_m`` is the depth below the surface.
    """

    length_m: float = 80.0
    beam_m: float = 20.0
    draught_m: float = 4.0

    def __post_init__(self) -> None:
        for name in ("length_m", "beam_m", "draught_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number")

    @property
    def wetted_area_m2(self) -> float:
        """Wetted surface area (bottom + two sides + stern)."""
        l, b, d = self.length_m, self.beam_m, self.draught_m
        return l * b + 2.0 * (l * d + b * d)

    @property
    def volume_m3(self) -> float:
        return self.length_m * self.beam_m * self.draught_m


@dataclass(frozen=True)
class Panel:
    """One flat quadrilateral panel on the hull surface."""

    centre: tuple[float, float, float]
    normal: tuple[float, float, float]
    area_m2: float


def box_panels(
    hull: HullBox, *, n_x: int = 8, n_b: int = 4, n_d: int = 2
) -> list[Panel]:
    """Discretise the wetted box surface into flat panels.

    Bottom: ``n_x`` x ``n_b``; each side: ``n_x`` x ``n_d``; stern:
    ``n_b`` x ``n_d``.  Normals point *out of the fluid* (into the hull).
    """
    l, b, d = hull.length_m, hull.beam_m, hull.draught_m
    panels: list[Panel] = []
    dx, dy, dz = l / n_x, b / n_b, d / n_d

    # Bottom (z = -d), normal (0, 0, -1).
    for i in range(n_x):
        for j in range(n_b):
            cx = -l / 2.0 + (i + 0.5) * dx
            cy = -b / 2.0 + (j + 0.5) * dy
            panels.append(Panel((cx, cy, -d), (0.0, 0.0, -1.0), dx * dy))

    # Port / starboard sides (y = -/+ b/2).
    for i in range(n_x):
        for k in range(n_d):
            cx = -l / 2.0 + (i + 0.5) * dx
            cz = -d + (k + 0.5) * dz
            panels.append(Panel((cx, -b / 2.0, cz), (0.0, -1.0, 0.0), dx * dz))
            panels.append(Panel((cx, +b / 2.0, cz), (0.0, +1.0, 0.0), dx * dz))

    # Stern (x = -l/2), normal (-1, 0, 0).
    for j in range(n_b):
        for k in range(n_d):
            cy = -b / 2.0 + (j + 0.5) * dy
            cz = -d + (k + 0.5) * dz
            panels.append(Panel((-l / 2.0, cy, cz), (-1.0, 0.0, 0.0), dy * dz))

    # Bow (x = +l/2), normal (+1, 0, 0).  Including the bow closes the
    # wetted surface (together with the image system across the free
    # surface) so the net source strength vanishes and the far field is a
    # dipole (1/d^3) rather than a monopole (1/d^2).
    for j in range(n_b):
        for k in range(n_d):
            cy = -b / 2.0 + (j + 0.5) * dy
            cz = -d + (k + 0.5) * dz
            panels.append(Panel((+l / 2.0, cy, cz), (+1.0, 0.0, 0.0), dy * dz))

    return panels


def _image(z: float) -> float:
    return -z


def solve_panels(
    panels: Sequence[Panel],
    *,
    speed_m_s: float = 1.0,
    free_surface: bool = True,
) -> np.ndarray:
    """Solve the source-only Rankine integral equation.

    Boundary condition: the normal velocity at each panel equals the normal
    component of the body velocity (purely axial, +x).  Returns the source
    strength ``sigma`` per panel.
    """
    n = len(panels)
    if n == 0:
        return np.zeros(0)
    u_body = (speed_m_s, 0.0, 0.0)
    a = np.zeros((n, n))
    b = np.zeros(n)
    for i, pi in enumerate(panels):
        b[i] = (
            u_body[0] * pi.normal[0]
            + u_body[1] * pi.normal[1]
            + u_body[2] * pi.normal[2]
        )
        a[i, i] = 0.5  # source self-term (fluid-side limit)
        for j, pj in enumerate(panels):
            if i == j:
                continue
            d = (
                pi.centre[0] - pj.centre[0],
                pi.centre[1] - pj.centre[1],
                pi.centre[2] - pj.centre[2],
            )
            a[i, j] = _dG_dn(d, pi.normal, pj.area_m2, free_surface)
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(a, b, rcond=None)[0]


def _dG_dn(
    d: tuple[float, float, float],
    n_field: tuple[float, float, float],
    area: float,
    free_surface: bool,
) -> float:
    """``dG/dn_field * A`` for a unit source at the panel centre.

    ``d`` is the vector from the source (panel ``j``) to the field point
    (panel ``i``); ``n_field`` is the normal at the field point.  With a
    free surface at ``z = 0`` the image source at ``z -> -z`` is added.
    """
    def one(dx: float, dy: float, dz: float) -> float:
        r2 = dx * dx + dy * dy + dz * dz
        if r2 == 0.0:
            return 0.0
        r3 = r2 * math.sqrt(r2)
        # dG/dn_field = - (d . n_field) / (4 pi r^3).
        return -(dx * n_field[0] + dy * n_field[1] + dz * n_field[2]) / (
            4.0 * math.pi * r3
        )

    val = one(d[0], d[1], d[2])
    if free_surface:
        val += one(d[0], d[1], _image(d[2]))
    return val * area


def induced_velocity(
    panels: Sequence[Panel],
    sigma: np.ndarray,
    field_points: Sequence[tuple[float, float, float]],
    *,
    free_surface: bool = True,
) -> np.ndarray:
    """Velocity induced by the source distribution at ``field_points``.

    ``u(x) = sum_j sigma_j A_j dG/dx``.  Returns shape
    ``(len(field_points), 3)``.
    """
    out = np.zeros((len(field_points), 3))
    for k, fp in enumerate(field_points):
        vx = vy = vz = 0.0
        for j, pj in enumerate(panels):
            d = (
                fp[0] - pj.centre[0],
                fp[1] - pj.centre[1],
                fp[2] - pj.centre[2],
            )
            r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
            if r2 == 0.0:
                continue
            r3 = r2 * math.sqrt(r2)
            s = sigma[j] * pj.area_m2 / (4.0 * math.pi)
            # u = - sigma A /(4 pi) * d / r^3  (gradient of 1/r).
            vx -= s * d[0] / r3
            vy -= s * d[1] / r3
            vz -= s * d[2] / r3
            if free_surface:
                d_i = (d[0], d[1], _image(d[2]))
                r2_i = d_i[0] ** 2 + d_i[1] ** 2 + d_i[2] ** 2
                if r2_i > 0.0:
                    r3_i = r2_i * math.sqrt(r2_i)
                    vx -= s * d_i[0] / r3_i
                    vy -= s * d_i[1] / r3_i
                    vz -= s * d_i[2] / r3_i
        out[k] = (vx, vy, vz)
    return out


def interference_case(
    hull: HullBox,
    *,
    speed_m_s: float = 1.0,
    spacing_m: float = 80.0,
    n_x: int = 8,
    n_b: int = 4,
    n_d: int = 2,
) -> dict[str, Any]:
    """Two-ship tandem interference at a given spacing.

    The lead ship is centred at the origin; the follower is centred at
    ``x = -spacing_m`` (behind the lead; both move in +x).  The
    interference coefficient is the area-weighted mean axial velocity induced
    at the follower's panels by the lead's source distribution, normalised by
    the ship speed.
    """
    lead_panels = box_panels(hull, n_x=n_x, n_b=n_b, n_d=n_d)
    sigma_l = solve_panels(lead_panels, speed_m_s=speed_m_s)

    fol_panels = [
        Panel(
            (p.centre[0] - spacing_m, p.centre[1], p.centre[2]),
            p.normal,
            p.area_m2,
        )
        for p in lead_panels
    ]
    fp = [p.centre for p in fol_panels]
    u_ind = induced_velocity(lead_panels, sigma_l, fp)
    areas = np.array([p.area_m2 for p in fol_panels])
    mean_u_ax = float(np.sum(u_ind[:, 0] * areas) / np.sum(areas))
    return {
        "hull": {
            "length_m": hull.length_m,
            "beam_m": hull.beam_m,
            "draught_m": hull.draught_m,
            "wetted_area_m2": hull.wetted_area_m2,
        },
        "speed_m_s": speed_m_s,
        "spacing_m": spacing_m,
        "spacing_L": spacing_m / hull.length_m,
        "n_panels": len(lead_panels),
        "mean_induced_axial_m_s": mean_u_ax,
        "interference_coefficient": mean_u_ax / speed_m_s,
        "grade": "POTENTIAL_FLOW",
        "note": (
            "Inviscid, irrotational, free-surface source-only Rankine "
            "solution.  Captures the added-mass / pressure part of the "
            "interference; the viscous wake deficit is NOT included."
        ),
    }


def coupling_coefficient(
    hull: HullBox,
    *,
    speed_m_s: float = 1.0,
    spacings_m: Sequence[float] = (80.0, 160.0, 400.0, 800.0, 1600.0, 4000.0),
    n_x: int = 8,
    n_b: int = 4,
    n_d: int = 2,
) -> dict[str, Any]:
    """Sweep the spacing and return the coupling coefficient ``C_ij(d)``.

    In the far field the coefficient should decay as ``~ 1/d^3`` (dipole).
    """
    rows = []
    for s in spacings_m:
        c = interference_case(
            hull,
            speed_m_s=speed_m_s,
            spacing_m=float(s),
            n_x=n_x,
            n_b=n_b,
            n_d=n_d,
        )
        rows.append(
            {
                "spacing_m": c["spacing_m"],
                "spacing_L": c["spacing_L"],
                "C_ij": c["interference_coefficient"],
                "mean_induced_axial_m_s": c["mean_induced_axial_m_s"],
            }
        )
    return {
        "hull": {
            "length_m": hull.length_m,
            "beam_m": hull.beam_m,
            "draught_m": hull.draught_m,
        },
        "speed_m_s": speed_m_s,
        "rows": rows,
        "grade": "POTENTIAL_FLOW",
    }
