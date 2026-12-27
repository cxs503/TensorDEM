"""Critical-state contact-fabric anisotropy in a 2-D biaxial compression cell.

Measured object
---------------
The contact-normal fabric tensor

    F_ij = <n_i n_j>,   n = unit contact normal,

of a 2-D granular assembly driven by a plane-strain biaxial compression test
to the critical state.  The deviatoric anisotropy

    a = (F_11 - F_22) / (F_11 + F_22)

is measured in the **loading frame**, where direction 1 is the major principal
stress axis (axial, the compression direction) and direction 2 is the minor
principal stress axis (lateral, the confining direction).  For a biaxial cell
the loading axes coincide with the principal stress axes, so the loading-frame
anisotropy *is* the frame-invariant principal-axis anisotropy -- the quantity
reported by Rothenburg & Bathurst (1989, *J. Mech. Phys. Solids* **37**,
63-81), who found a critical-state value ``a_c ~ 0.2-0.3`` for 2-D granular
assemblies.

Why biaxial, not plane shear
----------------------------
The reference is a *biaxial-compression* result.  In homogeneous plane shear
the steady-state fabric principal axes rotate ~45 deg away from the shear
axes, so the shear-axis anisotropy cancels to ~0 by construction and even the
frame-invariant principal-axis anisotropy sits below the biaxial band.  A
biaxial cell removes that frame mismatch: the loading axes are the principal
axes, so the loading-frame ``a`` is directly comparable to ``a_c``.

Apparatus
---------
The production biaxial engine :func:`tensordem.biaxial_shear_band.
run_biaxial_shear_band` is used with an **unbonded, frictional** specimen
(``freeze_bond_fraction = 0``) and **frictionless lateral servo walls**
(``wall_friction = 0``), i.e. the same configuration the validated
CASE-DEM-BIAXIAL-FRICTION benchmark uses for cohesionless sand.  The engine
records the particle positions at every strain snapshot
(``record_snapshots=True``); the fabric is then measured *offline* from those
positions over the steady (critical-state) window, so this module adds a
measurement, not a second contact model.

Units are SI (stresses in Pa, radius in m); the anisotropy ``a`` is
dimensionless and unit-independent.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

__all__ = [
    "contact_fabric",
    "fabric_window",
    "run_biaxial_fabric_case",
]


def contact_fabric(positions: np.ndarray, radius: float,
                   *, skin: float = 0.05, tol: float = 1e-9) -> Dict[str, float]:
    """Contact-normal fabric ``F_ij = <n_i n_j>`` of a monodisperse 2-D config.

    ``positions`` is an ``(N, 2)`` array in the **loading frame**: column 0 is
    the lateral direction (minor principal stress, direction 2) and column 1
    is the axial direction (major principal stress, direction 1).  The contact
    set is every pair with centre distance below ``2*radius + tol`` (the
    touching/overlapping network); ``skin`` only widens the neighbour search.

    Returns ``F_11`` (axial), ``F_22`` (lateral), ``F_12``, the loading-frame
    anisotropy ``a = (F_11 - F_22)/(F_11 + F_22)``, the coordination number and
    the contact count.  At the biaxial critical state ``F_11 > F_22`` so
    ``a > 0``.
    """
    from scipy.spatial import cKDTree

    pos = np.asarray(positions, dtype=float)
    n = int(pos.shape[0])
    if n < 2 or radius <= 0.0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F_11": float("nan"), "F_22": float("nan"),
                "F_12": float("nan"), "a": float("nan")}
    tree = cKDTree(pos)
    pairs = tree.query_pairs(2.0 * radius + skin, output_type="ndarray")
    if pairs.size == 0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F_11": float("nan"), "F_22": float("nan"),
                "F_12": float("nan"), "a": float("nan")}
    i, j = pairs[:, 0], pairs[:, 1]
    d = pos[j] - pos[i]
    dist = np.linalg.norm(d, axis=1)
    touch = (dist < 2.0 * radius + tol) & (dist > 1e-12)
    nc = int(np.count_nonzero(touch))
    if nc == 0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F_11": float("nan"), "F_22": float("nan"),
                "F_12": float("nan"), "a": float("nan")}
    d = d[touch]
    dist = dist[touch]
    nx = d[:, 0] / dist          # lateral (direction 2)
    ny = d[:, 1] / dist          # axial   (direction 1)
    F11 = float(np.mean(ny * ny))   # axial
    F22 = float(np.mean(nx * nx))   # lateral
    F12 = float(np.mean(nx * ny))
    tr = F11 + F22
    a = (F11 - F22) / tr if tr > 0.0 else float("nan")
    return {"n_contacts": nc, "coordination": 2.0 * nc / n,
            "F_11": F11, "F_22": F22, "F_12": F12, "a": a}


def _window_fabric(snapshots: Sequence[Dict[str, Any]], radius: float,
                   lo: float, hi: float) -> Dict[str, Any]:
    """Mean fabric tensor + anisotropy over snapshots with strain in [lo, hi]."""
    sel = [s for s in snapshots if lo <= float(s["strain"]) <= hi]
    if not sel:
        return {"n_samples": 0, "n_contacts": 0, "F_11": float("nan"),
                "F_22": float("nan"), "F_12": float("nan"),
                "a": float("nan"), "a_principal": float("nan"),
                "principal_axis_deg": float("nan")}
    F11 = float(np.mean([contact_fabric(s["positions"], radius)["F_11"]
                         for s in sel]))
    F22 = float(np.mean([contact_fabric(s["positions"], radius)["F_22"]
                         for s in sel]))
    F12 = float(np.mean([contact_fabric(s["positions"], radius)["F_12"]
                         for s in sel]))
    nc = int(np.mean([contact_fabric(s["positions"], radius)["n_contacts"]
                      for s in sel]))
    tr = F11 + F22
    a = (F11 - F22) / tr if tr > 0.0 else float("nan")
    # frame-invariant principal-axis anisotropy amplitude (diagnostic: in a
    # biaxial cell the loading axes are the principal axes, so a_principal
    # must agree with the loading-frame a; a large gap would flag a frame
    # mismatch of the kind that failed the plane-shear round).
    a_principal = float(np.hypot(F11 - F22, 2.0 * F12) / tr) if tr > 0.0 \
        else float("nan")
    theta = float(0.5 * math.atan2(2.0 * F12, F11 - F22)) if tr > 0.0 \
        else float("nan")
    return {"n_samples": len(sel), "n_contacts": nc,
            "F_11": F11, "F_22": F22, "F_12": F12, "a": a,
            "a_principal": a_principal,
            "principal_axis_deg": math.degrees(theta)}


def fabric_window(snapshots: Sequence[Dict[str, Any]], radius: float,
                  *, min_strain: float = 0.20) -> Dict[str, Any]:
    """Steady-window fabric aggregate + strain-independence (drift) check.

    The steady window is ``[min_strain, strain_max]`` (the pre-peak branch is
    ignored, mirroring the critical-state detector's ``DEFAULT_MIN_STRAIN``).
    The window is split in half to form the drift measure required by the
    case's convergence axis ("steady-state fabric must be strain-independent").
    """
    strains = [float(s["strain"]) for s in snapshots]
    if not strains:
        return {"window": [float("nan"), float("nan")], "full": {},
                "first_half": {}, "second_half": {}, "drift": float("nan")}
    hi = max(strains)
    lo = float(min_strain)
    if hi <= lo:
        # not enough strain to reach the steady window: report it as empty
        return {"window": [lo, hi],
                "full": _window_fabric(snapshots, radius, lo, hi),
                "first_half": {}, "second_half": {}, "drift": float("nan")}
    mid = 0.5 * (lo + hi)
    full = _window_fabric(snapshots, radius, lo, hi)
    first = _window_fabric(snapshots, radius, lo, mid)
    second = _window_fabric(snapshots, radius, mid, hi)
    if np.isfinite(first.get("a", float("nan"))) and \
            np.isfinite(second.get("a", float("nan"))):
        drift = abs(first["a"] - second["a"]) / max(abs(full.get("a", 0.0)),
                                                   1e-12)
    else:
        drift = float("nan")
    return {"window": [lo, hi], "full": full, "first_half": first,
            "second_half": second, "drift": drift}


def run_biaxial_fabric_case(*, columns: int = 20, rows: int = 20,
                            radius: float = 0.75,
                            confining_stress: float = 100.0e3,
                            strain_rate: float = 0.05,
                            strain_target: float = 0.30,
                            consolidation_steps: int = 4000,
                            snapshot_strain: float = 0.01,
                            servo_gain: float = 3.0e-4,
                            servo_velocity_limit: float = 2.0,
                            wall_friction: float = 0.0,
                            friction_coefficient: float = 0.5,
                            seed: int = 20261210,
                            min_strain: float = 0.20,
                            lateral_control: str = "servo",
                            lattice_spacing_factor: float = 1.0) -> Dict[str, Any]:
    """Run one biaxial compression test and measure the critical-state fabric.

    Returns a JSON-serialisable dict with the fabric window aggregate, the
    per-snapshot fabric trace, the engine's stress path (downsampled) and the
    specimen/loading metadata.  The headline quantity is
    ``fabric_window["full"]["a"]`` -- the loading-frame (== principal-axis)
    deviatoric fabric anisotropy over the steady window.
    """
    from tensordem.biaxial_shear_band import run_biaxial_shear_band

    engine = run_biaxial_shear_band(
        confining_stress=float(confining_stress),
        columns=int(columns), rows=int(rows), radius=float(radius),
        strain_rate=float(strain_rate), strain_target=float(strain_target),
        consolidation_steps=int(consolidation_steps),
        snapshot_strain=float(snapshot_strain),
        servo_gain=float(servo_gain),
        servo_velocity_limit=float(servo_velocity_limit),
        wall_friction=float(wall_friction),
        lateral_control=lateral_control,
        lattice_spacing_factor=float(lattice_spacing_factor),
        material_overrides={
            "freeze_bond_fraction": 0.0,
            "friction_coefficient": float(friction_coefficient),
            "seed": int(seed),
        },
        record_snapshots=True,
    )
    snapshots = engine.get("snapshots") or []
    win = fabric_window(snapshots, float(radius), min_strain=float(min_strain))

    # per-snapshot fabric trace (for the figure + the strain-independence check)
    trace = []
    for s in snapshots:
        f = contact_fabric(s["positions"], float(radius))
        trace.append({"strain": float(s["strain"]), "F_11": f["F_11"],
                      "F_22": f["F_22"], "F_12": f["F_12"], "a": f["a"],
                      "n_contacts": f["n_contacts"],
                      "coordination": f["coordination"]})

    # downsampled stress path (for the critical-state cross-check)
    hist = engine.get("stress_path") or {}
    if hist and "axial_strain" in hist:
        n = len(hist["axial_strain"])
        keep = max(2, min(400, n))
        idx = np.unique(np.linspace(0, n - 1, keep).round().astype(int))
        stress_path = {k: [float(v[i]) for i in idx] for k, v in hist.items()}
    else:
        stress_path = {}

    return {
        "specimen": engine.get("specimen"),
        "loading": engine.get("loading"),
        "peak": engine.get("peak"),
        "stopping": engine.get("stopping"),
        "inertial_number": float(engine.get("loading", {}).get(
            "inertial_number", float("nan"))),
        "fabric_window": win,
        "fabric_trace": trace,
        "stress_path": stress_path,
        "n_snapshots": len(snapshots),
    }
