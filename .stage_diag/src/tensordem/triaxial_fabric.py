"""Critical-state contact-fabric anisotropy in a 3-D drained triaxial cell.

Measured object
---------------
The contact-normal fabric tensor

    F_ij = <n_i n_j>,   n = unit contact normal,

of a 3-D granular assembly driven by a drained (CD) triaxial compression test
to the critical state.  The deviatoric fabric anisotropy is the *norm* of the
deviatoric part of ``F``,

    a = sqrt( 3/2 * F'_ij : F'_ij ),   F'_ij = F_ij - delta_ij / 3,

which is the standard 3-D generalisation of the 2-D Rothenburg-Bathurst
quantity ``a = (F_11 - F_22)/(F_11 + F_22)`` (for an axisymmetric state with
``F_1 = F_axial``, ``F_2 = F_3 = F_lat`` the two definitions coincide:
``a = F_1 - F_3``).  The eigenvalue difference ``a_diff = F_1 - F_3`` is
reported as a frame-invariant cross-check.

Reference
---------
Rothenburg & Bathurst (1989, *J. Mech. Phys. Solids* **37**, 63-81) found a
critical-state fabric anisotropy ``a_c ~ 0.2-0.3`` for 2-D granular
assemblies; the same band is the accepted level for 3-D triaxial critical
states in the DEM literature (e.g. Thornton 2000; Guo & Zhao 2013).  The
benchmark grades the 3-D ``a`` against that band (midpoint 0.25, rel_tol 0.2).

Apparatus
---------
The production drained-triaxial engine
(:func:`tensordem.triaxial_cd.run_cd_triaxial`) drives an **unbonded,
frictional** specimen (HCP lattice + jitter, periodic in ``x`` and ``y``,
smooth platens in ``z``) to a large axial strain under a constant lateral
pressure (the drained gate).  With ``record_positions=True`` every shear-phase
sample carries the full particle position array; the contact-normal fabric is
then measured *offline* over the critical-state window (the tail of the strain
history, matching the engine's ``critical_fraction``).  The module adds a
measurement, not a second contact model.

Units are SI (stresses in Pa, radius in m); the anisotropy ``a`` is
dimensionless and unit-independent.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

__all__ = [
    "contact_fabric_3d",
    "fabric_window_3d",
    "run_triaxial_fabric_case",
]

_FAR = 1.0e9          # z is not periodic: cKDTree boxsize sentinel


def contact_fabric_3d(positions: np.ndarray, radius: float,
                      width: float, depth: float,
                      *, skin: float = 0.05, tol: float = 1e-9) -> Dict[str, Any]:
    """Contact-normal fabric ``F_ij = <n_i n_j>`` of a monodisperse 3-D config.

    ``positions`` is an ``(N, 3)`` array in the **loading frame**: ``z`` is the
    axial (major principal stress) direction, ``x``/``y`` the lateral
    (confining) directions.  The cell is periodic in ``x`` and ``y`` (the
    drained barostat cell); ``z`` is bounded by the platens and is *not*
    periodic, so the contact set is every particle pair with minimum-image
    centre distance below ``2*radius + tol`` (the touching/overlapping
    network).  ``skin`` only widens the neighbour search.

    Returns the full ``F`` tensor (``F_xx``, ``F_yy``, ``F_zz``, ``F_xy``,
    ``F_xz``, ``F_yz``), its eigenvalues ``(F_1 >= F_2 >= F_3)``, the
    deviatoric-norm anisotropy ``a``, the eigenvalue-difference anisotropy
    ``a_diff``, the coordination number and the contact count.  At the
    triaxial critical state ``F_zz > F_xx ~ F_yy`` so ``a > 0``.
    """
    from scipy.spatial import cKDTree

    pos = np.asarray(positions, dtype=float)
    n = int(pos.shape[0])
    if n < 2 or radius <= 0.0 or width <= 0.0 or depth <= 0.0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F": np.full((3, 3), float("nan")),
                "eigenvalues": [float("nan")] * 3,
                "a": float("nan"), "a_diff": float("nan")}
    tree = cKDTree(pos, boxsize=(width, depth, _FAR))
    pairs = tree.query_pairs(2.0 * radius + skin, output_type="ndarray")
    if pairs.size == 0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F": np.full((3, 3), float("nan")),
                "eigenvalues": [float("nan")] * 3,
                "a": float("nan"), "a_diff": float("nan")}
    i, j = pairs[:, 0], pairs[:, 1]
    d = pos[j] - pos[i]
    # minimum-image in the periodic x/y directions
    d[:, 0] -= np.round(d[:, 0] / width) * width
    d[:, 1] -= np.round(d[:, 1] / depth) * depth
    dist = np.linalg.norm(d, axis=1)
    touch = (dist < 2.0 * radius + tol) & (dist > 1e-12)
    nc = int(np.count_nonzero(touch))
    if nc == 0:
        return {"n_contacts": 0, "coordination": float("nan"),
                "F": np.full((3, 3), float("nan")),
                "eigenvalues": [float("nan")] * 3,
                "a": float("nan"), "a_diff": float("nan")}
    d = d[touch]
    dist = dist[touch]
    nvec = d / dist[:, None]
    F = np.einsum("ki,kj->ij", nvec, nvec) / nc
    eig = np.linalg.eigvalsh(F)          # ascending
    F1, F2, F3 = float(eig[2]), float(eig[1]), float(eig[0])
    Fdev = F - np.eye(3) / 3.0
    a = float(math.sqrt(1.5 * float(np.einsum("ij,ij->", Fdev, Fdev))))
    a_diff = float(F1 - F3)
    return {"n_contacts": nc, "coordination": 2.0 * nc / n,
            "F": F, "eigenvalues": [F1, F2, F3],
            "a": a, "a_diff": a_diff}


def _window_fabric_3d(samples: Sequence[Dict[str, Any]], radius: float,
                      width: float, depth: float,
                      lo: float, hi: float) -> Dict[str, Any]:
    """Mean fabric tensor + anisotropy over samples with strain in [lo, hi]."""
    sel = [s for s in samples if lo <= float(s["strain_axial"]) <= hi
           and "positions" in s]
    if not sel:
        return {"n_samples": 0, "n_contacts": 0,
                "F": np.full((3, 3), float("nan")),
                "eigenvalues": [float("nan")] * 3,
                "a": float("nan"), "a_diff": float("nan")}
    Fs = [contact_fabric_3d(s["positions"], radius,
                            float(s.get("cell_width", width)),
                            float(s.get("cell_depth", depth)))["F"]
          for s in sel]
    # assemble the mean tensor component-wise
    F = np.zeros((3, 3))
    for f in Fs:
        F += f
    F /= len(Fs)
    nc = int(np.mean([contact_fabric_3d(s["positions"], radius,
                                        float(s.get("cell_width", width)),
                                        float(s.get("cell_depth", depth)))
                      ["n_contacts"] for s in sel]))
    eig = np.linalg.eigvalsh(F)
    F1, F2, F3 = float(eig[2]), float(eig[1]), float(eig[0])
    Fdev = F - np.eye(3) / 3.0
    a = float(math.sqrt(1.5 * float(np.einsum("ij,ij->", Fdev, Fdev))))
    a_diff = float(F1 - F3)
    return {"n_samples": len(sel), "n_contacts": nc,
            "F": F.tolist(), "eigenvalues": [F1, F2, F3],
            "a": a, "a_diff": a_diff}


def fabric_window_3d(samples: Sequence[Dict[str, Any]], radius: float,
                     width: float, depth: float,
                     *, critical_fraction: float = 0.2,
                     min_strain: float = 0.05) -> Dict[str, Any]:
    """Critical-state-window fabric aggregate + strain-independence (drift).

    The critical-state window is the last ``critical_fraction`` of the shear
    samples (matching the engine's own critical-state detector); the pre-peak
    branch is excluded by ``min_strain``.  The window is split in half to form
    the drift measure required by the case's convergence axis ("steady-state
    fabric must be strain-independent").
    """
    strains = [float(s["strain_axial"]) for s in samples
               if "positions" in s]
    if not strains:
        return {"window": [float("nan"), float("nan")], "full": {},
                "first_half": {}, "second_half": {}, "drift": float("nan")}
    hi = max(strains)
    lo = float(min_strain)
    if hi <= lo:
        return {"window": [lo, hi],
                "full": _window_fabric_3d(samples, radius, width, depth, lo, hi),
                "first_half": {}, "second_half": {}, "drift": float("nan")}
    # critical-state window = the tail of the strain history
    n_tail = max(1, int(round(critical_fraction * len(strains))))
    tail_lo = float(sorted(strains)[-n_tail])
    full = _window_fabric_3d(samples, radius, width, depth, tail_lo, hi)
    mid = 0.5 * (tail_lo + hi)
    first = _window_fabric_3d(samples, radius, width, depth, tail_lo, mid)
    second = _window_fabric_3d(samples, radius, width, depth, mid, hi)
    if np.isfinite(first.get("a", float("nan"))) and \
            np.isfinite(second.get("a", float("nan"))):
        drift = abs(first["a"] - second["a"]) / max(abs(full.get("a", 0.0)),
                                                    1e-12)
    else:
        drift = float("nan")
    return {"window": [tail_lo, hi], "full": full, "first_half": first,
            "second_half": second, "drift": drift}


def run_triaxial_fabric_case(*, sigma3: float = 1.0e5, mu: float = 0.50,
                             mu_rolling: float = 0.25, radius: float = 5.0e-3,
                             density: float = 2650.0, kn: float = 1.0e6,
                             nx: int = 8, ny: int = 8, nz: int = 6,
                             lattice_gap: float = 0.15, jitter: float = 0.30,
                             seed: int = 15235,
                             consolidate_steps: int = 40000,
                             axial_strain_rate: float = 0.5,
                             axial_strain_target: float = 0.25,
                             sample_every: int = 100,
                             critical_fraction: float = 0.2,
                             min_strain: float = 0.05,
                             dt: float | None = None) -> Dict[str, Any]:
    """Run one drained triaxial test and measure the critical-state fabric.

    Returns a JSON-serialisable dict with the fabric window aggregate, the
    per-snapshot fabric trace, the engine's stress path (downsampled) and the
    specimen/loading metadata.  The headline quantity is
    ``fabric_window["full"]["a"]`` -- the deviatoric-norm contact-fabric
    anisotropy over the critical-state window.
    """
    from tensordem.triaxial_cd import CDTriaxialCase, run_cd_triaxial

    case = CDTriaxialCase(
        sigma3=float(sigma3), mu=float(mu), mu_rolling=float(mu_rolling),
        radius=float(radius), density=float(density), kn=float(kn),
        nx=int(nx), ny=int(ny), nz=int(nz),
        lattice_gap=float(lattice_gap), jitter=float(jitter), seed=int(seed),
        consolidate_steps=int(consolidate_steps),
        axial_strain_rate=float(axial_strain_rate),
        axial_strain_target=float(axial_strain_target),
        sample_every=int(sample_every),
        critical_fraction=float(critical_fraction),
        record_positions=True,
        dt=dt,
    )
    res = run_cd_triaxial(case)
    samples = res.get("samples") or []
    width = float(res["initial"]["width_m"])
    depth = float(res["initial"]["depth_m"])
    win = fabric_window_3d(samples, float(radius), width, depth,
                           critical_fraction=float(critical_fraction),
                           min_strain=float(min_strain))

    # per-snapshot fabric trace (for the figure + the strain-independence check)
    trace = []
    for s in samples:
        if "positions" not in s:
            continue
        f = contact_fabric_3d(s["positions"], float(radius),
                              float(s.get("cell_width", width)),
                              float(s.get("cell_depth", depth)))
        trace.append({"strain": float(s["strain_axial"]),
                      "F_xx": float(f["F"][0, 0]), "F_yy": float(f["F"][1, 1]),
                      "F_zz": float(f["F"][2, 2]),
                      "F_xy": float(f["F"][0, 1]), "F_xz": float(f["F"][0, 2]),
                      "F_yz": float(f["F"][1, 2]),
                      "a": f["a"], "a_diff": f["a_diff"],
                      "n_contacts": f["n_contacts"],
                      "coordination": f["coordination"]})

    return {
        "specimen": {"n_particles": int(res["n_particles"]),
                     "nx": int(nx), "ny": int(ny), "nz": int(nz),
                     "radius_m": float(radius),
                     "solid_fraction_initial": res["initial"]["solid_fraction"]},
        "loading": {"sigma3_Pa": float(sigma3), "mu": float(mu),
                    "mu_rolling": float(mu_rolling),
                    "axial_strain_rate_per_s": float(axial_strain_rate),
                    "inertial_number_I": res["quasi_static"]["inertial_number_I"]},
        "peak": res["peak"],
        "critical_state": res["critical_state"],
        "drained_gate": res["drained_gate"],
        "fabric_window": win,
        "fabric_trace": trace,
        "n_snapshots": len(trace),
        "axial_strain_reached": float(res["axial_strain_reached"]),
        "steps": int(res["steps"]),
    }
