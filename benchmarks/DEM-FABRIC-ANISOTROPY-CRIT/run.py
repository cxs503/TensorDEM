#!/usr/bin/env python3
"""DEM-FABRIC-ANISOTROPY-CRIT  --  critical-state contact-fabric anisotropy.

One-click reproducible benchmark (owner 2026-12-02 benchmark line, mission
m31291 round 1 = plane-shear apparatus; **round 2 (m31325) = biaxial
apparatus**, the fix for the round-1 frame mismatch).

Decision
--------
Does the steady (critical-state) contact-normal fabric of a 2-D granular
assembly driven to large strain carry the Rothenburg-Bathurst level of
deviatoric anisotropy

    a = (F_11 - F_22) / (F_11 + F_22),   F_ij = <n_i n_j>,

i.e. does ``a`` fall inside the classic 2-D band ``a_c ~ 0.2-0.3``
(Rothenburg & Bathurst 1989, JMPS 37:63; reference midpoint 0.25,
rel_tol 0.2 -> acceptance band [0.20, 0.30])?

Why the apparatus changed (round 1 -> round 2)
----------------------------------------------
Round 1 drove a homogeneous Lees-Edwards *plane shear* and measured ``a`` in
the shear (laboratory) axes.  In the steady state of plane shear the fabric
principal axes rotate ~45 deg away from the shear axes, so the shear-axis
anisotropy cancels to ~0 by construction (round-1 got ``a = -0.0128``) and
even the frame-invariant principal-axis anisotropy (0.16) sat below the
biaxial band.  The reference is a *biaxial-compression* result, so round 2
switches to the biaxial option of the case statement: a plane-strain biaxial
compression cell in which the loading axes coincide with the principal stress
axes, so the loading-frame ``a`` *is* the frame-invariant principal-axis
anisotropy that R&B report.  See ``src/tensordem/biaxial_fabric.py``.

Method
------
The production biaxial engine
(:func:`tensordem.biaxial_shear_band.run_biaxial_shear_band`) drives an
**unbonded, frictional** specimen (``freeze_bond_fraction = 0``) with
**frictionless lateral servo walls** (``wall_friction = 0``) to a large axial
strain.  Particle positions are recorded at every strain snapshot; the
contact-normal fabric is then measured *offline* over the steady
(critical-state) window ``[min_strain, strain_max]``.  The strain-window
independence (the case's convergence axis) is checked by splitting the window
in half.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/run.py \
        --out artifacts/DEM-FABRIC-ANISOTROPY-CRIT/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensordem.biaxial_fabric import run_biaxial_fabric_case  # noqa: E402

MISSION_ID = 31353
ROUND = 2
REF_VALUE = 0.25          # Rothenburg & Bathurst 1989 midpoint of a_c ~ 0.2-0.3
REF_BAND = (0.20, 0.30)   # the classic 2-D band itself
REL_TOL = 0.2


def _columns_rows(n_particles: int) -> tuple[int, int]:
    """Split ``n_particles`` into a (columns, rows) lattice, rows >= columns."""
    cols = int(round(math.sqrt(n_particles)))
    rows = int(round(n_particles / cols))
    return cols, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(HERE, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        REPO, "artifacts", "DEM-FABRIC-ANISOTROPY-CRIT", "results.json"))
    ap.add_argument("--fig", default=os.path.join(
        REPO, "artifacts", "DEM-FABRIC-ANISOTROPY-CRIT",
        "fabric_anisotropy_vs_strain.png"))
    ap.add_argument("--smoke", action="store_true",
                    help="reduced smoke configuration (pipeline check only)")
    args = ap.parse_args()

    with open(args.case) as fh:
        spec = json.load(fh)
    p = dict(spec["params"])

    n_particles = int(p["n_particles"])
    cols, rows = _columns_rows(n_particles)
    kwargs = dict(
        columns=cols, rows=rows,
        radius=float(p["radius"]),
        confining_stress=float(p["confining_stress"]),
        strain_rate=float(p["strain_rate"]),
        strain_target=float(p["strain_target"]),
        consolidation_steps=int(p["consolidation_steps"]),
        snapshot_strain=float(p["snapshot_strain"]),
        servo_gain=float(p["servo_gain"]),
        servo_velocity_limit=float(p["servo_velocity_limit"]),
        wall_friction=float(p["wall_friction"]),
        friction_coefficient=float(p["mu"]),
        seed=int(p["seed"]),
        min_strain=float(p["min_strain"]),
        lateral_control=str(p.get("lateral_control", "isochoric")),
        lattice_spacing_factor=float(p.get("lattice_spacing_factor", 1.0)),
    )
    if args.smoke:
        # reduced configuration: pipeline check only, NOT the benchmark point
        kwargs.update(columns=12, rows=12, strain_target=0.15,
                      consolidation_steps=800, snapshot_strain=0.02)

    t0 = time.time()
    res = run_biaxial_fabric_case(**kwargs)
    runtime = time.time() - t0

    win = res["fabric_window"]
    full = win["full"]
    a_got = full.get("a", float("nan"))
    rel_error = (abs(a_got - REF_VALUE) / abs(REF_VALUE)
                 if np.isfinite(a_got) else float("nan"))
    in_band = bool(np.isfinite(a_got) and REF_BAND[0] <= a_got <= REF_BAND[1])
    pass_tol = bool(np.isfinite(rel_error) and rel_error <= REL_TOL)
    drift = win.get("drift", float("nan"))

    # physics gates: quasi-static (low inertial number), a developed steady
    # window, a strain-independent fabric (drift), and a frame-consistent
    # measurement (loading-frame a == principal-axis a, i.e. small F_12).
    I = res.get("inertial_number", float("nan"))
    n_win = int(full.get("n_samples", 0))
    a_prin = full.get("a_principal", float("nan"))
    frame_gap = (abs(a_got - a_prin) / max(abs(a_prin), 1e-12)
                 if np.isfinite(a_got) and np.isfinite(a_prin)
                 else float("nan"))
    gates = {
        "quasi_static": bool(np.isfinite(I) and I < 0.1),
        "steady_window": bool(n_win >= 3),
        "strain_independent": bool(np.isfinite(drift) and drift <= 0.25),
        "frame_consistent": bool(np.isfinite(frame_gap) and frame_gap <= 0.15),
        "finite": bool(np.isfinite(a_got)),
    }
    gates["all"] = bool(all(gates.values()))

    result = {
        "code": spec["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "apparatus": "plane-strain biaxial compression (unbonded, frictional, "
                     "frictionless servo walls); loading axes == principal axes",
        "smoke": bool(args.smoke),
        "runtime_s": runtime,
        "specimen": res.get("specimen"),
        "loading": res.get("loading"),
        "peak": res.get("peak"),
        "inertial_number": I,
        "gates": gates,
        "fabric_window": win,
        "got": {"fabric_anisotropy_a_c": a_got,
                "a_principal_axis": a_prin,
                "principal_axis_rotation_deg": full.get("principal_axis_deg"),
                "F_11": full.get("F_11"), "F_22": full.get("F_22"),
                "F_12": full.get("F_12")},
        "ref": {"fabric_anisotropy_a_c": REF_VALUE,
                "band": list(REF_BAND),
                "source": ("Rothenburg & Bathurst 1989 JMPS 37:63, "
                           "a_c ~ 0.2-0.3 for 2-D granular assemblies")},
        "rel_error": {"fabric_anisotropy_a_c": rel_error},
        "tolerance": {"rel_tol": REL_TOL},
        "in_band": in_band,
        "pass_tolerance": pass_tol,
        "verdict": ("PASS" if (pass_tol and in_band and gates["all"])
                    else "FAIL"),
        "fabric_trace": res.get("fabric_trace"),
        "stress_path": res.get("stress_path"),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"[run] wrote {args.out}")
    print(f"[run] a_got={a_got:.4f} ref={REF_VALUE} band={REF_BAND} "
          f"rel_error={rel_error:.3f} drift={drift:.3f} gates_all={gates['all']}")
    print(f"[run] verdict={result['verdict']}")

    # figure: per-snapshot anisotropy vs axial strain + reference band
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        trace = res.get("fabric_trace") or []
        strains = [t["strain"] for t in trace if np.isfinite(t.get("a", np.nan))]
        adevs = [t["a"] for t in trace if np.isfinite(t.get("a", np.nan))]
        lo, hi = win.get("window", [float("nan"), float("nan")])
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
        ax.axhspan(REF_BAND[0], REF_BAND[1], color="seagreen", alpha=0.18,
                   label="R&B 1989 band 0.2-0.3")
        ax.axhline(REF_VALUE, color="seagreen", lw=1.0, ls="--")
        ax.plot(strains, adevs, "o", ms=3.5, color="navy", alpha=0.7,
                label="per-snapshot a (this work)")
        if np.isfinite(a_got):
            ax.axhline(a_got, color="crimson", lw=1.6,
                       label=f"window mean a = {a_got:.3f}")
        if np.isfinite(lo):
            ax.axvspan(lo, hi, color="orange", alpha=0.10,
                       label="steady window")
        ax.set_xlabel("axial strain  eps_a")
        ax.set_ylabel("fabric anisotropy  a = (F11-F22)/(F11+F22)")
        ax.set_title("DEM-FABRIC-ANISOTROPY-CRIT  (m31353 R2, biaxial)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.fig)
        plt.close(fig)
        print(f"[run] wrote {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[run] figure skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
