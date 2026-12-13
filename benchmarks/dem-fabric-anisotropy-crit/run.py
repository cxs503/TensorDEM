#!/usr/bin/env python3
"""DEM-FABRIC-ANISOTROPY-CRIT-3D -- 3-D extension of the critical-state
contact-fabric anisotropy benchmark (R&B 1989 band).

One-click reproducible benchmark (owner 2026-12-02 benchmark line, mission
m31845 / research_plan T2).  The 2-D biaxial benchmark (m31325/m31353) found
``a = 0.2250`` inside the Rothenburg-Bathurst band; this is the **3-D
extension**: a drained (CD) triaxial cell in which the contact-normal fabric
``F_ij = <n_i n_j>`` is measured over the critical-state window and the
deviatoric-norm anisotropy

    a = sqrt( 3/2 * F'_ij : F'_ij ),   F'_ij = F_ij - delta_ij / 3,

is graded against the same classic band ``a_c ~ 0.2-0.3`` (R&B 1989,
midpoint 0.25, rel_tol 0.2 -> acceptance band [0.20, 0.30]).

Decision
--------
Does the steady (critical-state) contact-normal fabric of a 3-D granular
assembly driven to large strain in drained triaxial compression carry the
Rothenburg-Bathurst level of deviatoric anisotropy, i.e. does ``a`` fall
inside the band ``[0.20, 0.30]``?

Method
------
The production drained-triaxial engine
(:func:`tensordem.triaxial_cd.run_cd_triaxial`) drives an **unbonded,
frictional** specimen (HCP lattice + jitter, periodic in ``x``/``y``, smooth
platens in ``z``) to a large axial strain under a constant lateral pressure
(the drained gate).  With ``record_positions=True`` every shear-phase sample
carries the full particle position array; the contact-normal fabric is then
measured *offline* over the critical-state window (the tail of the strain
history, matching the engine's ``critical_fraction``).  The strain-window
independence (the case's convergence axis) is checked by splitting the window
in half.

Usage
-----
    PYTHONPATH=src python benchmarks/dem-fabric-anisotropy-crit/run.py \
        --out benchmarks/dem-fabric-anisotropy-crit/3d_extension.json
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

from tensordem.triaxial_fabric import run_triaxial_fabric_case  # noqa: E402

MISSION_ID = 31845
ROUND = 3
REF_VALUE = 0.25          # Rothenburg & Bathurst 1989 midpoint of a_c ~ 0.2-0.3
REF_BAND = (0.20, 0.30)   # the classic band itself
REL_TOL = 0.2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=os.path.join(HERE, "case.json"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "3d_extension.json"))
    ap.add_argument("--fig", default=os.path.join(
        REPO, "artifacts", "dem-fabric-anisotropy-crit",
        "fabric_anisotropy_3d_vs_strain.png"))
    ap.add_argument("--smoke", action="store_true",
                    help="reduced smoke configuration (pipeline check only)")
    args = ap.parse_args()

    with open(args.case) as fh:
        spec = json.load(fh)
    p = dict(spec["params"])

    kwargs = dict(
        sigma3=float(p["sigma3"]),
        mu=float(p["mu"]),
        mu_rolling=float(p["mu_rolling"]),
        radius=float(p["radius"]),
        density=float(p["density"]),
        kn=float(p["kn"]),
        nx=int(p["nx"]), ny=int(p["ny"]), nz=int(p["nz"]),
        lattice_gap=float(p["lattice_gap"]),
        jitter=float(p["jitter"]),
        seed=int(p["seed"]),
        consolidate_steps=int(p["consolidate_steps"]),
        axial_strain_rate=float(p["axial_strain_rate"]),
        axial_strain_target=float(p["axial_strain_target"]),
        sample_every=int(p["sample_every"]),
        critical_fraction=float(p["critical_fraction"]),
        min_strain=float(p["min_strain"]),
    )
    if args.smoke:
        # reduced configuration: pipeline check only, NOT the benchmark point
        kwargs.update(nx=4, ny=4, nz=3, consolidate_steps=2500,
                      axial_strain_target=0.12, sample_every=50)

    t0 = time.time()
    res = run_triaxial_fabric_case(**kwargs)
    runtime = time.time() - t0

    win = res["fabric_window"]
    full = win["full"]
    a_got = full.get("a", float("nan"))
    a_diff = full.get("a_diff", float("nan"))
    rel_error = (abs(a_got - REF_VALUE) / abs(REF_VALUE)
                 if np.isfinite(a_got) else float("nan"))
    in_band = bool(np.isfinite(a_got) and REF_BAND[0] <= a_got <= REF_BAND[1])
    pass_tol = bool(np.isfinite(rel_error) and rel_error <= REL_TOL)
    drift = win.get("drift", float("nan"))

    # physics gates: quasi-static (low inertial number), a developed steady
    # window, a strain-independent fabric (drift), the drained gate, and a
    # frame-consistent measurement (norm a == eigenvalue-difference a_diff for
    # an axisymmetric state, i.e. F_xx ~ F_yy).
    I = res["loading"].get("inertial_number_I", float("nan"))
    n_win = int(full.get("n_samples", 0))
    F = np.asarray(full.get("F")) if full.get("F") is not None else None
    Fxx = float(F[0, 0]) if F is not None else float("nan")
    Fyy = float(F[1, 1]) if F is not None else float("nan")
    Fzz = float(F[2, 2]) if F is not None else float("nan")
    lateral_gap = (abs(Fxx - Fyy) / max(abs(Fzz), 1e-12)
                   if np.isfinite(Fxx) and np.isfinite(Fyy) and np.isfinite(Fzz)
                   else float("nan"))
    drained = res.get("drained_gate", {})
    gates = {
        "quasi_static": bool(np.isfinite(I) and I < 1.0e-3),
        "steady_window": bool(n_win >= 3),
        "strain_independent": bool(np.isfinite(drift) and drift <= 0.25),
        "drained_gate": bool(drained.get("pass", False)),
        "axisymmetric": bool(np.isfinite(lateral_gap) and lateral_gap <= 0.15),
        "finite": bool(np.isfinite(a_got)),
    }
    gates["all"] = bool(all(gates.values()))

    result = {
        "code": spec["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "apparatus": ("drained (CD) triaxial compression (unbonded, frictional, "
                      "periodic x/y + lateral barostat, smooth z platens); "
                      "z == major principal stress axis"),
        "smoke": bool(args.smoke),
        "runtime_s": runtime,
        "specimen": res.get("specimen"),
        "loading": res.get("loading"),
        "peak": res.get("peak"),
        "critical_state": res.get("critical_state"),
        "drained_gate": drained,
        "gates": gates,
        "fabric_window": win,
        "got": {"fabric_anisotropy_a_c_3d": a_got,
                "a_eigenvalue_difference": a_diff,
                "eigenvalues": full.get("eigenvalues"),
                "F_xx": Fxx, "F_yy": Fyy, "F_zz": Fzz,
                "F_xy": float(F[0, 1]) if F is not None else float("nan"),
                "F_xz": float(F[0, 2]) if F is not None else float("nan"),
                "F_yz": float(F[1, 2]) if F is not None else float("nan")},
        "ref": {"fabric_anisotropy_a_c_3d": REF_VALUE,
                "band": list(REF_BAND),
                "source": ("Rothenburg & Bathurst 1989 JMPS 37:63, "
                           "a_c ~ 0.2-0.3 (2-D); same band accepted for 3-D "
                           "triaxial critical states (Thornton 2000; "
                           "Guo & Zhao 2013)")},
        "rel_error": {"fabric_anisotropy_a_c_3d": rel_error},
        "tolerance": {"rel_tol": REL_TOL},
        "in_band": in_band,
        "pass_tolerance": pass_tol,
        "verdict": ("PASS" if (pass_tol and in_band and gates["all"])
                    else "FAIL"),
        "fabric_trace": res.get("fabric_trace"),
        "n_snapshots": res.get("n_snapshots"),
        "axial_strain_reached": res.get("axial_strain_reached"),
        "steps": res.get("steps"),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    # verdict.json: the machine-graded PASS/FAIL record (benchmark line)
    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": result["verdict"],
        "ref": {"fabric_anisotropy_a_c_3d": REF_VALUE,
                "band": list(REF_BAND),
                "source": result["ref"]["source"]},
        "got": {"fabric_anisotropy_a_c_3d": a_got,
                "a_eigenvalue_difference": a_diff},
        "rel_error": {"fabric_anisotropy_a_c_3d": rel_error},
        "tolerance": {"rel_tol": REL_TOL},
        "in_band": in_band,
        "gates": gates,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/dem-fabric-anisotropy-crit/run.py "
                      "--out benchmarks/dem-fabric-anisotropy-crit/"
                      "3d_extension.json"),
        "artifacts": [args.out,
                      "benchmarks/dem-fabric-anisotropy-crit/case.json",
                      "benchmarks/dem-fabric-anisotropy-crit/run.py",
                      "src/tensordem/triaxial_fabric.py",
                      "src/tensordem/triaxial_cd.py"],
    }
    verdict_path = os.path.join(os.path.dirname(args.out), "verdict.json")
    with open(verdict_path, "w") as fh:
        json.dump(verdict, fh, indent=2)
    print(f"[run] wrote {verdict_path}")
    print(f"[run] wrote {args.out}")
    print(f"[run] a_got={a_got:.4f} a_diff={a_diff:.4f} ref={REF_VALUE} "
          f"band={REF_BAND} rel_error={rel_error:.3f} drift={drift:.3f} "
          f"gates_all={gates['all']}")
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
                label="per-snapshot a (this work, 3-D)")
        if np.isfinite(a_got):
            ax.axhline(a_got, color="crimson", lw=1.6,
                       label=f"window mean a = {a_got:.3f}")
        if np.isfinite(lo):
            ax.axvspan(lo, hi, color="orange", alpha=0.10,
                       label="critical-state window")
        ax.set_xlabel("axial strain  eps_a")
        ax.set_ylabel("fabric anisotropy  a = sqrt(3/2 F':F')")
        ax.set_title("DEM-FABRIC-ANISOTROPY-CRIT-3D  (m31845 T2)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.fig), exist_ok=True)
        fig.savefig(args.fig)
        plt.close(fig)
        print(f"[run] wrote {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[run] figure skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
