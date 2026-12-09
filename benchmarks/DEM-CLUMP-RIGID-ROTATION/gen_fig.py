#!/usr/bin/env python3
"""Generate the benchmark figure from results.json (zero hand-typed numbers).

Panels
------
A: omega_z(t) measured (finest dt) vs the analytic line alpha*t, plus the
   pointwise relative deviation.
B: measured alpha vs dt (log scale) -- flat at machine precision; the spec
   reference 3.41 rad/s^2 is marked.

Usage:
    PYTHONPATH=src python benchmarks/DEM-CLUMP-RIGID-ROTATION/gen_fig.py \
        --results artifacts/DEM-CLUMP-RIGID-ROTATION/results.json \
        --out artifacts/DEM-CLUMP-RIGID-ROTATION/fig_omega_alpha.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(
        REPO / "artifacts" / "DEM-CLUMP-RIGID-ROTATION" / "results.json"))
    ap.add_argument("--out", default=str(
        REPO / "artifacts" / "DEM-CLUMP-RIGID-ROTATION" / "fig_omega_alpha.png"))
    args = ap.parse_args()

    r = json.loads(Path(args.results).read_text())
    alpha = r["alpha"]["measured_rad_s2"]
    alpha_ref = r["alpha"]["ref_rad_s2"]
    sweep = r["dt_sweep"]
    primary = sweep[-1]

    # re-run the finest case to get the full omega(t) history for panel A
    from tensordem.clump import Clump, SphereMember
    from tensordem.clump_dynamics import ClumpBody
    from tensordem.clump_inertia import union_mass_properties
    from run import TorqueClumpBody  # same directory

    p = r["params"]
    R = p["sphere_radius_m"]
    rho = p["sphere_density_kg_m3"]
    tau = np.asarray(p["torque_Nm"])
    duration = p["duration_s"]
    centers = [(-R, 0.0, 0.0), (R, 0.0, 0.0)]
    analytic = union_mass_properties(centers, [R, R], rho)
    clump = Clump([SphereMember(c, R) for c in centers], density=rho,
                  inertia_model="union")
    body = TorqueClumpBody(clump, gravity=(0.0, 0.0, 0.0),
                           external_torque=tau)
    body.inertia_body = np.asarray(analytic["inertia"])
    body.inverse_inertia_body = np.linalg.inv(body.inertia_body)
    hist = body.run(int(round(duration / primary["dt"])), primary["dt"])
    t = hist["time"]
    omega_z = hist["omega_body"][:, 2]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axA.plot(t, alpha * t, "k--", lw=1.2, label="analytic  $\\omega = \\alpha t$")
    axA.plot(t, omega_z, "o-", ms=2.5, lw=1.0, color="tab:blue",
             label=f"measured (dt = {primary['dt']:.0e} s)")
    axA.set_xlabel("t [s]")
    axA.set_ylabel("$\\omega_z$ [rad/s]")
    axA.set_title("A: angular velocity vs time (constant torque about z)")
    axA.legend(fontsize=8)
    axA2 = axA.twinx()
    dev = np.abs(omega_z - alpha * t) / np.maximum(alpha * t, 1e-300)
    axA2.semilogy(t[1:], dev[1:], ":", color="tab:red", lw=1.0)
    axA2.set_ylabel("rel. deviation [-]", color="tab:red")
    axA2.tick_params(axis="y", labelcolor="tab:red")

    dts = [e["dt"] for e in sweep]
    alphas = [e["alpha_fit"] for e in sweep]
    axB.semilogx(dts, alphas, "s-", color="tab:blue",
                 label="measured $\\alpha$ (slope of $\\omega_z(t)$)")
    axB.axhline(alpha_ref, color="k", ls="--", lw=1.0,
                label=f"spec ref {alpha_ref}")
    axB.axhline(alpha, color="tab:green", ls=":", lw=1.0,
                label=f"closed form {alpha:.6f}")
    axB.set_xlabel("dt [s]")
    axB.set_ylabel("$\\alpha$ [rad/s$^2$]")
    axB.set_title("B: $\\alpha$ vs dt (flat at machine precision)")
    axB.set_ylim(3.409, 3.412)
    axB.legend(fontsize=8)

    fig.suptitle(
        "DEM-CLUMP-RIGID-ROTATION: rigid 2-sphere dumbbell, "
        f"$\\tau = {tau[2]:.0e}$ N.m, $\\alpha = \\tau/I = {alpha:.6f}$ rad/s$^2$"
        " (ref 3.41, rel. err "
        f"{r['alpha']['rel_error_vs_ref'] * 100:.3f}%)",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
