#!/usr/bin/env python3
"""Figures for CASE-DEM-SHEAR-MUIDI-QUICK (m31708 r1).

Reads artifacts/CASE-DEM-SHEAR-MUIDI-QUICK/results.json (zero hand-copy) and
writes figures/mu_i_curve.png + figures/mu_time_series.png.
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
RES = os.path.join(ROOT, "artifacts", "CASE-DEM-SHEAR-MUIDI-QUICK",
                   "results.json")
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)


def jop(I, mu_s, mu_2, I_0):
    return mu_s + (mu_2 - mu_s) / (I_0 / I + 1.0)


def main():
    d = json.load(open(RES))
    pts = d["points"]
    cmps = {c["quantity"]: c for c in d["comparison"]}

    # ---- fig 1: mu vs I, measured points vs reference laws ----------------
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    Is = [10 ** x / 10.0 for x in range(-2, 13)]
    Is = [10 ** (x / 10.0) for x in range(-20, 21)]
    ax.loglog(Is, [jop(I, 0.32, 0.64, 0.277) for I in Is], "b-", lw=1.5,
              label="da Cruz 2005 (2-D disks): $\\mu_s$=0.32, $\\mu_2$=0.64, $I_0$=0.277")
    ax.loglog(Is, [jop(I, 0.38, 0.64, 0.297) for I in Is], "g--", lw=1.5,
              label="Forterre & Pouliquen 2008 (3-D beads): $\\mu_s$=0.38, $\\mu_2$=0.64, $I_0$=0.297")
    for p in pts:
        I = p.get("I_bulk_final") or p.get("I_imposed") or p["I_target"]
        mu = p["mu_bulk_used"]
        if mu is None:
            continue
        ax.plot([I], [mu], "ko", ms=9, mfc="none", mew=2)
        ax.annotate("I=%.3f\nmu=%.3f" % (I, mu), (I, mu),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)
    for q, c in cmps.items():
        ax.axhline(c["ref_value"], color="gray", ls=":", lw=0.8)
        ax.annotate("ref %s = %.3f" % (q, c["ref_value"]),
                    (0.08, c["ref_value"]), fontsize=8, color="dimgray")
    ax.set_xlabel("inertial number $I = d\\dot{\\gamma}\\sqrt{\\rho_p/p}$")
    ax.set_ylabel("bulk friction $\\mu = \\tau/p$ (slab virial, tail 25%)")
    ax.set_title("CASE-DEM-SHEAR-MUIDI-QUICK (m31708 r1): measured vs mu(I) law\n"
                 "2000 spheres, p=1e5 Pa, mu_contact=0.32, rough walls")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "mu_i_curve.png"), dpi=95)
    plt.close(fig)

    # ---- fig 2: mu time series per I point (steady-state convergence) -----
    fig, axes = plt.subplots(1, len(pts), figsize=(4.2 * len(pts), 3.4),
                             sharey=False)
    if len(pts) == 1:
        axes = [axes]
    for ax, p in zip(axes, pts):
        series = p.get("series") or []
        # series samples may carry bulk mu under several key names
        xs, ys = [], []
        for i, s in enumerate(series):
            if not isinstance(s, dict):
                continue
            for k in ("bulk_mu", "mu_full", "mu_bulk", "mu"):
                v = s.get(k)
                if v is not None and isinstance(v, (int, float)) and math.isfinite(v):
                    xs.append(i)
                    ys.append(float(v))
                    break
        if xs:
            ax.plot(xs, ys, "-", lw=0.8, color="tab:blue")
            n = len(xs)
            ax.axvline(0.75 * n, color="red", ls="--", lw=1,
                       label="tail-25% window start")
            ref = cmps.get("mu_at_I_%.1f" % p["I_target"]) or \
                min(cmps.values(), key=lambda c: abs(c["I_target"] - p["I_target"]))
            ax.axhline(ref["ref_value"], color="gray", ls=":", lw=1,
                       label="ref = %.3f" % ref["ref_value"])
        ax.set_title("I_target=%.1f  (n=%s, servo_valid=%s)"
                     % (p["I_target"], p.get("n_particles"), p.get("servo_valid")))
        ax.set_xlabel("sample index (shear phase)")
        ax.set_ylabel("bulk mu")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("steady-state convergence of bulk mu (tail-25% average used as 'got')")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "mu_time_series.png"), dpi=95)
    plt.close(fig)
    print("figures written to", FIGDIR)


if __name__ == "__main__":
    main()
