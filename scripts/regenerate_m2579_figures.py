#!/usr/bin/env python3
"""Regenerate the 3 figures for the m2579 DEM3D lattice-elastic-constants audit
from the archived JSON (zero hand-copy: all numbers come from
docs/dem3d-lattice-elastic/lattice_elastic_audit.json).

Usage:
    python scripts/regenerate_m2579_figures.py
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT_PATH = "docs/dem3d-lattice-elastic/lattice_elastic_audit.json"
OUT_DIR = "docs/dem3d-lattice-elastic"


def load_report():
    with open(REPORT_PATH) as f:
        return json.load(f)


def fig1_lattice_elastic_constants(report):
    """Affine constants vs solver + non-affine relaxation with specimen size."""
    analytic = report["analytic"]
    k_over_a = analytic["bond_stiffness_N_per_m"] / analytic["spacing_m"]
    names = ["C11", "C12", "C44"]
    analytic_ratio = [analytic[f"{name}_Pa"] / k_over_a for name in names]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=140)
    ax = axes[0]
    ax.bar(x - 0.2, analytic_ratio, width=0.4, label="analytic affine (Born sum)",
           color="#3b6ea5", edgecolor="black", linewidth=0.6)
    ax.bar(x + 0.2, [report["affine"]["measured"][f"{name}_Pa"] / k_over_a for name in names],
           width=0.4, label="solver affine patch", color="#e08b3c", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{name}\n({value:.3f} k/a)" for name, value in zip(names, analytic_ratio)])
    ax.set_ylabel("normalised elastic constant  C / (k/a)")
    ax.set_title("(a) Affine constants: analytic vs solver")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.02, 0.97, "max rel. error %.1e" % report["affine"]["max_relative_error"],
            transform=ax.transAxes, va="top", fontsize=8)

    ax = axes[1]
    relaxed = report["relaxed"]
    inv = [1.0 / row["edge_particles"] for row in relaxed["runs"]]
    ax.plot(inv, [row["young_modulus_relaxed_Pa"] / k_over_a for row in relaxed["runs"]],
            "o-", color="#c0392b", label="relaxed tension modulus")
    ax.plot(inv, [row["shear_stiffness_relaxed_Pa"] / k_over_a for row in relaxed["runs"]],
            "s-", color="#16a085", label="relaxed shear stiffness")
    ax.axhline(analytic["C11_Pa"] / k_over_a, color="#c0392b", ls=":", lw=1.2,
               label="C11 = %.3g k/a (laterally clamped affine)" % (analytic["C11_Pa"] / k_over_a))
    ax.axhline(analytic["young_100_Pa"] / k_over_a, color="#c0392b", ls="--", lw=1.2,
               label="E100 = %.3g k/a (traction-free limit)" % (analytic["young_100_Pa"] / k_over_a))
    ax.axhline(analytic["C44_Pa"] / k_over_a, color="#16a085", ls="--", lw=1.2,
               label="C44 = %.3g k/a (affine)" % (analytic["C44_Pa"] / k_over_a))
    ax.axhline(analytic["shear_modulus_isotropic_equivalent_Pa"] / k_over_a, color="#16a085", ls=":",
               lw=1.2, label="isotropic mu implied by E100, nu = %.3g k/a"
                             % (analytic["shear_modulus_isotropic_equivalent_Pa"] / k_over_a))
    ax.plot([0], [relaxed["extrapolated"]["young_modulus_Pa"]["intercept"] / k_over_a], "*",
            color="#c0392b", ms=13, label="1/n extrapolation")
    ax.plot([0], [relaxed["extrapolated"]["shear_stiffness_Pa"]["intercept"] / k_over_a], "*",
            color="#16a085", ms=13)
    ax.set_xlabel("1 / (specimen edge in particles)")
    ax.set_ylabel("normalised constant  C / (k/a)")
    ax.set_title("(b) Relaxation of the 26-neighbour lattice")
    ax.legend(fontsize=6, frameon=False, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig1_lattice_elastic_constants.png")
    fig.savefig(path)
    plt.close(fig)
    print("  -> fig1_lattice_elastic_constants.png")


def fig2_bond_direction_classes(report):
    """Bond classes and their contribution to C11."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=140)
    ax = axes[0]
    classes = report["bond_classes"]
    labels = [row["class"] for row in classes]
    counts = [row["count"] for row in classes]
    contributions = [row["C11_share"] for row in classes]
    x = np.arange(len(labels))
    ax.bar(x, counts, color="#5d6d7e", edgecolor="black", linewidth=0.6)
    for index, value in enumerate(counts):
        ax.text(index, value + 0.1, str(value), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("half-space offsets (x2 = bonds per particle)")
    ax.set_title("(a) Bond direction classes (13 pairs, Z = 26)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, contributions, color="#8e44ad", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("share of the C11 lattice sum")
    ax.set_title("(b) Which bond directions carry the axial stiffness")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig2_bond_direction_classes.png")
    fig.savefig(path)
    plt.close(fig)
    print("  -> fig2_bond_direction_classes.png")


def fig3_stiffness_calibration(report):
    """Calibration consequence: shear modulus after calibrating E, and k = E a / 2.7."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=140)
    calibration = report["calibration"]
    ax = axes[0]
    labels = ["isotropic target\n(E, nu=0.3)", "achieved with\nscalar k"]
    shear = [calibration["isotropic_shear_modulus_for_target_Pa"] / 1e9,
             calibration["achieved_shear_modulus_Pa"] / 1e9]
    ax.bar(labels, shear, color=["#7f8c8d", "#d35400"], edgecolor="black", linewidth=0.6)
    ax.set_ylabel("shear modulus [GPa]")
    ax.set_title("(a) Shear modulus after calibrating E")
    for index, value in enumerate(shear):
        ax.text(index, value * 1.01, "%.3f" % value, ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    # k = E_target * a / 2.7 = E_target * radius / 1.35  (closed form, section 5)
    radii = [0.01, 0.02, 0.025, 0.04, 0.05]
    stiffness = [9.0e9 * r / 1.35 / 1e8 for r in radii]
    ax.plot(radii, stiffness, "o-", color="#2c3e50")
    ax.set_xlabel("particle radius [m]")
    ax.set_ylabel("required k [1e8 N/m] for E = 9 GPa")
    ax.set_title("(b) Calibration rule  k = E a / 2.7")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig3_stiffness_calibration.png")
    fig.savefig(path)
    plt.close(fig)
    print("  -> fig3_stiffness_calibration.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    r = load_report()
    print(f"Loaded report: {r['case']} (acceptance pass={r['acceptance']['pass']})")
    fig1_lattice_elastic_constants(r)
    fig2_bond_direction_classes(r)
    fig3_stiffness_calibration(r)
    print("Done. 3 figures written to", OUT_DIR)


if __name__ == "__main__":
    main()
