#!/usr/bin/env python
"""m35007 — generate the full-curve comparison figure (numbers injected from
results.json, zero hand-copy)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "artifacts" / "DEM-PLANE-SHEAR-MUI-FULLCURVE"
sys.path.insert(0, str(REPO / "benchmarks" / "plane_shear_mu_i"))
from reference_archive import archived_law  # noqa: E402


def main() -> int:
    results = json.loads((ART / "results.json").read_text())
    j = results["judgment"]
    law = archived_law()
    curve = j["got"]["curve"]
    Is = [c["I_target"] for c in curve]
    I_bulk = [c["I_bulk_mean"] for c in curve]
    mu_wall = [c["mu_wall_mean"] for c in curve]
    phi_gap = [c["phi_gap_mean"] for c in curve]
    mu_bulk = [c["mu_bulk_mean"] for c in curve]

    I_law = np.linspace(0.0, 0.2, 100)
    mu_law = law.mu_min + law.b * I_law
    phi_law = law.nu_max - law.a * I_law

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(I_law, mu_law, "k--", lw=1.5, label="da Cruz 2005: mu=0.22+1.00 I")
    ax1.plot(Is, mu_wall, "o-", color="C0", ms=6, label="mu_wall (mean, seeds 0-2)")
    ax1.plot(Is, mu_bulk, "s-", color="C1", ms=5, label="mu_bulk (virial, check)")
    ax1.set_xlabel("I (inertial number)")
    ax1.set_ylabel("mu")
    ax1.set_title("Bulk friction mu(I)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(I_law, phi_law, "k--", lw=1.5, label="da Cruz 2005: phi=0.81-0.30 I")
    ax2.plot(Is, phi_gap, "o-", color="C2", ms=6, label="phi_gap (mean, seeds 0-2)")
    ax2.set_xlabel("I (inertial number)")
    ax2.set_ylabel("phi (area fraction)")
    ax2.set_title("Packing fraction phi(I)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle(f"DEM-PLANE-SHEAR-MUI-FULLCURVE — verdict {j['verdict']} "
                 f"(m35007)", fontsize=11)
    fig.tight_layout()
    out = ART / "fullcurve.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
