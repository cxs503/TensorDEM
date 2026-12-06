"""Diagnostic probe: headline point with full diagnostics; dump tau/sigma history.

Run from the repo root:  PYTHONPATH=src python3 probe_history.py
"""
import json, os, sys, time
from tensordem.shear_cell import ShearCellCase, prepare_bed, simulate_shear_cell

GEOM = dict(box_width=0.080, box_depth=0.064, fill_height=0.080)

case = ShearCellCase(mu=0.5, mu_rolling=0.05, seed=6107, consol_time=0.04,
                     shear_strain_target=0.40, normal_stress=4000.0,
                     stationarity_tol=0.15, diagnostics=True, **GEOM)
t0 = time.time()
bed = prepare_bed(case)
print("bed prep %.1f s  n=%d pf=%.4f top=%.4f steps=%d" % (
    time.time() - t0, bed["n_particles"], bed["packing_fraction"], bed["bed_top"], bed["steps"]))
t0 = time.time()
out = simulate_shear_cell(case, bed=bed)
print("shear %.1f s" % (time.time() - t0))
print("mu_macro=%.5f sigma=%.2f tau=%.2f drift=%.4f valid=%s reason=%s" % (
    out["mu_macro"], out["normal_stress_measured"], out["shear_stress"],
    out["shear_stress_drift_rel"], out["valid"], out["invalid_reason"]))
json.dump({"tau": out["shear_stress_history"], "sigma": out["normal_stress_history"],
           "floor": out["floor_shear_history"], "disp": out["shear_strain_history"],
           "bed_top": out["bed_top_history"], "platen_z": out["platen_z_history"]},
          open("probe_hist.json", "w"))
print("n_samples", len(out["shear_stress_history"]))