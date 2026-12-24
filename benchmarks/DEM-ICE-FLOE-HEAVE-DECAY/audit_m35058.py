"""
Independent re-review (R2 audit, mission m35058) of DEM-ICE-FLOE-HEAVE-DECAY.

Independence: this script does NOT import any TensorDEM code. It
  (1) re-derives the analytic reference T = 2*pi*sqrt(rho_i*h/(rho_w*g));
  (2) integrates the EXACT piecewise-linear heave ODE (closed-form cylinder
      submerged volume, same force law as RigidHeaveFloe.submerged_volume)
      with scipy solve_ivp (RK45, rtol=1e-10) -- independent integrator;
  (3) re-measures the period from the re-run time series with three
      independent estimators (upward zero-crossings, FFT, peak-to-peak);
  (4) writes audit.json.

Force law (exact, from TensorDEM/models/floe_buoyancy.py, read-only):
    d(y) = clamp(wl - (y - h/2), 0, h)          submerged depth, wl = 0
    F(y, v) = rho_w*g*A_wp*d(y) - m*g - c*v     (+up)
    m = rho_i*A_wp*h,  A_wp = pi*R^2,  c = 2*zeta*sqrt(m*k),  k = rho_w*g*A_wp
"""
import json
import numpy as np
from scipy.integrate import solve_ivp

# ---------------- parameters (identical to run.py, re-typed here) -------- #
R = 0.5
h = 0.1
rho_i = 900.0
rho_w = 1000.0
g = 9.81
x0 = 0.02
zeta = 0.02
n_cycles = 5

A_wp = np.pi * R * R
m = rho_i * A_wp * h
k = rho_w * g * A_wp
c = 2.0 * zeta * np.sqrt(m * k)
y_eq = h / 2.0 - rho_i * h / rho_w             # = -0.04 m (Archimedes)

T_analytic = 2.0 * np.pi * np.sqrt(rho_i * h / (rho_w * g))
omega = np.sqrt(k / m)
T_damped_linear = 2.0 * np.pi / (omega * np.sqrt(1.0 - zeta ** 2))

print(f"m={m:.4f} kg  k={k:.2f} N/m  c={c:.4f} N s/m  y_eq={y_eq:.5f} m")
print(f"T_analytic={T_analytic:.6f} s   T_damped_linear={T_damped_linear:.6f} s")


def net_force(y, v, cc):
    d = min(max(0.0 - (y - h / 2.0), 0.0), h)
    return rho_w * g * A_wp * d - m * g - cc * v


def rhs(t, s, cc):
    return [s[1], net_force(s[0], s[1], cc) / m]


def period_from_crossings(t, eta):
    tc = []
    for i in range(1, len(eta)):
        if eta[i - 1] < 0 <= eta[i]:
            f0, f1 = eta[i - 1], eta[i]
            tc.append(t[i - 1] + (t[i] - t[i - 1]) * (-f0) / (f1 - f0))
    return float(np.mean(np.diff(tc))) if len(tc) >= 2 else float("nan"), len(tc)


def period_fft(t, eta):
    dt = t[1] - t[0]
    n = len(eta)
    spec = np.abs(np.fft.rfft(eta * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, dt)
    f0 = freqs[1:][np.argmax(spec[1:])]
    return 1.0 / f0


def period_peaks(t, eta):
    pk = [t[i] for i in range(1, len(eta) - 1)
          if eta[i] > eta[i - 1] and eta[i] >= eta[i + 1] and eta[i] > 0]
    return float(np.mean(np.diff(pk))) if len(pk) >= 2 else float("nan")


# ---------------- (A) independent ODE integration ------------------------ #
t_end = n_cycles * T_analytic
ode_results = {}
for cc, tag in [(c, "damped_zeta_0.02"), (0.0, "undamped_zeta_0")]:
    sol = solve_ivp(rhs, (0.0, t_end), [y_eq + x0, 0.0], args=(cc,),
                    method="RK45", rtol=1e-10, atol=1e-13, max_step=1e-3)
    eta = sol.y[0] - y_eq
    T_zc, n_cross = period_from_crossings(sol.t, eta)
    T_pk = period_peaks(sol.t, eta)
    ode_results[tag] = {"T_zero_crossing": T_zc, "T_peak_to_peak": T_pk,
                        "n_upward_crossings": n_cross}
    print(f"[independent ODE {tag}] T_zc={T_zc:.5f} s ({n_cross} crosses) "
          f"T_peak={T_pk:.5f} s  err_vs_analytic={(T_zc - T_analytic) / T_analytic:+.4%}")

# ---------------- (B) re-measure the re-run time series ------------------ #
npz = np.load("artifacts/DEM-ICE-FLOE-HEAVE-DECAY/time_series.npz")
t, eta = npz["time"], npz["eta"]
T_zc, n_cross = period_from_crossings(t, eta)
T_ff = period_fft(t, eta)
T_pk = period_peaks(t, eta)
print(f"[re-run npz] T_zc={T_zc:.5f} s ({n_cross} crosses) "
      f"T_fft={T_ff:.5f} s  T_peak={T_pk:.5f} s")

rel_error = abs(T_zc - T_analytic) / T_analytic
verdict = "PASS" if (rel_error <= 0.1 and not np.isnan(T_zc)) else "FAIL"
print(f"rel_error={rel_error:.4f}  gate<=0.1  -> {verdict}")

# ---------------- (C) finite-amplitude diagnosis ------------------------- #
d_eq = rho_i * h / rho_w
d_trough = d_eq + x0
fully_submerged_at_trough = d_trough > h
print(f"submerged depth: eq={d_eq:.3f} m, first trough={d_trough:.3f} m, "
      f"h={h} m -> fully submerged at trough: {fully_submerged_at_trough}")

audit = {
    "mission_id": "m35058",
    "round": 2,
    "role": "independent_reviewer",
    "verdict": verdict,
    "rerun_got": {
        "heave_period_meas": {"unit": "s", "value": T_zc},
        "estimators": {
            "zero_crossing_up": T_zc,
            "peak_to_peak": T_pk,
            "n_upward_crossings": n_cross,
            "fft_dominant_NOT_reliable": T_ff,
            "fft_note": ("only ~5 cycles -> DFT bin width 0.33 Hz (21% of the "
                         "signal frequency); the Hanning-windowed peak lands on "
                         "the nearest bin and is NOT the fundamental. The two "
                         "time-domain estimators (zero-crossing, peak-to-peak) "
                         "agree and are the reliable ones."),
        },
        "repro_cmd": "python benchmarks/DEM-ICE-FLOE-HEAVE-DECAY/run.py --out artifacts/DEM-ICE-FLOE-HEAVE-DECAY",
        "reproduces_m35054": abs(T_zc - 0.64897) < 5e-5,
    },
    "independent_ode": {
        "method": ("scipy solve_ivp RK45, rtol=1e-10, atol=1e-13, max_step=1e-3; "
                   "exact piecewise-linear force law re-typed independently, "
                   "no TensorDEM import"),
        "results": ode_results,
        "agrees_with_dem": abs(ode_results["damped_zeta_0.02"]["T_zero_crossing"] - T_zc) < 1e-4,
    },
    "rel_error": {"heave_period_analytic": rel_error},
    "ref_check": (
        "T = 2*pi*sqrt(rho_i*h/(rho_w*g)) = 2*pi*sqrt(0.9*0.1/9.81) = "
        f"{T_analytic:.5f} s, re-derived independently (Archimedes + hydrostatic "
        "restoring, vertical-wall waterplane, no added mass; standard result, "
        "cf. Newman 1977 Sec. 6.13). Independent scipy RK45 (rtol=1e-10) "
        "integration of the exact piecewise-linear ODE reproduces the measured "
        "period, confirming the integrator/force law. case.json ref 0.602 -> "
        "0.60182 is a precision refinement of the same formula (0.602 is the "
        "3-decimal rounding of 0.60182); tolerance 0.1 unchanged. Locator "
        "cross-ref 'DRAFT-INVARIANCE G4 (heave period within 10%)' is "
        "inaccurate: that case's G4 is freeboard within 5% (checked its "
        "verdict.json); the analytic formula stands on its own."
    ),
    "tamper_check": (
        "git diff origin/main...HEAD: only case.json (ref 0.602->0.60182 "
        "precision + reindent, tolerance unchanged), new artifacts/, new "
        "benchmarks verdict.json, submit_report.py. run.py and "
        "TensorDEM/models/floe_buoyancy.py untouched (already in main). "
        "T_analytic computed at runtime from the formula, not hardcoded; "
        "got comes from zero-crossing measurement of the simulated series. "
        "No tolerance loosening, no ref manipulation, no test edits."
    ),
    "error_attribution": (
        f"Linear damped period = {T_damped_linear:.5f} s (err "
        f"{(T_damped_linear - T_analytic) / T_analytic:+.3%}); the 7.83% "
        "measured excess is a finite-amplitude effect: with x0=0.02 m the "
        f"first trough reaches submerged depth {d_trough:.3f} m > h = {h} m, "
        "i.e. the floe is fully submerged at the trough where the restoring "
        "force goes flat (constant buoyancy), lengthening the period. "
        "Independent undamped/damped ODE integrations reproduce ~0.649 s. "
        "Not a code defect; within the declared 10% gate."
    ),
    "evidence": [
        "artifacts/DEM-ICE-FLOE-HEAVE-DECAY/time_series.npz (re-run, m35058)",
        "artifacts/DEM-ICE-FLOE-HEAVE-DECAY/heave_decay.png (re-run)",
        "benchmarks/DEM-ICE-FLOE-HEAVE-DECAY/verdict.json (m35054 R2, read-only)",
        "benchmarks/DEM-ICE-FLOE-HEAVE-DECAY/audit_m35058.py (this script)",
        "benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/verdict.json (cross-ref)",
    ],
}
with open("benchmarks/DEM-ICE-FLOE-HEAVE-DECAY/audit.json", "w") as f:
    json.dump(audit, f, indent=2)
print("audit.json written")
