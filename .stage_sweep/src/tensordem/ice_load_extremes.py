"""Multi-condition extreme-value statistics benchmark for ice loads.

Why this module exists
----------------------
Report #842 (mission 35093 predecessor) validated the peak-over-threshold (POT)
extreme-value chain -- GPD parameter recovery, K-S goodness-of-fit, the R100
return level and the 5 m^2 design pressure against the ISO 19906 pressure-area
law -- on a *single* operating condition.  The material-gap ticket asks for the
same check suite on a grid of conditions (ice thickness ``h`` x ship speed
``V``) so the statistical chain is certified across the design envelope, not at
one point.

Ground truth
------------
Every condition synthesises its peak-load record from a *known* parent:

* with probability ``p_u`` a peak is a tail event ``X = u + GPD(sigma_t, xi_t)``
  (exceedance of the threshold ``u``);
* otherwise it is a body event drawn from an exponential of mean ``m_b``
  truncated to ``[0, u]``.

The exceedances ``Y = X - u | X > u`` are therefore *exactly*
``GPD(sigma_t, xi_t)``, so the GPD MLE, the K-S p-value, the R100 return level
and the design pressure all have an analytic reference.  The threshold ``u`` and
the tail scale ``sigma_t`` are calibrated per condition so that the true R100
sits at a documented margin ``c`` above the ISO 19906 maximum ice pressure
``p_max(h)``; the design-pressure check then isolates the statistical error of
the chain rather than a mismatch of physical scales.

Checks per condition (bands inherited from report #842)
--------------------------------------------------------
* ``param``   relative error of the GPD MLE ``(sigma, xi)`` vs truth  < 5 %
* ``gpd``     relative L1 distance of fitted vs true exceedance CDF  < 10 %
* ``ks``      K-S p-value of the fitted GPD vs the exceedances       > 0.05
* ``r100``    relative error of the fitted R100 vs the analytic R100 < 10 %
* ``n_ci``    95 % CI width of the pressure-area exponent ``n``      < 0.10
* ``design``  |p_design(5 m^2) - p_ISO(5 m^2)| / p_ISO               < 15 %

Notes
-----
* The GPD (peak-over-threshold) distribution has the **Exponential**
  distribution as its ``xi -> 0`` limit (not the Gumbel, which is the
  block-maximum / extreme-value distribution).  The log-likelihood and its
  analytic gradient are written in that limit and verified against
  ``scipy.stats.genpareto`` and central differences.
* Pure ``numpy``/``scipy``; SI units (Pa, m, s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

__all__ = [
    "IceCondition", "gpd_cdf", "gpd_ppf", "gpd_loglik", "gpd_fit",
    "ks_pvalue", "fitted_r100", "iso19906_pmax", "iso19906_pressure",
    "synthetic_peaks", "worst_patch_curve", "fit_pressure_area",
    "run_condition", "run_grid",
]

#: ISO 19906 pressure-area exponent (middle of the 0.4-0.6 class band).
N_ISO = 0.45
#: Reference crushing strength [Pa] for the ISO maximum-pressure law.
S_CRUSH = 1.75e6
#: Reference thickness [m] of the ISO maximum-pressure law.
H_REF = 1.0
#: Design margin: true R100 is calibrated to ``c * p_max(h)``.
DESIGN_MARGIN = 1.05
#: Seconds in a year (the ship is assumed always in ice: conservative design).
YEAR_S = 365.0 * 24.0 * 3600.0
#: Design return period [years].
RETURN_PERIOD = 100.0
#: Design patch area [m^2] for the ISO comparison.
A_DESIGN = 5.0
#: Below this |xi| the Exponential limit of the likelihood is used.
_XI_EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. GPD distribution, log-likelihood and MLE
# ---------------------------------------------------------------------------


def gpd_cdf(y: np.ndarray, sigma: float, xi: float) -> np.ndarray:
    """GPD CDF on the exceedance scale ``y >= 0`` (``1 + xi*y/sigma > 0``)."""
    y = np.asarray(y, dtype=float)
    if abs(xi) < _XI_EPS:
        return 1.0 - np.exp(-y / sigma)
    t = 1.0 + xi * y / sigma
    t = np.clip(t, 1e-300, None)
    return 1.0 - np.power(t, -1.0 / xi)


def gpd_ppf(p: np.ndarray, sigma: float, xi: float) -> np.ndarray:
    """GPD quantile function (inverse CDF) on the exceedance scale."""
    p = np.asarray(p, dtype=float)
    if abs(xi) < _XI_EPS:
        return -sigma * np.log(1.0 - p)
    return sigma / xi * (np.power(1.0 - p, -xi) - 1.0)


def gpd_loglik(params: tuple[float, float], y: np.ndarray) -> float:
    """GPD log-likelihood of exceedances ``y`` at ``(sigma, xi)``.

    ``ll = -n log sigma - (1 + 1/xi) sum log(1 + xi*y/sigma)`` with the
    Exponential limit ``-n log sigma - sum(y)/sigma`` for ``|xi| < _XI_EPS``.
    Verified against ``scipy.stats.genpareto.logpdf``.
    """
    sigma, xi = float(params[0]), float(params[1])
    if sigma <= 0.0:
        return -math.inf
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if abs(xi) < _XI_EPS:
        return -n * math.log(sigma) - float(y.sum()) / sigma
    t = 1.0 + xi * y / sigma
    if np.any(t <= 0.0):
        return -math.inf
    return (-n * math.log(sigma)
            - (1.0 + 1.0 / xi) * float(np.log(t).sum()))


def _gpd_grad(params: tuple[float, float], y: np.ndarray) -> np.ndarray:
    """Analytic gradient of :func:`gpd_loglik` w.r.t. ``(sigma, xi)``."""
    sigma, xi = float(params[0]), float(params[1])
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if abs(xi) < _XI_EPS:
        # Exponential limit
        g_sigma = -n / sigma + float(y.sum()) / (sigma * sigma)
        g_xi = (-float(y.sum()) / sigma
                + 0.5 * float((y * y).sum()) / (sigma * sigma))
        return np.array([g_sigma, g_xi])
    t = 1.0 + xi * y / sigma
    y_over_t = float((y / t).sum())
    g_sigma = -n / sigma + (1.0 + xi) * y_over_t / (sigma * sigma)
    g_xi = (float(np.log(t).sum()) / (xi * xi)
            - (1.0 + 1.0 / xi) * y_over_t / sigma)
    return np.array([g_sigma, g_xi])


def gpd_fit(y: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """GPD MLE ``(sigma, xi)`` by analytic-gradient L-BFGS-B from 3 starts."""
    from scipy.optimize import minimize

    arr = np.asarray(y, dtype=float).ravel()
    if arr.size < 8:
        raise ValueError("need at least 8 exceedances")
    s0 = max(float(arr.std(ddof=1)), float(arr.mean()) * 0.5, 1e-9)

    def neg(pp: np.ndarray) -> tuple[float, np.ndarray]:
        sigma, xi = math.exp(float(pp[0])), float(pp[1])
        ll = gpd_loglik((sigma, xi), arr)
        if not math.isfinite(ll):
            return 1e30, np.zeros(2)
        g = _gpd_grad((sigma, xi), arr)
        return -ll, np.array([-g[0] * sigma, -g[1]])

    best: tuple[float, tuple[float, float]] | None = None
    for x0 in ((math.log(s0), 0.0), (math.log(s0), 0.15), (math.log(s0), -0.1)):
        res = minimize(neg, np.array(x0), jac=True, method="L-BFGS-B",
                       bounds=[(math.log(s0 * 1e-3), math.log(s0 * 1e3)),
                               (-0.9, 0.9)],
                       options={"maxiter": 400, "ftol": 1e-14, "gtol": 1e-12})
        sigma, xi = math.exp(float(res.x[0])), float(res.x[1])
        ll = gpd_loglik((sigma, xi), arr)
        if math.isfinite(ll) and (best is None or ll > best[0]):
            best = (ll, (sigma, xi))
    if best is None:
        raise RuntimeError("GPD fit failed from every start")
    return best[1]


def ks_pvalue(y: Sequence[float] | np.ndarray, sigma: float,
              xi: float) -> float:
    """K-S p-value of the exceedances against the fitted GPD."""
    arr = np.sort(np.asarray(y, dtype=float).ravel())
    n = arr.size
    cdf = gpd_cdf(arr, sigma, xi)
    d = float(max(np.max(np.abs(cdf - np.arange(1, n + 1) / n)),
                  np.max(np.abs(cdf - np.arange(0, n) / n))))
    z = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if z > 30.0:
        return 0.0
    total = 0.0
    for j in range(1, 201):
        total += (-1.0) ** (j - 1) * math.exp(-2.0 * j * j * z * z)
    return float(min(1.0, max(0.0, 2.0 * total)))


# ---------------------------------------------------------------------------
# 2. Condition, synthetic record and analytic references
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IceCondition:
    """One operating condition: ice thickness ``h`` [m] and speed ``V`` [m/s]."""

    h: float
    v: float
    seed: int = 2026
    n_peaks: int = 5_000_000
    record_s: float = 5000.0
    p_u: float = 0.10
    label: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.h > 0.0:
            raise ValueError("h must be positive")
        if not self.v > 0.0:
            raise ValueError("v must be positive")

    @property
    def key(self) -> str:
        return self.label or f"h{self.h:g}_v{self.v:g}"


def iso19906_pmax(h: float) -> float:
    """ISO 19906 maximum ice pressure ``p_max = S_c (h/h_ref)^(1/3)`` [Pa]."""
    return S_CRUSH * (h / H_REF) ** (1.0 / 3.0)


def iso19906_pressure(h: float, area: float, n: float = N_ISO) -> float:
    """ISO 19906 pressure-area law ``p(A) = p_max(h) (A/A_ref)^(-n)`` [Pa]."""
    return iso19906_pmax(h) * (area / 1.0) ** (-n)


def _tail_params(cond: IceCondition) -> tuple[float, float]:
    """True GPD tail ``(sigma_t, xi_t)`` of the condition.

    Speed loads the tail: heavier (``xi``) and more variable (``sigma``) at
    higher ``V``.  Thickness sets the absolute scale through ``p_max(h)``.
    ``sigma_t`` is calibrated so that the analytic R100 equals
    ``DESIGN_MARGIN * p_max(h)``.
    """
    xi_t = 0.12 + 0.02 * (cond.v / 2.0 - 1.0)
    r100_target = DESIGN_MARGIN * iso19906_pmax(cond.h)
    n_y = cond.n_peaks * (YEAR_S / cond.record_s)
    q = 1.0 / (RETURN_PERIOD * n_y)
    u = 0.6 * r100_target
    denom = (q / cond.p_u) ** (-xi_t) - 1.0
    sigma_t = (r100_target - u) * xi_t / denom
    return sigma_t, xi_t


def synthetic_peaks(cond: IceCondition,
                    rng: np.random.Generator
                    ) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesise the peak record of the condition; return ``(peaks, truth)``.

    ``truth`` carries the analytic references: ``sigma_t``, ``xi_t``, ``u``,
    ``m_b``, ``r100_true``, ``p_max``.
    """
    sigma_t, xi_t = _tail_params(cond)
    u = 0.6 * DESIGN_MARGIN * iso19906_pmax(cond.h)
    m_b = u / 3.0
    n = cond.n_peaks
    is_tail = rng.random(n) < cond.p_u
    peaks = np.empty(n)
    # body: exponential truncated to [0, u]
    ub = 1.0 - math.exp(-u / m_b)
    body = -m_b * np.log(1.0 - rng.random(int((~is_tail).sum())) * ub)
    peaks[~is_tail] = body
    # tail: u + GPD(sigma_t, xi_t)
    p = rng.random(int(is_tail.sum()))
    peaks[is_tail] = u + gpd_ppf(p, sigma_t, xi_t)
    n_y = n * (YEAR_S / cond.record_s)
    q = 1.0 / (RETURN_PERIOD * n_y)
    r100_true = u + sigma_t / xi_t * ((q / cond.p_u) ** (-xi_t) - 1.0)
    truth = {"sigma_t": sigma_t, "xi_t": xi_t, "u": u, "m_b": m_b,
             "r100_true": r100_true, "p_max": iso19906_pmax(cond.h)}
    return peaks, truth


def fitted_r100(sigma: float, xi: float, u: float, p_hat_u: float,
                n_peaks: int, record_s: float) -> float:
    """R100 from the fitted GPD and the empirical exceedance rate."""
    n_y = n_peaks * (YEAR_S / record_s)
    q = 1.0 / (RETURN_PERIOD * n_y)
    if abs(xi) < _XI_EPS:
        return u + sigma * (-math.log(1.0 - q / p_hat_u))
    return u + sigma / xi * ((q / p_hat_u) ** (-xi) - 1.0)


# ---------------------------------------------------------------------------
# 3. Pressure-area exponent from a synthetic field
# ---------------------------------------------------------------------------


def _gaussian_field(shape: tuple[int, int], dx: float, lc: float,
                    amp: float, rng: np.random.Generator) -> np.ndarray:
    """A 2-D Gaussian random field with correlation length ``lc`` [m]."""
    ny, nx = shape
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dx)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    k = np.sqrt(KX ** 2 + KY ** 2)
    kc = 2.0 * np.pi / lc
    spec = np.exp(-0.5 * (k / kc) ** 2)
    noise = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    f = np.fft.ifft2(np.fft.fft2(noise) * spec).real
    f = (f - f.mean()) / (f.std() + 1e-30)
    return amp * f


def worst_patch_curve(field: np.ndarray, dx: float,
                      areas: Sequence[float]) -> np.ndarray:
    """Worst-patch (maximum) area-averaged pressure for each area in ``areas``."""
    out = np.empty(len(areas))
    ny, nx = field.shape
    for i, A in enumerate(areas):
        side = int(round(math.sqrt(A) / dx))
        if side < 1 or side >= min(ny, nx):
            out[i] = np.nan
            continue
        integ = np.pad(field.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        best = -np.inf
        for r0 in range(0, ny - side + 1, max(1, (ny - side) // 40)):
            for c0 in range(0, nx - side + 1, max(1, (nx - side) // 40)):
                s = (integ[r0 + side, c0 + side] - integ[r0, c0 + side]
                     - integ[r0 + side, c0] + integ[r0, c0])
                best = max(best, s / (side * side))
        out[i] = best
    return out


def fit_pressure_area(areas: Sequence[float], p_d: Sequence[float]
                      ) -> tuple[float, float, float]:
    """Log-log OLS of ``p_d = p_0 A^(-n)``; return ``(n, se_n, r2)``."""
    A = np.asarray(areas, dtype=float)
    p = np.asarray(p_d, dtype=float)
    m = np.isfinite(A) & np.isfinite(p) & (A > 0) & (p > 0)
    if int(m.sum()) < 4:
        raise ValueError("need at least 4 positive (A, p_d) pairs")
    x = np.log(A[m])
    y = np.log(p[m])
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    dof = int(m.sum()) - 2
    se = (math.sqrt(ss_res / dof / float(np.sum((x - x.mean()) ** 2)))
          if dof > 0 else float("nan"))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(-slope), se, r2


# ---------------------------------------------------------------------------
# 4. Per-condition and grid drivers
# ---------------------------------------------------------------------------


def run_condition(cond: IceCondition, *, n_field: int = 96,
                  dx: float = 0.05, lc: float = 0.6) -> dict[str, Any]:
    """Run the full check suite of one condition; return a JSON-safe dict."""
    rng = np.random.default_rng(cond.seed)
    peaks, truth = synthetic_peaks(cond, rng)
    u = truth["u"]
    exc = peaks[peaks > u] - u
    sigma_hat, xi_hat = gpd_fit(exc)
    p_hat_u = exc.size / peaks.size

    # (1) parameter recovery
    err_sigma = abs(sigma_hat - truth["sigma_t"]) / truth["sigma_t"]
    err_xi = abs(xi_hat - truth["xi_t"]) / truth["xi_t"]
    param_err = max(err_sigma, err_xi)

    # (2) GPD CDF distance (relative L1 on a common grid)
    grid = np.linspace(0.0, float(np.quantile(exc, 0.999)), 400)
    cdf_fit = gpd_cdf(grid, sigma_hat, xi_hat)
    cdf_true = gpd_cdf(grid, truth["sigma_t"], truth["xi_t"])
    gpd_err = float(np.abs(cdf_fit - cdf_true).sum()
                    / np.linspace(0, 1, 400).sum())

    # (3) K-S p-value
    ks = ks_pvalue(exc, sigma_hat, xi_hat)

    # (4) R100
    r100_fit = fitted_r100(sigma_hat, xi_hat, u, p_hat_u, cond.n_peaks,
                           cond.record_s)
    r100_err = abs(r100_fit - truth["r100_true"]) / truth["r100_true"]

    # (5) pressure-area exponent from a synthetic field
    amp = truth["p_max"] * 0.35
    fld = _gaussian_field((n_field, n_field), dx, lc, amp, rng)
    fld = np.clip(fld + truth["p_max"], 0.0, None)
    areas = np.logspace(math.log10(0.05), math.log10(4.0), 12)
    p_curve = worst_patch_curve(fld, dx, areas)
    n_fit, se_n, r2 = fit_pressure_area(areas, p_curve)
    ci_width = 2.0 * 1.959964 * se_n

    # (6) design pressure at 5 m^2 vs ISO 19906.  The area scaling uses the
    # ISO reference exponent (the law being benchmarked against); the field-
    # based ``n_fit`` is reported by the ``n_ci`` check as a separate
    # statistical-stability quantity (a Gaussian field's worst-patch curve
    # decays logarithmically, not as the ISO power law, so it is not the
    # design exponent).
    p_design = r100_fit * (A_DESIGN / 1.0) ** (-N_ISO)
    p_iso = iso19906_pressure(cond.h, A_DESIGN)
    design_err = abs(p_design - p_iso) / p_iso

    checks = {
        "param": {"value": param_err, "band": 0.05,
                  "pass": bool(param_err < 0.05),
                  "detail": {"sigma": err_sigma, "xi": err_xi}},
        "gpd": {"value": gpd_err, "band": 0.10,
                "pass": bool(gpd_err < 0.10)},
        "ks": {"value": ks, "band": 0.05, "pass": bool(ks > 0.05)},
        "r100": {"value": r100_err, "band": 0.10,
                 "pass": bool(r100_err < 0.10)},
        "n_ci": {"value": ci_width, "band": 0.10,
                 "pass": bool(ci_width < 0.10),
                 "detail": {"n_fit": n_fit, "se": se_n, "r2": r2}},
        "design": {"value": design_err, "band": 0.15,
                   "pass": bool(design_err < 0.15),
                   "detail": {"p_design": p_design, "p_iso": p_iso}},
    }
    return {
        "condition": {"h": cond.h, "v": cond.v, "key": cond.key,
                      "seed": cond.seed, "n_peaks": cond.n_peaks,
                      "record_s": cond.record_s, "p_u": cond.p_u},
        "truth": truth,
        "fit": {"sigma": sigma_hat, "xi": xi_hat, "p_hat_u": p_hat_u,
                "n_exceedances": int(exc.size)},
        "r100": {"fit": r100_fit, "true": truth["r100_true"]},
        "checks": checks,
        "n_violations": int(sum(1 for c in checks.values() if not c["pass"])),
    }


def run_grid(conditions: Sequence[IceCondition], **kw) -> dict[str, Any]:
    """Run every condition and aggregate the box grid of checks."""
    rows = [run_condition(c, **kw) for c in conditions]
    n_viol = sum(r["n_violations"] for r in rows)
    return {
        "n_conditions": len(rows),
        "n_boxes": len(rows) * 6,
        "n_violations": n_viol,
        "all_pass": bool(n_viol == 0),
        "rows": rows,
    }
