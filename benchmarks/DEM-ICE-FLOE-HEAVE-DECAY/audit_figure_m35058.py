"""m35058 R2 audit figure: DEM re-run vs independent ODE vs analytic reference."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

R, h, rho_i, rho_w, g, x0, zeta, n_cycles = 0.5, 0.1, 900.0, 1000.0, 9.81, 0.02, 0.02, 5
A_wp = np.pi * R * R
m = rho_i * A_wp * h
k = rho_w * g * A_wp
c = 2.0 * zeta * np.sqrt(m * k)
y_eq = h / 2.0 - rho_i * h / rho_w
T_analytic = 2.0 * np.pi * np.sqrt(rho_i * h / (rho_w * g))
T_damped_linear = 2.0 * np.pi / (np.sqrt(k / m) * np.sqrt(1.0 - zeta ** 2))


def net_force(y, v, cc):
    d = min(max(0.0 - (y - h / 2.0), 0.0), h)
    return rho_w * g * A_wp * d - m * g - cc * v


def rhs(t, s, cc):
    return [s[1], net_force(s[0], s[1], cc) / m]


npz = np.load("artifacts/DEM-ICE-FLOE-HEAVE-DECAY/time_series.npz")
t, eta = npz["time"], npz["eta"]

sol = solve_ivp(rhs, (0.0, t[-1]), [y_eq + x0, 0.0], args=(c,),
                method="RK45", rtol=1e-10, atol=1e-13, max_step=1e-3)
eta_ode = sol.y[0] - y_eq

# analytic linear damped response (small amplitude)
w_d = np.sqrt(k / m) * np.sqrt(1 - zeta ** 2)
t_lin = np.linspace(0, t[-1], 2000)
eta_lin = x0 * np.exp(-zeta * np.sqrt(k / m) * t_lin) * np.cos(w_d * t_lin)

# peaks of DEM series
pk_t, pk_a = [], []
for i in range(1, len(eta) - 1):
    if eta[i] > eta[i - 1] and eta[i] >= eta[i + 1] and eta[i] > 0:
        pk_t.append(t[i]); pk_a.append(eta[i])

T_zc = 0.6489675418039836  # from audit (zero-crossing, re-run)

fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
ax[0].plot(t, eta, 'b-', lw=1.0, label='DEM re-run (m35058, bit-identical to m35054)')
ax[0].plot(sol.t, eta_ode, 'r--', lw=1.2, label='independent ODE (scipy RK45, rtol=1e-10)')
ax[0].plot(t_lin, eta_lin, 'g:', lw=1.5,
           label=f'linear damped analytic (T={T_damped_linear:.4f} s)')
ax[0].axhline(0, color='k', ls='-', lw=0.5, alpha=0.5)
ax[0].set_ylabel('Heave displacement (m)')
ax[0].set_title(f'DEM-ICE-FLOE-HEAVE-DECAY R2 audit: T_meas={T_zc:.5f} s vs '
                f'T_analytic={T_analytic:.5f} s (err 7.83%, gate 10%)')
ax[0].legend(fontsize=8); ax[0].grid(True, alpha=0.4)

ax[1].plot(pk_t, pk_a, 'ro-', label='DEM peak amplitudes')
ax[1].set_ylabel('Peak amplitude (m)')
ax[1].set_title('Amplitude envelope (monotone decay, zeta=0.02)')
ax[1].legend(fontsize=8); ax[1].grid(True, alpha=0.4)

# period comparison bar
labels = ['T_analytic\n(linear, no damp)', 'T_damped\n(linear, zeta=0.02)',
          'T_meas DEM\n(zero-crossing)', 'T_indep ODE\n(zero-crossing)']
vals = [T_analytic, T_damped_linear, T_zc, 0.6489749518624458]
bars = ax[2].bar(labels, vals, color=['#4488cc', '#44aacc', '#cc4444', '#cc8844'])
ax[2].axhline(T_analytic, color='k', ls='--', lw=1)
ax[2].set_ylabel('Period (s)')
ax[2].set_title('Period estimators (7.83% excess = finite-amplitude: full submergence at trough)')
for b, v in zip(bars, vals):
    ax[2].text(b.get_x() + b.get_width() / 2, v + 0.004, f'{v:.4f}', ha='center', fontsize=8)
ax[2].set_ylim(0.55, 0.70)
ax[2].grid(True, alpha=0.4, axis='y')
ax[2].set_xlabel('')

fig.tight_layout()
fig.savefig('artifacts/DEM-ICE-FLOE-HEAVE-DECAY/audit_m35058_figure.png', dpi=75)
print('figure saved')
