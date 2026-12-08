"""Elastic Hertz chain in dimensionless displacements and velocities (no TensorDEM imports)."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.optimize import brentq

root = Path(__file__).resolve().parent
p = json.loads((root.parent/'case.json').read_text())['params']
n = p['part2_n_particles']
radius, speed = p['radius'], p['impact_velocity']
mass = 4*np.pi*radius**3*p['density']/3
k = (4/3)*p['young_modulus']/(2*(1-p['poisson_ratio']**2))*np.sqrt(radius/2)
length = (mass*speed**2/k)**.4
time = length/speed
force = k*length**1.5
initial = np.zeros(2*n)
initial[n] = 1.

def derivative(t, z):
    contacts = np.maximum(-np.diff(z[:n]), 0.)**1.5
    return np.r_[z[n:], -np.diff(np.r_[0.,contacts,0.])]

def solve(tol):
    sol = solve_ivp(derivative,(0.,.00015/time),initial,method='DOP853',
                    rtol=tol,atol=tol/100,dense_output=True)
    assert sol.success
    grid = np.linspace(*sol.t[[0,-1]], 5001)
    state = sol.sol(grid)
    energy = .5*np.sum(state[n:]**2,axis=0)+.4*np.sum(np.maximum(-np.diff(state[:n],axis=0),0.)**2.5,axis=0)
    results = []
    for i in (31,56,62):
        trace = force*np.maximum(state[i]-state[i+1],0.)**1.5
        peak = find_peaks(trace,height=.05*trace.max())[0][0]
        def rate(t):
            v=sol.sol(t)[n:]
            return v[i]-v[i+1]
        at = brentq(rate,grid[peak-1],grid[peak+1])
        u=sol.sol(at)
        results.append(dict(contact=i,force_N=force*(u[i]-u[i+1])**1.5,time_s=at*time))
    return dict(tolerance=tol,max_relative_energy_drift=float(np.max(abs(energy/.5-1))),peaks=results)

runs = [solve(tol) for tol in (1e-7,1e-9)]
for a,b in zip(*[r['peaks'] for r in runs],strict=True):
    for field in ('force_N','time_s'):
        assert abs(a[field]/b[field]-1)<1e-5
assert runs[-1]['max_relative_energy_drift']<1e-6
controls=json.loads((root/'contact-peaks.json').read_text())
comparisons=[]
for r in controls:
    if r['e']!=1: continue
    for obs,ref in zip(r['contacts'],runs[-1]['peaks'],strict=True):
        assert obs['contact']==ref['contact']
        f=abs(obs['first_peak_N']/ref['force_N']-1);t=abs(obs['first_peak_s']/ref['time_s']-1)
        comparisons.append(dict(dt_factor=r['dt_factor'],contact=ref['contact'],force_error=f,time_error=t,passed=bool(f<=.10 and t<=.05)))
print(json.dumps(dict(reference_runs=runs,comparisons=comparisons),indent=2,allow_nan=False))
