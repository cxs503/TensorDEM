"""Independent RK4 chain in equilibrium-relative coordinates; opening impulses at step end."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
root=Path(__file__).parent
params=json.loads((root.parent/'case.json').read_text())['params']
r=params['radius']
m=4*np.pi*r**3*params['density']/3
k=4/3*np.sqrt(r/2)*params['young_modulus']/(2*(1-params['poisson_ratio']**2))
indices=np.array([31,56,62])
def forces(x):
    return k*np.maximum(-np.diff(x),0.)**1.5
def acceleration(x):
    return -np.diff(np.r_[0.,forces(x),0.])/m
def run(e,dt):
    n=params['part2_n_particles']
    x=np.zeros(n)
    v=np.zeros(n)
    v[0]=params['impact_velocity']
    initial=m*v[0]**2/2
    lost=0.
    max_drift=0.
    history=[]
    active=np.zeros(n-1,dtype=bool)
    for _ in range(round(.00015/dt)):
        a=acceleration(x)
        v2=v+.5*dt*a
        a2=acceleration(x+.5*dt*v)
        v3=v+.5*dt*a2
        a3=acceleration(x+.5*dt*v2)
        v4=v+dt*a3
        a4=acceleration(x+dt*v3)
        x+=dt*(v+2*v2+2*v3+v4)/6
        v+=dt*(a+2*a2+2*a3+a4)/6
        f=forces(x)
        for i in np.flatnonzero(active & (f==0)):
            delta=v[i+1]-v[i]
            if delta>0:
                v[i]+=(1-e)*delta/2
                v[i+1]-=(1-e)*delta/2
                lost+=m*(1-e**2)*delta**2/4
        active=f>0
        energy=.5*m*(v@v)+.4*k*np.sum(np.maximum(-np.diff(x),0.)**2.5)
        max_drift=max(max_drift,abs((energy+lost)/initial-1))
        history.append(f[indices])
    peaks=[]
    for i,trace in zip(indices,np.array(history).T):
        j=find_peaks(trace,height=.05*trace.max())[0][0]
        peaks.append(dict(contact=int(i),force_N=float(trace[j]),time_s=(int(j)+1)*dt))
    return dict(e=e,dt=dt,peaks=peaks,energy_balance_error=max_drift)
controls=json.loads((root/'contact-peaks.json').read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--refined", action="store_true",
                    help="Run the strong-dissipation case at two smaller step sizes.")
args = parser.parse_args()
factors = (8,16) if args.refined else (2,4)
records=[]
for e in ((.5,) if args.refined else (.5,.7,.9)):
    solver=next(r for r in controls if r['e']==e and r['dt_factor']==.005)
    coarse,fine=[run(e,solver['dt_s']/factor) for factor in factors]
    def errors(a,b):
        return dict(force=abs(a['force_N']/b['force_N']-1),time=abs(a['time_s']/b['time_s']-1))
    sensitivity=[errors(a,b) for a,b in zip(coarse['peaks'],fine['peaks'])]
    comparison=[errors(dict(force_N=s['first_peak_N'],time_s=s['first_peak_s']),b) for s,b in zip(solver['contacts'],fine['peaks'])]
    records.append(dict(coarse=coarse,fine=fine,refinement=sensitivity,solver_errors=comparison,
                        reference_stable=all(max(d.values())<.01 for d in sensitivity),
                        solver_in_range=all(d['force']<=.10 and d['time']<=.05 for d in comparison)))
print(json.dumps(records,indent=2,allow_nan=False))
