"""Measure elastic and dissipative chains at interior and terminal contacts."""
import json
from pathlib import Path
import numpy as np
from tensordem.granular_chain.chain import ChainConfig,HertzianChain
root=Path(__file__).parent
p=json.loads((root.parent/'case.json').read_text())['params']
n=p['part2_n_particles']
rows=[]
for fac in (.01,.005):
    for e in (.5,.7,.9,1.):
        cfg=ChainConfig(n=n,radius=p['radius'],density=p['density'],young_modulus=p['young_modulus'],poisson_ratio=p['poisson_ratio'],impact_velocity=p['impact_velocity'],pin_ends=False,linear_contact=False,dt_factor=fac,restitution=e,seed=0)
        ids=[n//2-1,n-8,n-2]
        rec=HertzianChain(cfg).run(monitor_contacts=ids,energy_stride=5)
        contacts=[]
        for i in ids:
            t,f=np.asarray(rec['monitor_histories'][i]).T
            peaks=np.flatnonzero((f[1:-1]>=f[:-2])&(f[1:-1]>f[2:])&(f[1:-1]>.05*f.max()))+1
            j=peaks[0]
            contacts.append(dict(contact=int(i),first_peak_N=float(f[j]),first_peak_s=float(t[j]),maximum_N=float(f.max())))
        rows.append(dict(e=e,dt_factor=fac,dt_s=rec['dt'],contacts=contacts))
print(json.dumps(rows,indent=2,allow_nan=False))
