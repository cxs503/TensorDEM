"""Matched Hertz pair derivatives, impact trajectories, timings and GPU kernel entry."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from tensordem.hertz_pair_implicit import hertz_midpoint_step, hertz_pair_response
from tensordem.dem3d import hertz_contact_potential, hertz_normal_force

D = torch.float64
PARAM = (.1, 1e6, .025)
MASS = .05
SPEED = .5
K = 4/3*PARAM[1]*math.sqrt(PARAM[2])
DMAX = (5*MASS*SPEED**2/(4*K))**.4
TC = .8*DMAX/SPEED*math.gamma(.4)*math.gamma(.5)/math.gamma(.9)
E0 = .5*MASS*SPEED**2


def timed(fn, repeats, device):
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    fn(); sync()
    samples=[]
    for _ in range(repeats):
        sync(); start=time.perf_counter(); output=fn(); sync()
        samples.append(time.perf_counter()-start)
    return output, samples


def force(q):
    r=torch.linalg.vector_norm(q,dim=-1)
    return hertz_normal_force(PARAM[0]-r,*PARAM[1:])[...,None]*q/r[...,None]


def impact(divisor, method):
    dt=TC/divisor
    q=torch.tensor([PARAM[0],0.,0.],dtype=D)
    v=torch.tensor([-SPEED,0.,0.],dtype=D)
    history=[[0.,0.,float(v[0]),E0,0]]
    exit_time=None; corrections=0
    for i in range(math.ceil(1.2*divisor)):
        old_delta=PARAM[0]-float(q[0])
        if method=='verlet':
            vn=v+.5*dt*force(q)/MASS
            q=q+dt*vn
            v=vn+.5*dt*force(q)/MASS
            it=0
        else:
            out=hertz_midpoint_step(q,v,dt,MASS,*PARAM,backend=method)
            q,v,it=out.separation,out.velocity,out.iterations
        corrections+=it
        delta=PARAM[0]-float(q[0])
        energy=float(.5*MASS*torch.dot(v,v)+hertz_contact_potential(delta,*PARAM[1:]))
        history.append([(i+1)*dt,delta,float(v[0]),energy,it])
        if exit_time is None and old_delta>0 and delta<=0:
            exit_time=(i+old_delta/(old_delta-delta))*dt
    if exit_time is None:
        raise RuntimeError('impact did not separate')
    row=dict(divisor=divisor,method=method,dt=dt,exit_time=exit_time,
             duration_rel_error=abs(exit_time/TC-1),
             max_overlap_rel_error=abs(max(r[1] for r in history)/DMAX-1),
             restitution=float(v[0])/SPEED,
             max_energy_rel_error=max(abs(r[3]/E0-1) for r in history),
             corrections=corrections,history=history)
    assert row['duration_rel_error']<.03 and row['max_overlap_rel_error']<.03
    assert abs(row['restitution']-1)<.03 and row['max_energy_rel_error']<.05
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--output',default='c14_evidence.json');p.add_argument('--skip-impact',action='store_true');a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device=torch.device(a.device);torch.set_num_threads(1)
    data=dict(schema='adnum-c14/1',python=platform.python_version(),torch=torch.__version__,machine=platform.machine(),device=a.device,threads=1,dtype='float64',reference=dict(max_overlap=DMAX,contact_duration=TC,energy=E0,restitution=1.),kernel=[],impact=[])
    for n in (32,256,4096):
        g=torch.Generator().manual_seed(23)
        direction=torch.randn(n,3,dtype=D,generator=g)
        direction=direction/torch.linalg.vector_norm(direction,dim=1,keepdim=True)
        q=(direction*torch.linspace(.097,.103,n,dtype=D)[:,None]).to(device)
        ref=hertz_pair_response(q,*PARAM)
        for mode in ('analytic','ad'):
            out,t=timed(lambda:hertz_pair_response(q,*PARAM,backend=mode),7,device)
            err=[float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1e-30)) for x,y in zip(out,ref)]
            assert max(err)<1e-12
            data['kernel'].append(dict(pairs=n,backend=mode,seconds=t,relative_errors=err))
            print('kernel',n,mode,round(1000*statistics.median(t),4),err,flush=True)
    if not a.skip_impact:
        for n in (20,40,80):
            for mode in ('verlet','analytic','ad'):
                row,t=timed(lambda:impact(n,mode),5,torch.device('cpu'))
                row['seconds']=t;data['impact'].append(row)
                print('impact',n,mode,round(1000*statistics.median(t),4),row['duration_rel_error'],row['max_energy_rel_error'],flush=True)
    data['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
