// Backward Euler unilateral Kelvin-Voigt contacts, sequential impulses.
// Input: pre-step poses and external forces. Output: contact forces added
// at common world witnesses. Advance once with polygon.advance afterwards.
import {force,overlap} from './polygon.mjs';
export const version='tensordem.contact-cpu/1';
const eps=1e-9;
export function contacts(dt,{stiffness=1e8,damping=.8,iterations=8}={}){
  if(![dt,stiffness,damping].every(Number.isFinite)||!(dt>0&&stiffness>0&&damping>=0&&Number.isInteger(iterations)&&iterations>0))
    throw RangeError('invalid contact settings');
  const rows=[];
  let maxDepth=0;
  function add(a,b,p,mu=0,weight=1){
    if(a.fixed&&b.fixed)return;
    const {nx,ny,x,y,depth}=p;
    if(!(depth>=0&&mu>=0&&weight>0&&Number.isFinite(x+y+depth+mu+weight)&&Math.abs(nx*nx+ny*ny-1)<1e-6))throw RangeError('invalid contact');
    const ax=x-a.x,ay=y-a.y,bx=x-b.x,by=y-b.y;
    const an=ax*ny-ay*nx,bn=bx*ny-by*nx,at=ax*nx+ay*ny,bt=bx*nx+by*ny;
    const ma=a.fixed?0:1/a.mass,mb=b.fixed?0:1/b.mass,ia=a.fixed?0:1/a.inertia,ib=b.fixed?0:1/b.inertia;
    const inv=ma+mb+ia*an*an+ib*bn*bn;
    const k=weight*stiffness,c=2*damping*Math.sqrt(k/inv);
    const soft=1/(dt*(c+dt*k)),bias=k*depth/(c+dt*k);
    maxDepth=Math.max(maxDepth,depth);
    const r={a,b,p,ma,mb,ia,ib,an,bn,at,bt,nx,ny,mu,k,c,soft,bias,
      mn:1/(inv+soft),mt:1/(ma+mb+ia*at*at+ib*bt*bt),N:0,T:0};
    rows.push(r);return r;
  }
  // Bonded material edges have two common witnesses. This removes the
  // single-corner switching mode in a resting face-to-face tessellation.
  function edge(e){
    const {a,b,p,q,r,s}=e;
    if(a.fixed&&b.fixed)return;
    const nx=q[1]-p[1]+s[1]-r[1],ny=p[0]-q[0]+r[0]-s[0],len=Math.sqrt(nx*nx+ny*ny);
    if(len<eps)return;
    const u=nx/len,v=ny/len;
    const d0=(p[0]-r[0])*u+(p[1]-r[1])*v,d1=(q[0]-s[0])*u+(q[1]-s[1])*v;
    if(d0<=eps&&d1<=eps)return;
    for(let i=0;i<2;i++){
      const depth=i?d1:d0;
      if(depth<=eps)continue;
      const l=i?q:p,h=i?s:r;
      add(a,b,{x:(l[0]+h[0])*.5,y:(l[1]+h[1])*.5,nx:u,ny:v,depth},0,.5);
    }
  }
  function pair(a,b,mu=.18){
    if(a.fixed&&b.fixed)return;
    const p=overlap(a,b);
    if(p&&p.depth>eps)return add(a,b,p,mu);
  }
  function solve(){
    for(const r of rows)for(const b of [r.a,r.b]){
      b.cx=b.fixed?0:b.vx+dt*b.fx/b.mass;
      b.cy=b.fixed?0:b.vy+dt*b.fy/b.mass;
      b.cw=b.fixed?0:b.omega+dt*b.mz/b.inertia;
    }
    let change=0,sweeps=0;
    for(;sweeps<iterations&&rows.length;sweeps++){
      change=0;
      for(const r of rows){
        const {a,b,nx,ny,an,bn,at,bt,ma,mb,ia,ib}=r;
        const vn=(a.cx-b.cx)*nx+(a.cy-b.cy)*ny+an*a.cw-bn*b.cw;
        const dn=Math.max(-r.N,(vn+r.bias-r.soft*r.N)*r.mn);
        r.N+=dn;
        const limit=r.mu*r.N;
        const vt=(a.cy-b.cy)*nx-(a.cx-b.cx)*ny+at*a.cw-bt*b.cw;
        const ds=r.mu?Math.max(-limit,Math.min(limit,r.T+(vt-dn*(ia*an*at+ib*bn*bt))*r.mt))-r.T:0;
        r.T+=ds;
        const x=dn*nx-ds*ny,y=dn*ny+ds*nx;
        a.cx-=ma*x;a.cy-=ma*y;a.cw-=ia*(an*dn+at*ds);
        b.cx+=mb*x;b.cy+=mb*y;b.cw+=ib*(bn*dn+bt*ds);
        change=Math.max(change,Math.abs(dn),Math.abs(ds));
      }
      if(change<1e-5){sweeps++;break;}
    }
    let stored=0,loss=0;
    for(const r of rows){
      const {a,b,p,nx,ny,N,T}=r;
      r.fx=(nx*N-ny*T)/dt;r.fy=(ny*N+nx*T)/dt;
      force(a,p.x,p.y,-r.fx,-r.fy);force(b,p.x,p.y,r.fx,r.fy);
      stored+=.5*r.k*p.depth*p.depth;
      const vn=(a.cx-b.cx)*nx+(a.cy-b.cy)*ny+r.an*a.cw-r.bn*b.cw;
      const vt=(a.cy-b.cy)*nx-(a.cx-b.cx)*ny+r.at*a.cw-r.bt*b.cw;
      if(N>0)loss+=dt*r.c*vn*vn+T*vt;
    }
    return {sweeps,change,stored,loss,maxDepth};
  }
  return {rows,add,pair,edge,solve};
}
