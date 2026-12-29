// Backward Euler unilateral Kelvin-Voigt contacts, sequential impulses.
// Input: pre-step poses and external forces. Output: contact forces added
// at common world witnesses. Advance once with polygon.advance afterwards.
import {force,overlap} from './polygon.mjs';
export const version='tensordem.contact-cpu/1';
const eps=1e-9;
export function contacts(dt,{stiffness=1e8,damping=.8,iterations=8,history=new Map()}={}){
  if(![dt,stiffness,damping].every(Number.isFinite)||!(dt>0&&stiffness>0&&damping>=0&&Number.isInteger(iterations)&&iterations>0))
    throw RangeError('invalid contact settings');
  const rows=[];
  let maxDepth=0;
  function add(a,b,p,mu=0,weight=1,key=null){
    if(a.fixed&&b.fixed)return;
    const {nx,ny,x,y,depth}=p;
    if(!(depth>=0&&mu>=0&&weight>0&&Number.isFinite(x+y+depth+mu+weight)&&Math.abs(nx*nx+ny*ny+(p.nz??0)**2-1)<1e-6))throw RangeError('invalid contact');
    const ax=x-a.x,ay=y-a.y,bx=x-b.x,by=y-b.y;
    const an=ax*ny-ay*nx,bn=bx*ny-by*nx,at=ax*nx+ay*ny,bt=bx*nx+by*ny;
    const ma=a.fixed?0:1/a.mass,mb=b.fixed?0:1/b.mass,ia=a.fixed?0:1/a.inertia,ib=b.fixed?0:1/b.inertia;
    const A=p.nz==null?null:arm(a,p),B=A?arm(b,p):null;
    const inv=A?A.effective+B.effective:ma+mb+ia*an*an+ib*bn*bn;
    if(!(inv>0))return;
    if(A&&(mu!==0||!Number.isFinite(p.z)))throw RangeError('spatial rows require z and zero friction');
    const k=weight*stiffness,c=2*damping*Math.sqrt(k/inv);
    // A SAT feature change must not create spring energy. At most reuse the
    // previous elastic compression for this material pair, and discard it
    // across gaps. New compression is charged by the solved closing speed.
    key??=a.id<b.id?a.id+','+b.id:b.id+','+a.id;
    const saved=history.get(key);
    const elastic=Math.min(depth,saved?saved/Math.sqrt(k):0);
    const soft=1/(dt*(c+dt*k)),bias=k*elastic/(c+dt*k);
    maxDepth=Math.max(maxDepth,depth);
    const r={a,b,p,A,B,key,elastic,ma,mb,ia,ib,an,bn,at,bt,nx,ny,mu,k,c,soft,bias,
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
      add(a,b,{x:(l[0]+h[0])*.5,y:(l[1]+h[1])*.5,nx:u,ny:v,depth},0,.5,2*e.id+i);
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
    for(const r of rows)if(r.A){r.A.init(dt);r.B.init(dt);}
    let change=0,sweeps=0;
    for(;sweeps<iterations&&rows.length;sweeps++){
      change=0;
      for(const r of rows){
        if(r.A){
          const dn=Math.max(-r.N,(r.A.speed()-r.B.speed()+r.bias-r.soft*r.N)*r.mn);
          r.N+=dn;r.A.apply(-dn);r.B.apply(dn);
          change=Math.max(change,Math.abs(dn));continue;
        }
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
    let stored=0,loss=0,defect=0;
    history.clear();
    for(const r of rows){
      const {a,b,p,nx,ny,N,T}=r;
      r.fx=(nx*N-ny*T)/dt;r.fy=(ny*N+nx*T)/dt;
      force(a,p.x,p.y,-r.fx,-r.fy);force(b,p.x,p.y,r.fx,r.fy);

      if(r.A){r.A.transfer(-N/dt);r.B.transfer(N/dt);}
      const vn=r.A?r.A.speed()-r.B.speed():(a.cx-b.cx)*nx+(a.cy-b.cy)*ny+r.an*a.cw-r.bn*b.cw;
      const vt=(a.cy-b.cy)*nx-(a.cx-b.cx)*ny+r.at*a.cw-r.bt*b.cw;
      const end=Math.max(0,r.elastic+dt*vn);
      if(end>0)history.set(r.key,end*Math.sqrt(r.k));
      stored+=.5*r.k*end*end;
      const dissipated=N*vn+T*vt+.5*r.k*(r.elastic*r.elastic-end*end);
      if(dissipated<0)defect-=dissipated;
      else loss+=dissipated;
    }
    return {sweeps,change,stored,loss,defect,maxDepth};
  }
  return {rows,add,pair,edge,solve};
}

// Optional spatial normal. An unconstrained body supplies inverseMoment(M)
// in the world frame. Planar bodies transfer out-of-plane reaction to their
// support. The same projected iteration handles both contact types.
function arm(b,p){
  const x=p.x-b.x,y=p.y-b.y,z=p.z-(b.z??0);
  const N=[p.nx,p.ny,p.nz],M=[y*p.nz-z*p.ny,z*p.nx-x*p.nz,x*p.ny-y*p.nx];
  const free=!!b.inverseMoment,inv=b.fixed?0:1/b.mass;
  const w=b.fixed?[0,0,0]:free?b.inverseMoment(M):[0,0,M[2]/b.inertia];
  return {b,N,M,w,free,inv,
    effective:inv*(free?1:1-p.nz*p.nz)+w[0]*M[0]+w[1]*M[1]+w[2]*M[2],
    init(dt){
      if(!free)return;
      const dw=b.inverseMoment([b.mx,b.my,b.mz]);
      b.cxw=b.wx+dw[0]*dt;b.cyw=b.wy+dw[1]*dt;b.cw=b.omega+dw[2]*dt;b.cz=b.vz+dt*b.fz*inv;
    },
    speed(){
      return b.cx*N[0]+b.cy*N[1]+b.cw*M[2]+(free?b.cz*N[2]+b.cxw*M[0]+b.cyw*M[1]:0);
    },
    apply(j){
      b.cx+=inv*j*N[0];b.cy+=inv*j*N[1];b.cw+=j*w[2];
      if(free){b.cz+=inv*j*N[2];b.cxw+=j*w[0];b.cyw+=j*w[1];}
    },
    transfer(f){
      if(free){b.fz+=f*N[2];b.mx+=f*M[0];b.my+=f*M[1];}
    }
  };
}
