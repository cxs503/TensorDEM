// Backward Euler unilateral Kelvin-Voigt contacts, sequential impulses.
// Input: pre-step poses and external forces. Output: contact forces added
// at common world witnesses. Advance once with polygon.advance afterwards.
import {force,overlap} from './polygon.mjs';
export const version='tensordem.contact-cpu/6';
const eps=1e-9;
export function contacts(dt,{stiffness=1e8,damping=.8,iterations=8,history=new Map(),pool=null,travel=null}={}){
  if(![dt,stiffness,damping].every(Number.isFinite)||!(dt>0&&stiffness>0&&damping>=0&&Number.isInteger(iterations)&&iterations>0))
    throw RangeError('invalid contact settings');
  if(travel!=null&&(!Number.isFinite(travel)||travel<0))throw RangeError('contact travel');
  const rows=[];
  let maxDepth=0;
  // Opt-in scratch storage. Rows and edge witnesses expire at the next step.
  function add(a,b,p,mu=0,weight=1,key=null,port=null,stop=travel){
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
    // Optional scalar elastic response at endpoint A. Rigid motion is
    // already accounted for above. Keep the material damping law unchanged.
    if(port&&(!A||!Number.isFinite(port.effective)||port.effective<0||
       typeof port.apply!=='function'||typeof port.speed!=='function'))throw RangeError('elastic port');
    if(stop!=null&&(!Number.isFinite(stop)||stop<0))throw RangeError('contact travel');
    const k=weight*stiffness,c=2*damping*Math.sqrt(k/inv);
    // A SAT feature change must not create spring energy. At most reuse the
    // previous elastic compression for this material pair, and discard it
    // across gaps. New compression is charged by the solved closing speed.
    key??=a.id<b.id?a.id+','+b.id:b.id+','+a.id;
    const saved=history.get(key);
    const elastic=Math.min(depth,saved?saved/Math.sqrt(k):0);
    const soft=1/(dt*(c+dt*k)),bias=k*elastic/(c+dt*k);
    maxDepth=Math.max(maxDepth,depth);
    const i=rows.length;
    let r=pool?.[i];
    if(!r){
      r={a,b,p,A,B,key,elastic,ma,mb,ia,ib,an,bn,at,bt,nx,ny,mu,k,c,soft,bias,
        mn:0,mt:0,N:0,T:0,fx:0,fy:0,plan:null,ratio:0,flex:0,witness:null};
      if(pool)pool[i]=r;
    }else{
      r.a=a;r.b=b;r.p=p;r.A=A;r.B=B;r.key=key;r.elastic=elastic;
      r.ma=ma;r.mb=mb;r.ia=ia;r.ib=ib;r.an=an;r.bn=bn;r.at=at;r.bt=bt;
      r.nx=nx;r.ny=ny;r.mu=mu;r.k=k;r.c=c;r.soft=soft;r.bias=bias;
      r.N=r.T=r.fx=r.fy=r.ratio=r.flex=0;r.plan=null;
    }
    r.port=port;
    r.limit=stop==null?Infinity:Math.max(0,stop-depth)/dt;
    r.hard=stop==null?0:1/(inv+(port?.effective??0));
    r.mn=1/(inv+soft+(port?.effective??0));r.mt=1/(ma+mb+ia*at*at+ib*bt*bt);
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
      const w=pool?.[rows.length]?.witness??{x:0,y:0,nx:0,ny:0,depth:0};
      w.x=(l[0]+h[0])*.5;w.y=(l[1]+h[1])*.5;w.nx=u;w.ny=v;w.depth=depth;
      const row=add(a,b,w,0,.5,2*e.id+i);
      if(pool&&row)row.witness=w;
    }
  }
  function pair(a,b,mu=.18){
    if(a.fixed&&b.fixed)return;
    const p=overlap(a,b);
    if(p&&p.depth>eps)return add(a,b,p,mu);
  }
  function solve(){
    const large=pool&&rows.length>=32;
    if(!large){
      for(const r of rows){predict(r.a,dt);predict(r.b,dt);}
      for(const r of rows)if(r.A){r.A.init(dt);r.B.init(dt);}
    }
    let change=0,sweeps=0;
    if(large)({change,sweeps}=packed(rows,iterations,pool,dt));
    else for(;sweeps<iterations&&rows.length;sweeps++){
      change=0;
      for(const r of rows)change=Math.max(change,iterate(r));
      if(change<1e-5){sweeps++;break;}
    }
    let stored=0,loss=0,defect=0;
    history.clear();
    for(const r of rows){
      const {a,b,p,nx,ny,N,T}=r;
      r.fx=(nx*N-ny*T)/dt;r.fy=(ny*N+nx*T)/dt;
      force(a,p.x,p.y,-r.fx,-r.fy);force(b,p.x,p.y,r.fx,r.fy);

      if(r.A){r.A.transfer(-N/dt);r.B.transfer(N/dt);}
      const vn=r.A?r.A.speed()-r.B.speed()+(r.port?r.port.speed():0):(a.cx-b.cx)*nx+(a.cy-b.cy)*ny+r.an*a.cw-r.bn*b.cw;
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

function iterate(r){
  if(r.A){
    const vn=r.A.speed()-r.B.speed()+(r.port?r.port.speed():0);
    // Optional parallel unilateral stop at a finite compression.
    // It only arrests further closure. No separation energy is supplied.
    let dn=Math.max(-r.N,(vn+r.bias-r.soft*r.N)*r.mn);
    if(r.hard)dn=Math.max(dn,(vn-r.limit)*r.hard);
    r.N+=dn;r.A.apply(-dn);r.B.apply(dn);if(r.port)r.port.apply(-dn);
    return Math.abs(dn);
  }
  const {a,b,nx,ny,an,bn,at,bt,ma,mb,ia,ib}=r;
  const vn=(a.cx-b.cx)*nx+(a.cy-b.cy)*ny+an*a.cw-bn*b.cw;
  let dn=Math.max(-r.N,(vn+r.bias-r.soft*r.N)*r.mn);
  if(r.hard)dn=Math.max(dn,(vn-r.limit)*r.hard);
  r.N+=dn;
  const limit=r.mu*r.N;
  const vt=(a.cy-b.cy)*nx-(a.cx-b.cx)*ny+at*a.cw-bt*b.cw;
  const ds=r.mu?Math.max(-limit,Math.min(limit,r.T+(vt-dn*(ia*an*at+ib*bn*bt))*r.mt))-r.T:0;
  r.T+=ds;
  const x=dn*nx-ds*ny,y=dn*ny+ds*nx;
  a.cx-=ma*x;a.cy-=ma*y;a.cw-=ia*(an*dn+at*ds);
  b.cx+=mb*x;b.cy+=mb*y;b.cw+=ib*(bn*dn+bt*ds);
  return Math.max(Math.abs(dn),Math.abs(ds));
}
// Large systems use the same projected Gauss-Seidel order. Pack normal-only
// planar rows once per step. Mixed spatial/friction rows stay in place and
// exchange their two endpoint velocities with the packed state.
function predict(b,dt){
  b.cx=b.fixed?0:b.vx+dt*b.fx/b.mass;
  b.cy=b.fixed?0:b.vy+dt*b.fy/b.mass;
  b.cw=b.fixed?0:b.omega+dt*b.mz/b.inertia;
}
function packed(rows,iterations,pool,dt){
  const stride=16;
  if(!pool.scratch||pool.scratch.length<stride*rows.length){
    pool.scratch=new Float64Array(stride*rows.length*2);
    pool.speed=new Float64Array(12*rows.length);
  }
  const q=pool.scratch,u=pool.speed,ids=pool.indices??=new WeakMap();
  // Initialize each unique endpoint once. Clear the strong references at
  // the end of the solve, so a changing body set does not grow this cache.
  const bodies=pool.endpoints??=[];bodies.length=0;
  function slot(b){
    let i=ids.get(b);
    if(i!==undefined&&bodies[i]===b)return 3*i;
    i=bodies.length;ids.set(b,i);bodies.push(b);predict(b,dt);
    put(3*i,b);return 3*i;
  }
  function put(i,b){u[i]=b.cx;u[i+1]=b.cy;u[i+2]=b.cw;}
  function get(i,b){b.cx=u[i];b.cy=u[i+1];b.cw=u[i+2];}
  for(let j=0,k=0;j<rows.length;j++,k+=stride){
    const r=rows[j];
    q[k]=slot(r.a);q[k+1]=slot(r.b);q[k+2]=r.nx;q[k+3]=r.ny;
    if(r.A){
      // Spatial inertia can couple off-axis torque into yaw. Refresh the
      // packed predictor before the first sweep reads it.
      r.A.init(dt);r.B.init(dt);put(q[k],r.a);put(q[k+1],r.b);
    }
    q[k+4]=r.an;q[k+5]=r.bn;q[k+6]=r.ma;q[k+7]=r.mb;
    q[k+8]=r.ia;q[k+9]=r.ib;q[k+10]=r.bias;q[k+11]=r.soft;
    q[k+12]=r.A||r.mu?0:r.mn;q[k+13]=0;q[k+14]=r.limit;q[k+15]=r.hard;
  }
  let change=0,sweeps=0;
  for(;sweeps<iterations;sweeps++){
    change=0;
    for(let j=0,k=0;j<rows.length;j++,k+=stride){
      const a=q[k],b=q[k+1],mn=q[k+12];
      if(!mn){
        const r=rows[j];
        get(a,r.a);get(b,r.b);change=Math.max(change,iterate(r));
        put(a,r.a);put(b,r.b);continue;
      }
      const nx=q[k+2],ny=q[k+3],an=q[k+4],bn=q[k+5],N=q[k+13];
      const vn=(u[a]-u[b])*nx+(u[a+1]-u[b+1])*ny+an*u[a+2]-bn*u[b+2];
      let dn=Math.max(-N,(vn+q[k+10]-q[k+11]*N)*mn);
      if(q[k+15])dn=Math.max(dn,(vn-q[k+14])*q[k+15]);
      q[k+13]+=dn;
      const x=dn*nx,y=dn*ny;
      u[a]-=q[k+6]*x;u[a+1]-=q[k+6]*y;u[a+2]-=q[k+8]*(an*dn);
      u[b]+=q[k+7]*x;u[b+1]+=q[k+7]*y;u[b+2]+=q[k+9]*(bn*dn);
      change=Math.max(change,Math.abs(dn));
    }
    if(change<1e-5){sweeps++;break;}
  }
  for(let i=0;i<bodies.length;i++)get(3*i,bodies[i]);
  bodies.length=0;
  for(let j=0,k=0;j<rows.length;j++,k+=stride)if(q[k+12])rows[j].N=q[k+13];
  return {change,sweeps};
}
