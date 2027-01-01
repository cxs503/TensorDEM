// TensorDEM • SI • objective cohesive interfaces between touching polygon cells.
// All initial angles are zero. Each edge keeps its two material sides, including
// after rupture. Contacts between released cells are handled by polygon.mjs.
import {force} from './polygon.mjs';
export const version='tensordem.polygon-bonds-cpu/6';
const key=([x,y])=>Math.round(x*1e6)+','+Math.round(y*1e6);
const midpoint=(a,b)=>.5*(a+b);
export function lattice(cells,{h,modulus,strength,shear=1.35*strength,softening=1.65,damping=.18,Gc=null}){
  if(!cells.length||![h,modulus,strength,shear,softening,damping].every(Number.isFinite)||
    Math.min(h,modulus,strength,shear)<=0||softening<=1||damping<0)throw RangeError('invalid bond material');
  if(Gc!=null&&!(Number.isFinite(Gc)&&Gc>0))throw RangeError('fracture energy');
  const bonds=[],edges=new Map(),byId=new Map();
  for(const a of cells){
    if(byId.has(a.id)||a.angle!==0)throw RangeError('expected unique, unrotated cells');
    byId.set(a.id,a);a.links=[];a.adj=new Map();
    for(let i=0;i<a.ring.length;i++){
      const p=a.ring[i],q=a.ring[(i+1)%a.ring.length],u=key(p),v=key(q);
      const k=u<v?u+'|'+v:v+'|'+u;
      if(!edges.has(k)){edges.set(k,{a,p,q});continue;}
      const side=edges.get(k);
      if(!side||key(side.q)!==u||key(side.p)!==v)throw RangeError('invalid shared edge');
      edges.set(k,null);
      const b=side.a,x=q[0]-p[0],y=q[1]-p[1],length=Math.hypot(x,y);
      const nx=y/length,ny=-x/length;
      const span=(b.x-a.x)*nx+(b.y-a.y)*ny;
      if(!(span>0&&length>1e-6))throw RangeError('invalid tributary dimensions');
      const area=h*length,kn=modulus*area/span,kt=.4*kn,kr=kn*length**2/12;
      const m=1/(1/a.mass+1/b.mass),J=1/(1/a.inertia+1/b.inertia);
      const e={id:bonds.length,a,b,p,q,r:side.q,s:side.p,nx,ny,length,span,area,
        kn,kt,kr,cn:2*damping*Math.sqrt(kn*m),ct:2*damping*Math.sqrt(kt*m),cr:2*damping*Math.sqrt(kr*J),
        alive:true,damage:0,bending:0,peak:0,work:0,brokenAt:null};
      a.links.push(e);b.links.push(e);a.adj.set(b.id,e);b.adj.set(a.id,e);bonds.push(e);
    }
  }
  const g={cells,bonds,strength,shear,softening,components:0,broken:0,crackLength:0,work:0,
    secondary:0,spatialWork:0,damaged:0,stored:0,maxUtilization:0};
  if(Gc!=null)g.fracture={Gc,area_m2:0,surface_J:0,surplus_J:0,plate_J:0,blocked:0};
  components(g);
  return g;
}
function components(g){
  const seen=new Set(),todo=[];
  let count=0;
  for(const root of g.cells){
    if(seen.has(root))continue;
    count++;todo.push(root);seen.add(root);
    while(todo.length){
      const a=todo.pop();a.component=root.id;
      for(const e of a.links)if(e.alive){
        const b=e.a===a?e.b:e.a;
        if(!seen.has(b)){seen.add(b);todo.push(b);}
      }
    }
  }
  g.components=count;
}
// Unitless mixed-mode loading. Damage is a maximum-history variable, so
// unloading, crack closure and re-contact cannot restore lost cohesion.
// Strength and discrete Griffith gates. Trial energies are evaluated at
// fixed poses. Only an accepted cut consumes any elastic energy. The
// caller supplies the shared plate's stiffness loss in J for this cut.
function rupture(g,e,usage,U,plate,excluded=0){
  const z=g.fracture;
  if(!z)return usage>=g.softening?1:g.softening*(usage-1)/(usage*(g.softening-1));
  const surface=z.Gc*e.area,available=U-excluded+plate;
  if(!Number.isFinite(available)||!Number.isFinite(plate)||plate<0||!Number.isFinite(surface))
    throw RangeError('invalid fracture work');
  if(available<surface){z.blocked++;return 0;}
  z.surface_J+=surface;z.plate_J+=plate;z.area_m2+=e.area;
  z.surplus_J+=U+plate-surface;
  e.release={surface_J:surface,plate_J:plate,bond_J:U,excluded_J:excluded,surplus_J:U+plate-surface};
  return 1;
}
export function applyBonds(g,step,allowDamage=true,cutEnergy=null){
  const events=[];
  g.damaged=0;g.stored=0;g.maxUtilization=0;
  for(const e of g.bonds){
    if(!e.alive)continue;
    if(e.spatial){spatialBond(g,e,step,allowDamage,events);continue;}
    if(e.a.carrier&&e.a.carrier===e.b.carrier){e.bending=0;if(e.damage>0)g.damaged++;continue;}
    const {a,b,p,q,r,s,kn,kt,kr,area}=e;
    const ax=midpoint(p[0],q[0]),ay=midpoint(p[1],q[1]);
    const bx=midpoint(r[0],s[0]),by=midpoint(r[1],s[1]);
    const x=midpoint(ax,bx),y=midpoint(ay,by);
    const angle=midpoint(a.angle,b.angle),c=Math.cos(angle),t=Math.sin(angle);
    const nx=c*e.nx-t*e.ny,ny=t*e.nx+c*e.ny;
    const dn=(bx-ax)*nx+(by-ay)*ny,ds=(by-ay)*nx-(bx-ax)*ny,dr=b.angle-a.angle;
    const dx=b.vx-b.omega*(y-b.y)-a.vx+a.omega*(y-a.y);
    const dy=b.vy+b.omega*(x-b.x)-a.vy-a.omega*(x-a.x);
    const normal=kn*dn/area,rot=6*Math.abs(kr*dr)/(area*e.length);
    const tau=kt*ds/area,flex=e.bending;e.bending=0;
    const tension=Math.max(0,normal+rot+flex);
    const transverse=e.transverse??0;
    const qn=tension/g.strength,qs=(transverse?Math.hypot(tau,transverse):tau)/g.shear;
    const usage=Math.sqrt(qn*qn+qs*qs);
    g.maxUtilization=Math.max(g.maxUtilization,usage);
    const U=.5*(kn*Math.max(0,dn)**2+kt*ds**2+kr*dr**2);
    if(allowDamage&&(g.fracture||usage>e.peak)){
      e.peak=Math.max(e.peak,usage);
      if(usage>1){
        const d=rupture(g,e,usage,U,g.fracture&&cutEnergy?cutEnergy(e.id):0);
        const loss=(d-e.damage)*U;
        if(d>0&&e.damage===0)e.initiated=step;
        e.damage=d;e.work+=loss;g.work+=loss;
        if(d===1){
          e.alive=false;e.brokenAt=step;g.broken++;g.crackLength+=e.length;
          events.push({step,initiated:e.initiated,bond:e.id,cells:[a.id,b.id],length:e.length,
            ...(e.release?{release:e.release}:{}),normal,rotation:rot,shear:tau,...(transverse?{transverse}:{}),bending:flex,usage,work:e.work,
            cause:Math.abs(qs)>qn?'shear':flex>rot+Math.max(0,normal)?'flexure':'tension',
            faces:[[p.slice(),q.slice()],[r.slice(),s.slice()]]});
          continue;
        }
      }
    }
    if(e.damage>0)g.damaged++;
    const intact=1-e.damage;
    // Use unilateral polygon contact in parallel, before and after rupture.
    // The cohesive spring only carries tension. Rate terms use the
    // common midpoint, removing rigid spin from relative velocity.
    const fn=dn>0?intact*Math.max(0,kn*dn+e.cn*(dx*nx+dy*ny)):0;
    const ft=intact*(kt*ds+e.ct*(dy*nx-dx*ny));
    const couple=intact*(kr*dr+e.cr*(b.omega-a.omega));
    const fx=fn*nx-ft*ny,fy=fn*ny+ft*nx;
    force(a,x,y,fx,fy);force(b,x,y,-fx,-fy);
    a.mz+=couple;b.mz-=couple;
    g.stored+=intact*U;
  }
  if(events.length)components(g);
  return events;
}

// Promote a surviving planar seam ONCE after both prisms are seated.
// Four corresponding material points on each face share a reference
// rectangle. Its world location follows the mean of the two edge centres.
// The default reference is stress free. Capture BEFORE activating or
// moving either prism to transfer the in-plane elastic wrench instead.
export function capturePlanar(e){
  const {a,b,p,q,r,s,kn,kt,kr,damage}=e;
  if(!e.alive||e.spatial||a.solid||b.solid)throw RangeError('expected live planar seam');
  const angle=midpoint(a.angle,b.angle),c=Math.cos(angle),t=Math.sin(angle);
  const nx=c*e.nx-t*e.ny,ny=t*e.nx+c*e.ny;
  const x=midpoint(r[0],s[0])-midpoint(p[0],q[0]);
  const y=midpoint(r[1],s[1])-midpoint(p[1],q[1]);
  const opening=Math.max(0,x*nx+y*ny),slip=y*nx-x*ny,yaw=b.angle-a.angle;
  if(!Number.isFinite(opening+slip+yaw))throw RangeError('nonfinite strain');
  const intact=1-damage;
  const before_J=.5*intact*(kn*opening**2+kt*slip**2+kr*yaw**2);
  // Spatial traction uses kn also in shear. Matching force costs less
  // energy than matching strain. Record that difference outside damage.
  const removed_J=.5*intact*kt*(1-kt/kn)*slip**2;
  return Object.freeze({edge:e,damage,opening,slip,yaw,before_J,removed_J});
}
const dot=(p,q)=>p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
const local=(b,p)=>b.solid.R.map(u=>dot(u,p));
const world=({solid:{R}},[x,y,z])=>[0,1,2].map(i=>x*R[0][i]+y*R[1][i]+z*R[2][i]);
const add=(p,q,k=1)=>[p[0]+k*q[0],p[1]+k*q[1],p[2]+k*q[2]];
const scale=(p,k)=>[p[0]*k,p[1]*k,p[2]*k];
const cross=([x,y,z],[u,v,w])=>[y*w-z*v,z*u-x*w,x*v-y*u];
const centre=b=>[b.x,b.y,b.z];
const velocity=(b,r)=>add([b.vx,b.vy,b.vz],cross([b.wx,b.wy,b.omega],r));
function load(b,r,F){
  const M=cross(r,F);
  b.fx+=F[0];b.fy+=F[1];b.fz+=F[2];b.mx+=M[0];b.my+=M[1];b.mz+=M[2];
}
export function bindSpatial(e,pre=null,bend=null){
  const {a,b,p,q,r,s}=e,h=e.area/e.length;
  if(!e.alive||e.spatial||[a,b].some(v=>!v.solid||v.carrier||Math.abs(v.solid.h-h)>1e-9))
    throw RangeError('expected live seam between two independent prisms of matching thickness');
  const face=(v,u,w)=>{
    const i=v.ring.indexOf(u),j=v.ring.indexOf(w);
    return scale(add(add(v.upper[i],v.lower[i]),add(v.upper[j],v.lower[j])),.25);
  };
  const mid=scale(add(face(a,p,q),face(b,r,s)),.5);
  const unit=v=>{
    const n=Math.sqrt(dot(v,v));
    if(!(n>1e-8))throw RangeError('incompatible reference frames');
    return scale(v,1/n);
  };
  const normal=v=>world(v,[e.nx,e.ny,0]);
  const n=unit(add(normal(a),normal(b)));
  const t=unit(cross(add(a.solid.R[2],b.solid.R[2]),n)),z=cross(n,t);
  const side=v=>[add(mid,centre(v),-1),scale(t,e.length/2),scale(z,h/2),n].map(p=>local(v,p));
  const j={a:side(a),b:side(b),angle:0,usage:0,opening:0,slip:0,work:0};
  if(pre){
    const {edge,damage,opening,slip,yaw,before_J,removed_J}=pre;
    if(edge!==e||damage!==e.damage||![opening,slip,yaw,before_J,removed_J].every(Number.isFinite))
      throw RangeError('incompatible seam history');
    // Split offsets symmetrically so both witnesses and their moment
    // arms stay centred on the seated face. The linear normal gradient
    // integrates to kn L² yaw/12 about the thickness direction.
    const gap=add(scale(n,opening),t,slip*e.kt/e.kn);
    const gradient=scale(n,-yaw*e.length/2);
    for(const [v,w,k] of [[a,j.a,-.5],[b,j.b,.5]]){
      w[0]=add(w[0],local(v,gap),k);
      w[1]=add(w[1],local(v,gradient),k);
    }
    const intact=1-damage;
    j.transfer={before_J,after_J:before_J-removed_J,removed_J,
      tension_N:intact*e.kn*opening,shear_N:intact*e.kt*slip,yaw_Nm:intact*e.kr*yaw};
  }
  if(bend?.vertical!==undefined){
    const {vertical,energy}=bend,k=(1-e.damage)*e.kn;
    if(!pre||![energy,vertical].every(Number.isFinite)||Math.abs(.5*k*vertical**2-energy)>1e-7+1e-12*energy)
      throw RangeError('invalid transverse history');
    j.a[0]=add(j.a[0],local(a,z),-.5*vertical);
    j.b[0]=add(j.b[0],local(b,z),.5*vertical);
    const gap=add(add(centre(b),world(b,j.b[0])),add(centre(a),world(a,j.a[0])),-1);
    j.transfer.vertical_J=.5*k*dot(gap,z)**2;
  }else if(bend){
    // Convert a surviving internal flexural mode to an energy-equivalent
    // linear opening through the thickness. Its cross terms with both
    // the mean jump and the length gradient integrate to zero.
    const {angle,energy}=bend,stiffness=(1-e.damage)*e.kn;
    if(!pre||!(stiffness>0&&energy>=0)||!Number.isFinite(energy)||!Number.isFinite(angle)||
        (energy>0&&!angle))throw RangeError('invalid bending history');
    const dz=scale(n,Math.sign(angle)*Math.sqrt(6*energy/stiffness));
    j.a[2]=add(j.a[2],local(a,dz),-.5);
    j.b[2]=add(j.b[2],local(b,dz),.5);
    const measured=add(world(b,j.b[2]),world(a,j.a[2]),-1);
    j.transfer.bending_J=stiffness*dot(measured,measured)/6;
  }
  e.spatial=j;
  e.bending=0;
}
function spatialBond(g,e,step,allowDamage,events){
  const {a,b,spatial:j,kn}=e;
  const [A,T,Z,N]=j.a.map(v=>world(a,v)),[B,U,W,M]=j.b.map(v=>world(b,v));
  const d=add(centre(b),centre(a),-1),gap=add(add(d,B),A,-1);
  const dt=add(U,T,-1),dz=add(W,Z,-1);
  const avg=add(N,M),size=Math.sqrt(dot(avg,avg)),n=size>1e-9?scale(avg,1/size):N;
  const pa=kn/e.area,normal=pa*dot(gap,n),rot=pa*Math.abs(dot(dt,n)),flex=pa*Math.abs(dot(dz,n));
  const za=j.transfer?.bending_J?a.solid.R[2]:Z,zb=j.transfer?.bending_J?b.solid.R[2]:W;
  j.angle=Math.acos(Math.max(-1,Math.min(1,dot(za,zb)/Math.sqrt(dot(za,za)*dot(zb,zb)))));
  // Corner extrema of the convex mixed-mode failure envelope.
  let usage=0,shear=0,cause='tension';
  j.opening=j.slip=0;
  for(const u of [-1,1])for(const v of [-1,1]){
    const delta=add(add(gap,dt,u),dz,v),dn=dot(delta,n);
    const ds=Math.sqrt(Math.max(0,dot(delta,delta)-dn*dn));
    j.opening=Math.max(j.opening,dn);j.slip=Math.max(j.slip,ds);
    const qn=pa*Math.max(0,dn)/g.strength,qs=pa*ds/g.shear,value=Math.hypot(qn,qs);
    if(value>usage){
      usage=value;shear=ds*pa;
      cause=qs>qn?'shear':flex>rot+Math.max(0,normal)?'flexure':'tension';
    }
  }
  j.usage=usage;g.maxUtilization=Math.max(g.maxUtilization,usage);
  // Exact integral of the squared affine gap over the rectangle.
  const energy=.5*kn*(dot(gap,gap)+(dot(dt,dt)+dot(dz,dz))/3);
  if(allowDamage&&(g.fracture||usage>e.peak)){
    e.peak=Math.max(e.peak,usage);
    if(usage>1){
      // Do not fund a crack from uniform normal compression.
      const damage=rupture(g,e,usage,energy,0,.5*kn*Math.min(0,dot(gap,n))**2);
      if(damage>0&&!e.damage)e.initiated=step;
      const loss=(damage-e.damage)*energy;
      e.damage=damage;j.work+=loss;g.spatialWork+=loss;
      if(damage===1){
        e.alive=false;e.brokenAt=step;g.broken++;g.secondary++;g.crackLength+=e.length;
        const face=(body,points)=>points.map(p=>body.upper[body.ring.indexOf(p)].slice());
        events.push({step,initiated:e.initiated,bond:e.id,cells:[a.id,b.id],length:e.length,
          ...(e.release?{release:e.release}:{}),normal,rotation:rot,shear,bending:flex,usage,work:e.work+j.work,cause,secondary:true,
          angle_rad:j.angle,opening_m:j.opening,slip_m:j.slip,
          faces:[face(a,[e.p,e.q]),face(b,[e.r,e.s])]});
        return;
      }
    }
  }
  if(e.damage>0)g.damaged++;
  const intact=1-e.damage;
  g.stored+=intact*energy;
  // 2x2 Gauss integration. Equal opposite forces at a shared witness
  // retain angular momentum. Common spin produces no viscous work.
  const k=1/Math.sqrt(3);
  for(const u of [-k,k])for(const v of [-k,k]){
    const delta=add(add(gap,dt,u),dz,v);
    const ra=add(add(add(A,T,u),Z,v),delta,.5),rb=add(ra,d,-1);
    const dv=add(velocity(b,rb),velocity(a,ra),-1);
    const f=scale(add(scale(delta,kn),dv,e.cn),intact/4);
    load(a,ra,f);load(b,rb,scale(f,-1));
  }
}
