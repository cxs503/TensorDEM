// TensorDEM • SI • objective cohesive interfaces between touching polygon cells.
// All initial angles are zero. Each edge keeps its two material sides, including
// after rupture. Contacts between released cells are handled by polygon.mjs.
import {force} from './polygon.mjs';
export const version='tensordem.polygon-bonds-cpu/2';
const key=([x,y])=>Math.round(x*1e6)+','+Math.round(y*1e6);
const midpoint=(a,b)=>.5*(a+b);
export function lattice(cells,{h,modulus,strength,shear=1.35*strength,softening=1.65,damping=.18}){
  if(!cells.length||![h,modulus,strength,shear,softening,damping].every(Number.isFinite)||
    Math.min(h,modulus,strength,shear)<=0||softening<=1||damping<0)throw RangeError('invalid bond material');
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
    damaged:0,stored:0,maxUtilization:0};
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
export function applyBonds(g,step,allowDamage=true){
  const events=[];
  g.damaged=0;g.stored=0;g.maxUtilization=0;
  for(const e of g.bonds){
    if(!e.alive)continue;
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
    const qn=tension/g.strength,qs=tau/g.shear;
    const usage=Math.sqrt(qn*qn+qs*qs);
    g.maxUtilization=Math.max(g.maxUtilization,usage);
    const U=.5*(kn*Math.max(0,dn)**2+kt*ds**2+kr*dr**2);
    if(allowDamage&&usage>e.peak){
      e.peak=usage;
      if(usage>1){
        const d=usage>=g.softening?1:g.softening*(usage-1)/(usage*(g.softening-1));
        const loss=(d-e.damage)*U;
        if(e.damage===0)e.initiated=step;
        e.damage=d;e.work+=loss;g.work+=loss;
        if(d===1){
          e.alive=false;e.brokenAt=step;g.broken++;g.crackLength+=e.length;
          events.push({step,initiated:e.initiated,bond:e.id,cells:[a.id,b.id],length:e.length,
            normal,rotation:rot,shear:tau,bending:flex,usage,work:e.work,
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
