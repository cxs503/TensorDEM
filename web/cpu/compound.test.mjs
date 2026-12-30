import test from 'node:test';
import assert from 'node:assert/strict';
import {body,transform} from './polygon.mjs';
import {compound,buoyancy,advancePrism,gather,polyhedron,intersect,activate} from './prism.mjs';
import {contacts} from './contact.mjs';
import {lattice,applyBonds} from './bonds.mjs';
const rect=(id,x,y,w=2)=>body(id,[[x,y],[x+w,y],[x+w,y+2],[x,y+2]],450);
const near=(x,y,t=1e-8)=>assert.ok(Math.abs(x-y)<t,JSON.stringify([x,y]));
function momentum(parts){
  return parts.reduce((s,b)=>{
    s[0]+=b.vx*b.mass;s[1]+=b.vy*b.mass;
    s[2]+=(b.solid?.L[2]??b.inertia*b.omega)+b.mass*(b.x*b.vy-b.y*b.vx);
    return s;
  },[0,0,0]);
}
test('rigid projection preserves momentum, inertia, individual faces and wet equilibrium',()=>{
  const a=rect(1,-2,-1),b=rect(2,0,-1),parts=[a,b],p=momentum(parts);
  const group=compound(parts,.5,1000);
  near(group.mass,3600);near(group.inertia,6000);
  near(group.solid.xx,3600*(4+.25)/12);near(group.solid.yy,3600*(16+.25)/12);
  near(group.solid.xy,0);near(group.projectionLoss,0);
  for(const cell of parts)buoyancy(cell);
  gather(group);near(group.fz,0);near(group.mx,0);near(group.my,0);
  advancePrism(group,.001);momentum(parts).forEach((v,i)=>near(v,p[i]));
  near(b.upper[0][0],0);near(b.upper[0][2],.05);
});
test('rotated cells and asymmetric mass preserve rigid twist and world angular momentum',()=>{
  const parts=[rect(1,0,0,3),rect(2,4,1)];
  for(const b of parts){
    b.angle=b.id*.23;transform(b);b.vx=b.id;b.vy=-1;b.omega=-.2*b.id;
  }
  const before=momentum(parts),shape=structuredClone(parts.map(b=>b.ring));
  const group=compound(parts,.5,1000);
  assert.ok(group.projectionLoss>0);
  momentum(parts).forEach((v,i)=>near(v,before[i]));
  for(const [i,b] of parts.entries())for(const [j,p] of b.ring.entries())p.forEach((v,k)=>near(v,shape[i][j][k]));
  const gap=()=>Math.hypot(...parts[0].upper[1].map((v,i)=>v-parts[1].upper[2][i]));
  const d=gap();
  parts[0].fz=100;parts[0].mx=1;
  gather(group);near(group.fz,100);near(group.my,-(parts[0].x-group.x)*100);
  near(group.mx,1+(parts[0].y-group.y)*100);
  for(let i=0;i<100;i++)advancePrism(group,.0025);
  near(gap(),d);
  momentum(parts).forEach((v,i)=>near(v,before[i]));
});
test('composite uses separate convex SAT cells and a shared reaction',()=>{
  const a=rect(1,0,0),b=rect(2,2,0),c=rect(3,0,2),parts=[a,b,c],graph=lattice(parts,{h:.5,modulus:1e7,strength:1e4});
  const group=compound(parts,.5,1000),wall=rect(4,2.1,2.1,1);
  activate(wall,.5,1000);
  const shape=b=>polyhedron(b.upper,b.lower);
  for(const p of parts)assert.equal(intersect(shape(p),shape(wall)),null);
  group.vx=1;
  const solver=contacts(.001);
  solver.add(group,wall,{x:4,y:1,z:0,nx:1,ny:0,nz:0,depth:.002});
  solver.solve();assert.ok(group.fx<0);near(group.fx+wall.fx,0);
  near(group.mz+wall.mz-group.y*group.fx-wall.y*wall.fx,0);
  advancePrism(group,.001);
  graph.bonds[0].bending=1e9;
  assert.deepEqual(applyBonds(graph,1),[]);
  assert.ok(parts.every(p=>!p.fx&&!p.fy&&!p.mz));
});
test('reject chained, fixed, duplicate or mixed-density members before activating',()=>{
  const p=rect(1,0,0),q=rect(2,2,0);
  q.fixed=true;
  for(const cells of [[p],[p,p],[p,q]])assert.throws(()=>compound(cells,.5,1000));
  q.fixed=false;q.density=400;assert.throws(()=>compound([p,q],.5,1000));assert.ok(!p.solid);
});
test('free-fall trajectory of two linked cells converges at first order',()=>{
  for(const dt of [.01,.005,.0025]){
    const parts=[rect(1,0,0),rect(2,2,0)];
    const b=compound(parts,.5,1000),z=b.z,g=9.81;
    for(let j=0;j<Math.round(1/dt);j++){
      for(const p of parts)p.fz=-p.mass*g;
      gather(b);advancePrism(b,dt);
    }
    near(b.vz,-g);near(b.tilt,0);
    near(Math.abs(b.z-z+.5*g),.5*g*dt);
    for(const p of parts)near(p.z,b.z);
  }
});
