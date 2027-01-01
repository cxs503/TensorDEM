import {test} from 'node:test';
import assert from 'node:assert/strict';
import {body,transform} from './polygon.mjs';
import {activate,attitude,advancePrism,intersect,polyhedron} from './prism.mjs';
import {lattice,applyBonds,bindSpatial,capturePlanar} from './bonds.mjs';
const h=.5,modulus=2e7,props={h,modulus,strength:2e5,softening:2};
const close=(x,y,tol=1e-7)=>assert.ok(Math.abs(x-y)<tol,x+' vs '+y);
function pair(damping=0){
  const box=x=>body(x,[[x,0],[x+1,0],[x+1,1],[x,1]],450);
  const a=box(0),b=box(1),g=lattice([a,b],{...props,damping}),e=g.bonds[0];
  assert.throws(()=>bindSpatial(e));
  for(const v of [a,b])activate(v,h,1000);
  bindSpatial(e);assert.throws(()=>bindSpatial(e));
  return {a,b,g,e};
}
function bend(b,q){
  b.solid.R=attitude(0,0,q);
  b.x=1+.5*Math.cos(q);b.z=h/2-.45-.5*Math.sin(q);
}
test('3D seam matches EI/span pure bending moment and energy about the edge',()=>{
  const {a,b,g,e}=pair(),q=.01,K=modulus*h**3/12;
  bend(b,q);
  assert.deepEqual(applyBonds(g,1),[]);
  close(e.spatial.angle,q);close(g.stored,K*(1-Math.cos(q)));
  close(b.my,-K*Math.sin(q));close(a.my,-b.my);
  for(const v of [a.fx,a.fy,a.fz,a.mx,a.mz])close(v,0);
  close(e.spatial.opening,h*Math.sin(q/2));
});
test('spatial damage is irreversible and one broken seam gives two contactable bodies',()=>{
  const {b,g,e,a}=pair();
  b.x+=.015;
  applyBonds(g,1,false);close(g.spatialWork,0);close(e.peak,0);
  applyBonds(g,2);close(e.damage,2/3);close(g.spatialWork,750);
  b.x-=.013;applyBonds(g,3);close(e.damage,2/3);close(g.spatialWork,750);
  b.x+=.021;
  const [event]=applyBonds(g,4);
  assert.equal(event.cause,'tension');assert.equal(event.initiated,2);
  assert.equal(event.secondary,true);assert.equal(g.secondary,1);
  assert.equal(g.components,2);close(g.work,0);close(g.spatialWork,event.work);
  b.x=1.49;
  for(const v of [a,b])advancePrism(v,0);
  const volume=v=>polyhedron(v.upper,v.lower);
  close(intersect(volume(a),volume(b)).depth,.01);
  assert.deepEqual(applyBonds(g,5),[]);assert.equal(e.damage,1);
});
test('rigid tilt and spin are objective, off-axis load balances and damping dissipates',()=>{
  const {a,b,g}=pair(.25),R=attitude(.51,.37,-.42);
  for(const [v,d] of [[a,-.5],[b,.5]]){
    v.solid.R=R;v.x=3+d*R[0][0];v.y=-4+d*R[0][1];v.z=7+d*R[0][2];
    v.wx=1;v.wy=2;v.omega=3;
    v.vx=2*v.z-3*v.y;v.vy=3*v.x-v.z;v.vz=v.y-2*v.x;
  }
  applyBonds(g,1);close(g.stored,0);
  for(const v of [a,b])for(const f of [v.fx,v.fy,v.fz,v.mx,v.my,v.mz])close(f,0);
  b.vz+=.7;b.wx+=2;
  applyBonds(g,2);
  for(const k of ['fx','fy','fz'])close(a[k]+b[k],0);
  const sum=f=>f(a)+f(b);
  close(sum(v=>v.mx+v.y*v.fz-v.z*v.fy),0);
  close(sum(v=>v.my+v.z*v.fx-v.x*v.fz),0);
  close(sum(v=>v.mz+v.x*v.fy-v.y*v.fx),0);
  assert.ok(sum(v=>v.fx*v.vx+v.fy*v.vy+v.fz*v.vz+v.mx*v.wx+v.my*v.wy+v.mz*v.omega)<0);
});
test('corner criterion separates flexural and shear failure',()=>{
  for(const mode of ['flexure','shear']){
    const {g,b}=pair();
    if(mode==='flexure')bend(b,.09);else b.z+=.029;
    assert.equal(applyBonds(g,1)[0].cause,mode);
  }
});
test('free axial oscillator converges to the reduced-mass solution without momentum drift',()=>{
  const error=dt=>{
    const {a,b,e,g}=pair(),speed=.1,time=.01;
    a.vx=-speed/2;b.vx=speed/2;
    const w=Math.sqrt(2*e.kn/a.mass),E0=a.mass*speed**2/4;
    let peak=0;
    for(let i=0;i<Math.round(time/dt);i++){
      applyBonds(g,i);
      const energy=g.stored+.5*a.mass*(a.vx**2+b.vx**2);
      peak=Math.max(peak,Math.abs(energy/E0-1));
      for(const v of [a,b])advancePrism(v,dt);
    }
    close(a.vx+b.vx,0);close(a.x+b.x,2);
    assert.ok(peak<.03&&e.alive);
    return Math.abs(b.x-a.x-1-speed*Math.sin(w*time)/w);
  };
  const errors=[.0002,.0001,.00005].map(error);
  assert.ok(errors[2]<1e-8&&errors[0]>3.9*errors[1]&&errors[1]>3.9*errors[2],errors.join(','));
});

test('seated seam retains the damaged axial, shear and yaw wrench without injecting energy',()=>{
  for(const gap of [.004,-.002]){
    const box=x=>body(x,[[x,0],[x+1,0],[x+1,1],[x,1]],450);
    const a=box(0),b=box(1),g=lattice([a,b],{...props,damping:0}),e=g.bonds[0];
    e.damage=.25;
    a.angle=.003;b.angle=-.003;b.x+=gap;b.y+=.002;
    for(const v of g.cells)transform(v);
    applyBonds(g,1,false);
    const pre=capturePlanar(e),U=g.stored;
    const {fx,fy,mz}=a;
    const centre=(v,i)=>(v.ring[1][i]+v.ring[2][i])/2;
    const x=(centre(a,0)+(b.ring[0][0]+b.ring[3][0])/2)/2;
    const y=(centre(a,1)+(b.ring[0][1]+b.ring[3][1])/2)/2;
    const couple=mz-(x-a.x)*fy+(y-a.y)*fx;
    for(const v of g.cells){v.fx=v.fy=v.mz=0;activate(v,h,1000);}
    b.x+=.02;advancePrism(b,0);
    assert.throws(()=>capturePlanar(e));assert.throws(()=>bindSpatial(e,{...pre,damage:.1}));
    bindSpatial(e,pre);applyBonds(g,2,false);
    const j=e.spatial.transfer;
    close(a.fx,fx);close(a.fy,fy);close(a.mz-(x+.01-a.x)*fy+(y-a.y)*fx,couple);
    close(j.before_J,U);close(j.after_J,g.stored);
    close(j.removed_J,.5*.75*e.kt*(1-e.kt/e.kn)*pre.slip**2);
    assert.ok(g.stored<U&&j.removed_J>0&&j.yaw_Nm!==0&&e.damage===.25);
    close(a.fx+b.fx,0);close(a.fy+b.fy,0);close(g.spatialWork,0);
    if(gap<0)close(j.tension_N,0);
  }
});

test('surviving plate strain loads a through-thickness mode orthogonal to in-plane preload',()=>{
  for(const sign of [1,-1]){
    const box=x=>body(x,[[x,0],[x+1,0],[x+1,1],[x,1]],450);
    const a=box(0),b=box(1),g=lattice([a,b],{...props,damping:0}),e=g.bonds[0];
    e.damage=.25;b.x+=.002;b.y+=.002;transform(b);
    const pre=capturePlanar(e);
    for(const v of [a,b])activate(v,h,1000);
    assert.throws(()=>bindSpatial(e,pre,{angle:0,energy:1}));
    bindSpatial(e,pre,{angle:sign*.008,energy:3.5});
    applyBonds(g,1,false);
    const j=e.spatial.transfer;
    close(j.bending_J,3.5);close(g.stored,j.after_J+3.5);close(e.spatial.angle,0);
    close(a.fx+b.fx,0);close(a.my+b.my,0);
    close(Math.abs(a.my),h*Math.sqrt((1-e.damage)*e.kn*3.5/6));
    assert.ok(e.a.my*e.nx*sign>0);
  }
});
test('vertical slip contributes to failure and transfers elastic energy and signed force',()=>{
  for(const sign of [1,-1]){
    const box=x=>body(x,[[x,0],[x+1,0],[x+1,1],[x,1]],450);
    const a=box(0),b=box(1),g=lattice([a,b],{...props,damping:0}),e=g.bonds[0];
    e.transverse=sign*g.shear*1.5;applyBonds(g,1);close(e.damage,2/3);
    const pre=capturePlanar(e),vertical=sign*.002,k=(1-e.damage)*e.kn;
    for(const v of [a,b])activate(v,h,1000);
    assert.throws(()=>bindSpatial(e,pre,{vertical,energy:0}));
    bindSpatial(e,pre,{vertical,energy:.5*k*vertical**2});applyBonds(g,2,false);
    close(g.stored,.5*k*vertical**2);close(e.spatial.transfer.vertical_J,g.stored);
    close(e.a.fz,k*vertical);close(e.b.fz,-e.a.fz);
  }
});
test('spatial cut records only one new surface and excludes uniform compression from its budget',()=>{
  const a=body(0,[[0,0],[1,0],[1,1],[0,1]],450),b=body(1,[[1,0],[2,0],[2,1],[1,1]],450);
  const g=lattice([a,b],{...props,Gc:4000});
  for(const v of [a,b])activate(v,h,1000);
  bindSpatial(g.bonds[0]);b.x-=.05;b.y+=.015;
  assert.deepEqual(applyBonds(g,1),[]);
  b.y+=.01;
  const [e]=applyBonds(g,2);
  assert.ok(e.secondary);close(e.release.surface_J,2000);
  close(e.release.excluded_J,12500);close(e.release.surplus_J+2000,g.spatialWork);
  assert.equal(g.secondary,1);close(g.fracture.area_m2,.5);
});
