import test from 'node:test';
import assert from 'node:assert/strict';
import {body} from './polygon.mjs';
import {activate,advancePrism,buoyancy,intersect,polyhedron} from './prism.mjs';
import {contacts} from './contact.mjs';
function floe(id=1,x=0){
  const b=body(id,[[x-1,-1],[x+1,-1],[x+1,1],[x-1,1]],450);
  activate(b,.5,1000);return b;
}
test('Archimedes rest and restoring torque',()=>{
  const b=floe();buoyancy(b);
  assert.ok(Math.abs(b.fz)+Math.abs(b.mx)+Math.abs(b.my)<1e-8);
  b.mx=1e4;advancePrism(b,.01);buoyancy(b,9.80665,0);
  assert.ok(b.mx<0);
});
test('3D separation, off-centre spatial reaction and free angular momentum',()=>{
  const a=floe(),b=floe(2,1.95),shape=b=>polyhedron(b.upper,b.lower);
  const p=intersect(shape(a),shape(b));
  assert.ok(Math.abs(p.depth-.05)<1e-9);
  b.z+=1;advancePrism(b,.001);assert.equal(intersect(shape(a),shape(b)),null);
  b.vz=-1;
  const s=contacts(.0025);s.add(a,b,{x:1,y:0,z:0,nx:0,ny:0,nz:1,depth:.01});
  s.solve();assert.ok(b.fz>0&&a.fz===-b.fz);
  assert.ok(Math.abs(a.my+b.my-b.x*b.fz)<1e-7);
  advancePrism(a,.0025);const prior=a.solid.L.slice();
  for(let i=0;i<100;i++)advancePrism(a,.0025);
  assert.deepEqual(prior,a.solid.L);
});
test('finite edge load overturns a buoyant square; time refinement',()=>{
  function time(dt){
    const b=floe();
    for(let i=0;i<2/dt;i++){
      buoyancy(b);
      if(i*dt<.1){b.fz-=40000;b.mx-=40000;}
      advancePrism(b,dt);
      if(b.solid.R[2][2]<0)return (i+1)*dt;
    }
    throw Error('no capsize');
  }
  const a=time(.0025),b=time(.00125);
  console.log({coarse_s:a,fine_s:b});assert.ok(Math.abs(a-b)<=.005);
});
test('contact on a long edge is local and exchange symmetric',()=>{
  const long=polyhedron([[-30,-1,1],[30,-1,1],[30,1,1],[-30,1,1]],
    [[-30,-1,-1],[30,-1,-1],[30,1,-1],[-30,1,-1]]);
  const b=floe(2,24);b.y=1.98;advancePrism(b,.001);
  const small=polyhedron(b.upper,b.lower);
  const p=intersect(long,small),q=intersect(small,long);
  assert.ok(Math.abs(p.x-24)<1e-9&&Math.abs(p.depth-.02)<1e-9);
  assert.ok(Math.abs(q.x-p.x)<1e-9&&Math.abs(p.ny+q.ny)<1e-9);
});
