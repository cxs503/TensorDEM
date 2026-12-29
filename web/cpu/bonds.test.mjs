import {test} from 'node:test';
import assert from 'node:assert/strict';
import {body,transform,overlap,resolve} from './polygon.mjs';
import {lattice,applyBonds} from './bonds.mjs';
const props={h:.5,modulus:2e7,strength:2e5,damping:0,softening:2};
const box=(id,x,y)=>body(id,[[x,y],[x+1,y],[x+1,y+1],[x,y+1]],450);
const panel=()=>lattice([box(0,0,0),box(1,1,0),box(2,0,1),box(3,1,1)],props);
const close=(x,y,eps=1e-7)=>assert.ok(Math.abs(x-y)<eps,[x,y].join(' vs '));
test('material sides and forces are objective under rigid rotation including spin',()=>{
  const g=lattice([box(0,0,0),box(1,1,0)],{...props,damping:.2});
  const angle=.81,c=Math.cos(angle),s=Math.sin(angle);
  for(const b of g.cells){
    const x=b.x*c-b.y*s,y=b.x*s+b.y*c;
    Object.assign(b,{x:x+5,y:y-1,angle,vx:2-y,vy:x+4,omega:1});transform(b);
  }
  assert.equal(applyBonds(g,1).length,0);
  for(const b of g.cells)for(const v of [b.fx,b.fy,b.mz])close(v,0);
  assert.equal(g.components,1);close(g.stored,0);
});
test('elastic, softening and unloading branch with irreversible separation and compressive recontact',()=>{
  const a=box(0,0,0),b=box(1,1,0),g=lattice([a,b],props);
  let work=0,prior=0;
  for(let i=1;i<=201;i++){
    b.x=1.5+.0001*i;transform(b);a.fx=b.fx=0;
    applyBonds(g,i);
    work+=.00005*(a.fx+prior);prior=a.fx;
    if(i===50)close(a.fx,50000);
    if(i===150){close(a.fx,50000);close(g.bonds[0].damage,2/3);}
    if(i===151){
      const d=g.bonds[0].damage;
      b.x=1.504;transform(b);a.fx=b.fx=0;applyBonds(g,i);
      close(g.bonds[0].damage,d);close(a.fx,40000*(1-d));
    }
  }
  close(work,1000);assert.equal(g.components,2);assert.equal(g.broken,1);
  close(g.work,work,8);
  b.x=1.499;transform(b);a.fx=b.fx=0;applyBonds(g,220);
  close(a.fx,0);assert.equal(g.broken,1);assert.equal(g.components,2);
  resolve(a,b,overlap(a,b),{stiffness:1e6,friction:.2,damping:.1});
  close(a.fx,-1000);close(a.fx+b.fx,0);
});
test('damage history and actual connected fragments are separate',()=>{
  const g=panel();
  assert.equal(g.bonds.length,4);
  g.bonds[0].bending=props.strength*1.25;
  assert.deepEqual(applyBonds(g,1),[]);assert.equal(g.damaged,1);
  g.bonds[0].bending=3*props.strength;
  const f=applyBonds(g,2);
  assert.equal(g.components,1);assert.equal(g.broken,1);
  assert.equal(f[0].initiated,1);assert.equal(f[0].step,2);assert.equal(f[0].cause,'flexure');
  g.bonds[1].bending=3*props.strength;
  applyBonds(g,3);
  assert.equal(g.components,2);assert.equal(g.broken,2);close(g.crackLength,2);
  assert.equal(g.cells.reduce((m,b)=>m+b.mass,0),1800);
});
test('mixed loading balances force and moment, compression cannot cause tensile failure',()=>{
  const a=box(0,0,0),b=box(1,1,0),g=lattice([a,b],props);
  b.x-=.04;transform(b);
  assert.equal(applyBonds(g,1).length,0);close(a.fx,0);
  b.angle=.008;b.y+=.008;transform(b);applyBonds(g,2);
  close(a.fx+b.fx,0);close(a.fy+b.fy,0);
  close(a.mz+b.mz+a.x*a.fy-a.y*a.fx+b.x*b.fy-b.y*b.fx,0);
  b.angle=0;b.y+=.1;transform(b);assert.equal(applyBonds(g,3)[0].cause,'shear');
});
test('disabled failure retains overcritical bonds, invalid materials rejected',()=>{
  const g=panel();
  g.bonds[0].bending=9*props.strength;
  assert.equal(applyBonds(g,1,false).length,0);assert.equal(g.damaged,0);
  assert.equal(g.maxUtilization,9);
  assert.throws(()=>lattice(g.cells,{...props,softening:1}));
});
