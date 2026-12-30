import test from 'node:test';
import assert from 'node:assert/strict';
import {body,transform,measure,advance,overlap,split,resolve,candidates} from './polygon.mjs';
const close=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<tol,[a,b].join(' vs '));
const box=(x,y)=>[[x-1,y-1],[x+1,y-1],[x+1,y+1],[x-1,y+1]];
const law={stiffness:1000,damping:.25,friction:.2};
const totals=bs=>bs.reduce((a,b)=>{
  const {x,y,mass:m,inertia:I,vx:u,vy:v,omega:w}=b;
  return [a[0]+m,a[1]+m*u,a[2]+m*v,a[3]+I*w+m*(x*v-y*u),a[4]+(I*w*w+m*(u*u+v*v))/2];
},[0,0,0,0,0]);
test('CCW geometry, exact gaps on intersection, rotated hull and negative controls',()=>{
  const a=body(0,box(0,0),1),b=body(1,box(2.1,0),1);
  assert.equal(overlap(a,b),null);
  b.angle=Math.PI/4;transform(b);
  close(overlap(a,b).depth,Math.SQRT2-1.1);
  close(a.inertia,8/3);
  assert.throws(()=>measure(box(0,0).reverse()));
  assert.throws(()=>body(4,box(0,0),0));
  assert.throws(()=>measure([[0,0],[2,0],[.5,.5],[0,2]]));
});
test('shared witness conserves both momenta, friction dissipates, compliance reduces force',()=>{
  const a=body(0,box(0,0),1),b=body(1,box(1.9,.4),1);
  a.vx=1;b.vy=2;
  const p=overlap(a,b);
  close(p.depth,.1);close(p.y,.2);
  const before=totals([a,b]);
  const soft=resolve(a,b,p,{...law,compliance:.002});
  const hard=resolve(a,b,p,law);
  assert.ok(soft.normal<hard.normal&&hard.tangent<0);
  assert.ok(Math.abs(hard.tangent)<=law.friction*hard.normal);
  advance(a,.0001);advance(b,.0001);
  const after=totals([a,b]);
  for(let i=0;i<4;i++)close(before[i],after[i]);
  assert.ok(after[4]<before[4]&&Math.abs(a.omega)>0);
});
test('free rotating polygon split preserves mass, momenta and energy',()=>{
  const b=body(3,[[0,0],[6,1],[4,5],[1,4]],100);
  Object.assign(b,{vx:2.1,vy:3.4,omega:-.37,angle:.65});transform(b);
  const pair=split(b,.6,.8,3.4,7,.1);
  totals([b]).forEach((v,i)=>close(v,totals(pair)[i],1e-7));
  assert.equal(split(b,.6,.8,900,7),null);
});
test('sweep and prune agrees with brute force',()=>{
  const v=Array.from({length:44},(_,i)=>body(i,box(i*.9,Math.cos(i)*.8),1));
  const pairs=[];candidates(v,(a,b)=>{if(overlap(a,b))pairs.push([a.id,b.id]);});
  const ref=[];for(const a of v)for(const b of v)if(a.id<b.id&&overlap(a,b))ref.push([a.id,b.id]);
  assert.deepEqual(pairs,ref);
});
test('coherent sweep preserves exact order on ties, reversal and replacement',()=>{
  const scratch={},bodies=Array.from({length:54},(_,i)=>body(i,box(i%5,Math.sin(i)),1));
  function run(cache){
    const ids=[];candidates(bodies,(a,b)=>ids.push([a.id,b.id]),cache);return ids;
  }
  const check=()=>assert.deepEqual(run(scratch),run());
  check();
  for(const b of bodies){b.x=4-b.x;transform(b);}
  check();bodies[3]=body(3,box(.5,.1),1);check();bodies.pop();check();bodies.reverse();check();
});
