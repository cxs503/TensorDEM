import test from 'node:test';
import assert from 'node:assert/strict';
import {advance,body} from './polygon.mjs';
import {contacts} from './contact.mjs';
import {lattice} from './bonds.mjs';
const box=(id,x)=>body(id,[[x,-1],[x+2,-1],[x+2,1],[x,1]],500);
const close=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<=tol,JSON.stringify({a,b}));
test('isolated impact agrees with implicit spring, unilateral and fixed limits',()=>{
  for(const fixed of [false,true]){
    const dt=.0025,a=box(1,0),b=box(2,1.99),s=contacts(dt,{history:new Map([['1,2',100]])});
    a.vx=2;b.fixed=fixed;
    const r=s.pair(a,b);
    const stat=s.solve(),inv=fixed?1/a.mass:2/a.mass;
    close(r.N,dt*(r.k*.01+(r.c+dt*r.k)*2)/(1+dt*(r.c+dt*r.k)*inv));
    close(a.fx+b.fx,0);close(stat.change,0);assert.ok(stat.loss>0);
    const open=contacts(dt);a.vx=-100;a.fx=b.fx=0;
    const out=open.pair(a,b);open.solve();close(out.N,0);
  }
  assert.throws(()=>contacts(NaN));
});
test('symmetric pressure gives zero spin and dynamic pair conserves momentum',()=>{
  const a=box(1,0),b=box(2,2),g=lattice([a,b],{h:1,modulus:1e7,strength:1e6});
  const dt=.0025;
  a.vx=1;advance(a,dt);
  const s=contacts(dt,{iterations:30});s.edge(g.bonds[0]);
  assert.equal(s.rows.length,2);s.solve();
  close(a.mz,0,1e-3);close(a.mz+b.mz,0);
  advance(a,dt);advance(b,dt);close(a.vx+b.vx,1);
  assert.ok(a.vx*a.vx+b.vx*b.vx<1);
});
test('tangential impulse is bounded and conserves angular momentum',()=>{
  const a=box(1,0),b=box(2,1.99),s=contacts(.0025);
  a.vy=5;a.vx=1;
  const r=s.pair(a,b,.12);s.solve();
  assert.ok(r.T>0&&r.T<=.12*r.N);
  close(a.mz+b.mz+a.x*a.fy+b.x*b.fy,0);
});
test('history cannot create contact energy on stiffness or witness change',()=>{
  const a=box(1,0),b=box(2,1.95),history=new Map(),dt=.0025;
  a.vx=2;
  const first=contacts(dt,{history,stiffness:1e6});first.pair(a,b);
  const stat=first.solve();
  assert.ok(stat.stored>0&&stat.defect<1e-8);
  const second=contacts(dt,{history,stiffness:1e8}),r=second.pair(a,b);
  close(.5*r.k*r.elastic**2,stat.stored);
  contacts(dt,{history}).solve();assert.equal(history.size,0);
});

test('packed rows preserve mixed spatial, friction, normal order and fresh history',()=>{
  function run(pool){
    const history=new Map(),traces=[];
    for(const n of [65,33,6,102]){
      const bodies=Array.from({length:n+1},(_,i)=>box(i+1,1.99*i));
      const s=contacts(.0025,{history,pool,iterations:6});
      for(let j=0;j<n;j++){
        const a=bodies[j],b=bodies[j+1];
        a.vx=Math.sin(j);a.vy=Math.cos(j);a.omega=.03*j;
        if(j%11===0)s.add(a,b,{nx:.8,ny:0,nz:.6,x:a.x+1,y:0,z:0,depth:.001});
        else s.pair(a,b,j%7===0?.25:0);
      }
      traces.push([s.solve(),s.rows.map(r=>[r.N,r.T,r.fx,r.fy]),bodies.map(b=>[b.fx,b.fy,b.mz])]);
    }
    return traces;
  }
  assert.deepEqual(run([]),run(null));
});

test('implicit elastic velocity shares normal impulse and expires on row reuse',()=>{
  const pool=[],p={x:2,y:0,z:0,nx:1,ny:0,nz:0,depth:.001},dt=.0025;
  const a=box(1,0),b=box(2,1.999);a.vx=1;
  let speed=.1;
  const port={effective:.002,apply(j){speed+=.002*j;},speed(){return speed;}};
  const solver=contacts(dt,{pool}),row=solver.add(a,b,p,0,1,null,port);
  solver.solve();
  close(row.N,1.1/(1/a.mass+1/b.mass+row.soft+port.effective));
  close(a.fx+b.fx,0);close(speed,.1-.002*row.N);
  const old=speed;
  a.fx=b.fx=0;
  const bare=contacts(dt,{pool});bare.add(a,b,p);bare.solve();
  assert.equal(speed,old);
  assert.throws(()=>bare.add(a,b,p,0,1,null,{...port,effective:-1}));
});

test('packed spatial prediction retains inverse tensor yaw after off-axis torque',()=>{
  function run(pool){
    const s=contacts(.0025,{pool}),a=box(20,0),b=box(21,2);
    Object.assign(a,{z:0,vz:0,wx:0,wy:0,mx:2e5,my:0,fz:0,
      inverseMoment:([x,y,z])=>[(x+.2*z)/a.inertia,y/a.inertia,(.2*x+z)/a.inertia]});
    a.vx=1;b.fixed=true;
    const first=s.add(a,b,{x:2,y:-1,z:0,nx:1,ny:0,nz:0,depth:.002});
    for(let i=0;i<32;i++)s.pair(box(i*2+30,0),box(i*2+31,1.99),0);
    return [s.solve(),first.N,a.cx,a.cy,a.cw];
  }
  assert.deepEqual(run([]),run(null));
});
test('finite travel arrests closure at the stop, never injects a separating impulse',()=>{
  const dt=.0025,pool=[];
  for(const [travel,v,limit] of [[.011,2,.4],[.005,2,0],[.005,-1,-1],[null,2,2]]){
    const a=box(0,0),b=box(1,1.99),s=contacts(dt,{pool,stiffness:100,damping:0});
    const p={x:2,y:0,z:0,nx:1,ny:0,nz:0,depth:.01};
    a.vx=v;
    assert.throws(()=>s.add(a,b,p,0,1,null,null,-1));
    const r=s.add(a,b,p,0,1,null,null,travel),stat=s.solve();
    const vn=a.cx-b.cx;
    if(travel!=null)close(vn,limit);
    else assert.ok(vn>1.99);
    assert.ok(stat.defect<1e-8&&r.N>=0);close(a.fx+b.fx,0);
  }
});
test('finite travel applies to all normal rows in packed and scalar sweeps',()=>{
  for(const pool of [null,[]]){
    const dt=.0025,s=contacts(dt,{pool,stiffness:100,damping:0,travel:.011});
    for(let i=0;i<40;i++){
      const a=box(2*i,0),b=box(2*i+1,1.99);a.vx=2;
      s.pair(a,b,0);
    }
    const stats=s.solve();assert.ok(stats.defect<1e-8);
    for(const {a,b} of s.rows){close(a.cx-b.cx,.4);close(a.fx+b.fx,0);}
  }
});
