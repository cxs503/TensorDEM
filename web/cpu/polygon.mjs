// TensorDEM polygon-cpu/3. SI, convex CCW rings, world x/y, positive spin CCW.
// Overlapping branch of the separating-axis test. No bounding disk contacts.
export const version='tensordem.polygon-cpu/3';
export function measure(points){
  if(points.length<3)throw RangeError('polygon needs three vertices');
  const [ox,oy]=points[0];
  let twice=0,mx=0,my=0,moment=0;
  for(let i=0;i<points.length;i++){
    const p=points[i],q=points[(i+1)%points.length];
    const x=p[0]-ox,y=p[1]-oy,u=q[0]-ox,v=q[1]-oy;
    const a=x*v-y*u;
    twice+=a;mx+=a*(x+u);my+=a*(y+v);
    moment+=a*(x*x+y*y+x*u+y*v+u*u+v*v);
    if(!(Math.hypot(u-x,v-y)>1e-8))throw RangeError('short edge');
    for(const t of points)if((u-x)*(t[1]-p[1])-(v-y)*(t[0]-p[0]) < -1e-7)
      throw RangeError('expected convex CCW ring');
  }
  const area=twice/2,x=mx/(3*twice),y=my/(3*twice);
  const polar=moment/12-area*(x*x+y*y);
  if(!(area>1e-7&&polar>0&&Number.isFinite(polar)))throw RangeError('invalid polygon');
  return {x:x+ox,y:y+oy,area,polar};
}
export function clip(points,nx,ny,level){
  const out=[];
  const push=p=>{
    const a=out.at(-1);
    if(!a||Math.hypot(p[0]-a[0],p[1]-a[1])>1e-7)out.push(p);
  };
  for(let i=0;i<points.length;i++){
    const p=points[i],q=points[(i+1)%points.length];
    const a=nx*p[0]+ny*p[1]-level,b=nx*q[0]+ny*q[1]-level;
    if(a<=0)push(p);
    if(a*b<0)push([p[0]+(q[0]-p[0])*a/(a-b),p[1]+(q[1]-p[1])*a/(a-b)]);
  }
  if(out.length>1&&Math.hypot(out[0][0]-out.at(-1)[0],out[0][1]-out.at(-1)[1])<1e-7)out.pop();
  return out;
}
export function transform(b){
  const c=Math.cos(b.angle),s=Math.sin(b.angle);
  b.left=b.bottom=Infinity;b.right=b.top=-Infinity;
  for(let i=0;i<b.local.length;i++){
    const [x,y]=b.local[i],p=b.ring[i];
    p[0]=b.x+c*x-s*y;p[1]=b.y+s*x+c*y;
    b.left=Math.min(b.left,p[0]);b.bottom=Math.min(b.bottom,p[1]);
    b.right=Math.max(b.right,p[0]);b.top=Math.max(b.top,p[1]);
  }
  return b;
}
export function body(id,points,density){
  if(!(density>0&&Number.isFinite(density)))throw RangeError('invalid mass per area');
  const {x,y,area,polar}=measure(points);
  const local=points.map(([u,v])=>[u-x,v-y]);
  return transform({id,x,y,angle:0,vx:0,vy:0,omega:0,fx:0,fy:0,mz:0,area,
    left:0,right:0,top:0,bottom:0,cx:0,cy:0,cw:0,
    mass:density*area,inertia:density*polar,density,local,ring:points.map(()=>[0,0])});
}
export function overlap(a,b){
  if(a.left>=b.right||b.left>=a.right||a.bottom>=b.top||b.bottom>=a.top)return null;
  let depth=Infinity,nx,ny,face,other,edge,sign;
  for(const dir of [1,-1]){
    const pa=dir>0?a.ring:b.ring,pb=dir>0?b.ring:a.ring;
    for(let i=0;i<pa.length;i++){
      const p=pa[i],q=pa[(i+1)%pa.length];
      const x=q[1]-p[1],y=p[0]-q[0],len=Math.sqrt(x*x+y*y);
      let gap=Infinity;
      for(let j=0;j<pb.length;j++)
        gap=Math.min(gap,(pb[j][0]-p[0])*x+(pb[j][1]-p[1])*y);
      if(gap>=0)return null;
      if(-gap/len<depth){
        depth=-gap/len;nx=x/len;ny=y/len;face=pa;other=pb;edge=i;sign=dir;
      }
    }
  }
  // One common witness: midpoint of the deepest support feature, clipped
  // to the reference face. Sharing it preserves total angular momentum.
  const p=face[edge],q=face[(edge+1)%face.length];
  const length=(q[1]-p[1])*nx-(q[0]-p[0])*ny;
  let lo=Infinity,hi=-Infinity;
  for(const r of other){
    const x=r[0]-p[0],y=r[1]-p[1];
    if(nx*x+ny*y+depth>1e-7)continue;
    const t=Math.max(0,Math.min(length,-ny*x+nx*y));
    lo=Math.min(lo,t);hi=Math.max(hi,t);
  }
  const mid=(lo+hi)/2;
  return {nx:nx*sign,ny:ny*sign,depth,x:p[0]-ny*mid-nx*depth/2,y:p[1]+nx*mid-ny*depth/2};
}
// Optional caller-owned sweep cache. Keep the exact deterministic order,
// including ID tie breaks. Invalidate on insertion/removal or replacement.
const compare=(a,b)=>a.left-b.left||a.id-b.id;
export function candidates(bodies,visit,scratch){
  let order=scratch?.order;
  if(!order||order.length!==bodies.length||bodies.some((b,i)=>scratch.input[i]!==b)){
    order=bodies.slice().sort(compare);
    if(scratch){scratch.input=bodies.slice();scratch.order=order;}
  }else{
    // Adjacent time levels usually differ by only a handful of inversions.
    let shifts=0;
    for(let i=1;i<order.length;i++){
      const b=order[i];let j=i;
      while(j&&compare(order[j-1],b)>0){order[j]=order[j-1];j--;shifts++;}
      order[j]=b;
      if(shifts>order.length*4){order.sort(compare);break;}
    }
  }
  for(let i=0;i<order.length;i++)for(let j=i+1;j<order.length&&order[j].left<order[i].right;j++){
    const a=order[i],b=order[j];
    if(a.top>b.bottom&&b.top>a.bottom)visit(a,b);
  }
}
export function force(b,x,y,fx,fy){
  b.fx+=fx;b.fy+=fy;b.mz+=(x-b.x)*fy-(y-b.y)*fx;
}
export function resolve(a,b,p,{stiffness,damping,friction,compliance=0}){
  if(!(stiffness>0&&damping>=0&&friction>=0&&compliance>=0&&
    Number.isFinite(stiffness+damping+friction+compliance)))throw RangeError('invalid contact law');
  const {x,y,nx,ny,depth}=p;
  const ax=x-a.x,ay=y-a.y,bx=x-b.x,by=y-b.y;
  const dx=a.vx-a.omega*ay-b.vx+b.omega*by,dy=a.vy+a.omega*ax-b.vy-b.omega*bx;
  const vn=dx*nx+dy*ny,vt=dy*nx-dx*ny;
  const inv=1/a.mass+1/b.mass+(ax*ny-ay*nx)**2/a.inertia+(bx*ny-by*nx)**2/b.inertia;
  const k=1/(1/stiffness+compliance);
  const normal=Math.max(0,k*depth+2*damping*Math.sqrt(k/inv)*vn);
  const tangent=friction*normal*Math.tanh(vt/.035);
  const fx=nx*normal-ny*tangent,fy=ny*normal+nx*tangent;
  force(a,x,y,-fx,-fy);force(b,x,y,fx,fy);
  return {normal,tangent,fx,fy,elasticEnergy:.5*k*depth*depth};
}
export function advance(b,dt){
  if(!(dt>0&&Number.isFinite(dt)))throw RangeError('invalid time step');
  b.vx+=dt*b.fx/b.mass;b.vy+=dt*b.fy/b.mass;b.omega+=dt*b.mz/b.inertia;
  b.x+=dt*b.vx;b.y+=dt*b.vy;b.angle+=dt*b.omega;
  if(!Number.isFinite(b.x+b.y+b.angle))throw Error('non-finite pose');
  b.fx=b.fy=b.mz=0;
  return transform(b);
}
// Partition the current world ring, inheriting the rigid velocity field.
export function split(b,nx,ny,level,id,minArea=0){
  if(!Number.isFinite(level+nx+ny+minArea)||minArea<0||Math.abs(Math.hypot(nx,ny)-1)>1e-7)
    throw RangeError('invalid split');
  const rings=[clip(b.ring,nx,ny,level),clip(b.ring,-nx,-ny,-level)];
  if(rings.some(r=>r.length<3))return null;
  const children=rings.map((r,i)=>body(id+i,r,b.density));
  if(children.some(c=>c.area<minArea))return null;
  for(const c of children){
    c.vx=b.vx-b.omega*(c.y-b.y);c.vy=b.vy+b.omega*(c.x-b.x);c.omega=b.omega;
  }
  return children;
}
