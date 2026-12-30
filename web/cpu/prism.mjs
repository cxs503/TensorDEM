// Free homogeneous polygonal prisms, world angular momentum, SI, z up.
// Rotation matrix in column form. Contact faces are planar and convex.
export const version='tensordem.prism-cpu/2';
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=([x,y,z],[X,Y,Z])=>[y*Z-z*Y,z*X-x*Z,x*Y-y*X];
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const plus=(a,b,k=1)=>[a[0]+b[0]*k,a[1]+b[1]*k,a[2]+b[2]*k];
const scale=(a,k)=>[a[0]*k,a[1]*k,a[2]*k];
const unit=a=>scale(a,1/Math.sqrt(dot(a,a)));
const mul=(R,v)=>plus(plus(scale(R[0],v[0]),R[1],v[1]),R[2],v[2]);
export function attitude(yaw,roll=0,pitch=0){
  const c=Math.cos(yaw),s=Math.sin(yaw),r=Math.cos(roll),v=Math.sin(roll),p=Math.cos(pitch),w=Math.sin(pitch);
  return [[c*p,s*p,-w],[c*w*v-s*r,s*w*v+c*r,p*v],[c*w*r+s*v,s*w*r-c*v,p*r]];
}
function rotate(R,w,dt){
  const q=Math.sqrt(dot(w,w));
  if(!q)return R;
  const axis=scale(w,1/q),s=Math.sin(q*dt),c=Math.cos(q*dt);
  return R.map(u=>plus(plus(scale(u,c),cross(axis,u),s),axis,dot(axis,u)*(1-c)));
}
export function activate(b,h,water,roll=0,pitch=0,settlement=0){
  if(b.fixed||b.solid||![h,water,roll,pitch,settlement].every(Number.isFinite)||!(h>0&&water>0))throw RangeError('invalid free prism');
  const R=attitude(b.angle,roll,pitch),quad=[];
  let xx=b.mass*h*h/12,yy=xx,xy=0;
  for(let i=0;i<b.local.length;i++){
    const [x,y]=b.local[i],[u,v]=b.local[(i+1)%b.local.length];
    const area=(x*v-u*y)/2,m=area*b.density;
    xx+=m*(y*y+y*v+v*v)/6;yy+=m*(x*x+x*u+u*u)/6;
    xy-=m*(2*x*y+x*v+u*y+2*u*v)/12;
    for(const [a,d] of [[1/6,1/6],[2/3,1/6],[1/6,2/3]])
      quad.push([a*x+d*u,a*y+d*v,area/3]);
  }
  b.solid={R,h,water,quad,xx,yy,xy,L:[0,0,b.inertia*b.omega]};
  b.inverseMoment=M=>inverse(b,M);
  b.z=h/2-b.density/water-settlement;b.vz=b.fz=b.mx=b.my=0;
  update(b);
}
export function inverse(b,M){
  const {R,xx,yy,xy}=b.solid,d=xx*yy-xy*xy;
  const x=dot(R[0],M),y=dot(R[1],M);
  return mul(R,[(yy*x-xy*y)/d,(xx*y-xy*x)/d,dot(R[2],M)/b.inertia]);
}
function update(b){
  const {R,h,L}=b.solid;
  [b.wx,b.wy,b.omega]=inverse(b,L);
  b.tilt=Math.acos(Math.max(-1,Math.min(1,R[2][2])));
  const center=[b.x,b.y,b.z];
  b.left=b.bottom=Infinity;b.right=b.top=-Infinity;
  const face=z=>b.local.map(([x,y])=>{
    const p=plus(center,mul(R,[x,y,z]));
    b.left=Math.min(b.left,p[0]);b.right=Math.max(b.right,p[0]);
    b.bottom=Math.min(b.bottom,p[1]);b.top=Math.max(b.top,p[1]);return p;
  });
  b.upper=face(h/2);b.lower=face(-h/2);
  for(let i=0;i<b.ring.length;i++)for(let j=0;j<2;j++)b.ring[i][j]=b.upper[i][j];
}
// Integrate wet lengths along local thickness, triangular area quadrature.
// Linear submerged drag at the wet centroid of each integration column.
export function buoyancy(b,gravity=9.80665,drag=1.8){
  const {R,quad,h,water}=b.solid;
  b.fz-=b.mass*gravity;
  for(const [x,y,A] of quad){
    const mid=mul(R,[x,y,0]),z=mid[2]+b.z,n=R[2][2];
    const wet=Math.abs(n)<1e-12?(z<0?h:0):Math.max(0,Math.min(h,h/2-z/Math.abs(n)));
    if(!wet)continue;
    const r=plus(mid,R[2],Math.sign(n)*(wet-h)/2),m=water*A*wet;
    const v=plus([b.vx,b.vy,b.vz],cross([b.wx,b.wy,b.omega],r));
    const f=scale(v,-drag*m);f[2]+=m*gravity;
    const M=cross(r,f);
    b.fx+=f[0];b.fy+=f[1];b.fz+=f[2];b.mx+=M[0];b.my+=M[1];b.mz+=M[2];
  }
}
export function advancePrism(b,dt){
  const a=b.solid;
  b.vx+=dt*b.fx/b.mass;b.vy+=dt*b.fy/b.mass;b.vz+=dt*b.fz/b.mass;
  b.x+=dt*b.vx;b.y+=dt*b.vy;b.z+=dt*b.vz;
  a.L=plus(a.L,[b.mx,b.my,b.mz],dt);
  a.R=rotate(a.R,inverse(b,a.L),dt);
  b.fx=b.fy=b.fz=b.mx=b.my=b.mz=0;
  if(b.parts)reconstruct(b);else update(b);
  b.angle=Math.atan2(a.R[0][1],a.R[0][0]);
  if(!Number.isFinite(b.x+b.y+b.z+b.tilt))throw Error('non-finite prism');
}
// Faces in matching cyclic order. Use face normals plus all edge cross
// products (including skew edge-edge contact). One shared support witness.
export function polyhedron(upper,lower){
  const P=upper.concat(lower),edges=[],axes=[],n=upper.length;
  for(let i=0;i<n;i++){
    const j=(i+1)%n,side=sub(upper[i],lower[i]),e=sub(upper[j],upper[i]);
    edges.push(side,e,sub(lower[j],lower[i]));axes.push(cross(e,side));
  }
  for(const face of [upper,lower])axes.push(cross(sub(face[1],face[0]),sub(face[2],face[1])));
  const distinct=items=>{
    const result=[];
    for(const v of items){
      if(dot(v,v)<1e-18)continue;
      const q=unit(v);
      if(!result.some(t=>Math.abs(dot(t,q))>1-1e-13))result.push(q);
    }
    return result;
  };
  return {P,edges:distinct(edges),axes:distinct(axes)};
}
export function intersect(a,b){
  let depth=Infinity,normal;
  function axis(v){
    const len=dot(v,v);if(len<1e-18)return true;
    let lo=Infinity,hi=-Infinity,l=Infinity,h=-Infinity;
    for(const p of a.P){const d=dot(v,p);lo=Math.min(lo,d);hi=Math.max(hi,d);}
    for(const p of b.P){const d=dot(v,p);l=Math.min(l,d);h=Math.max(h,d);}
    const d=Math.min(hi-l,h-lo);
    if(d<=0)return false;
    if(d*d<depth*depth*len){depth=d/Math.sqrt(len);normal=scale(unit(v),hi-l<=h-lo?1:-1);}
    return true;
  }
  for(const v of a.axes)if(!axis(v))return null;
  for(const v of b.axes)if(!axis(v))return null;
  for(const e of a.edges)for(const f of b.edges)if(!axis(cross(e,f)))return null;
  // Translate support features onto their common mid-plane. Compute the
  // centre of the clipped feature, including skew edge-edge intersections.
  function feature(P,sign){
    let value=-Infinity;
    for(const p of P)value=Math.max(value,sign*dot(normal,p));
    return P.filter(p=>value-sign*dot(normal,p)<1e-7).map(p=>plus(p,normal,-sign*depth/2));
  }
  const u=feature(a.P,1),v=feature(b.P,-1);
  const det=(u,v)=>dot(normal,cross(u,v));
  const points=[];
  function inside(p,pts){
    if(pts.length<3)return false;
    let positive=false,negative=false;
    for(let i=0;i<pts.length;i++){
      const q=det(sub(pts[(i+1)%pts.length],pts[i]),sub(p,pts[i]));
      if(q>1e-7)positive=true;if(q< -1e-7)negative=true;
    }
    return !positive||!negative;
  }
  if(u.length===1)points.push(u[0]);
  else if(v.length===1)points.push(v[0]);
  else{
    for(const list of [u,v])if(list.length>2){
      const mid=scale(list.reduce((acc,x)=>plus(acc,x),[0,0,0]),1/list.length);
      const U=sub(list[0],mid),V=cross(normal,U);
      const angle=p=>Math.atan2(dot(sub(p,mid),V),dot(sub(p,mid),U));
      list.sort((p,q)=>angle(p)-angle(q));
    }
    for(const p of u)if(inside(p,v))points.push(p);
    for(const p of v)if(inside(p,u))points.push(p);
    for(let i=0;i<u.length;i++)for(let j=0;j<v.length;j++){
      const U=sub(u[(i+1)%u.length],u[i]),V=sub(v[(j+1)%v.length],v[j]),delta=sub(v[j],u[i]);
      const den=det(U,V);if(Math.abs(den)<1e-12)continue;
      const l=det(delta,V)/den,m=det(delta,U)/den;
      if(l>=-1e-8&&m>=-1e-8&&l<=1+1e-8&&m<=1+1e-8)points.push(plus(u[i],U,l));
    }
  }
  // Collinear edge or round-off fallback uses the smaller feature.
  const patch=points.length?points:u.length<v.length?u:v;
  const [x,y,z]=scale(patch.reduce((acc,p)=>plus(acc,p),[0,0,0]),1/patch.length);
  return {x,y,z,nx:normal[0],ny:normal[1],nz:normal[2],depth};
}

// A detached bonded component is projected onto one rigid twist. Children
// retain their individual convex contact surfaces and wet quadratures.
// Initially coplanar, equal density, yaw rotations only. SI everywhere.
export function compound(parts,h,water,settlement=0){
  if(!Array.isArray(parts)||parts.length<2||new Set(parts).size!==parts.length||
     ![h,water,settlement].every(Number.isFinite)||Math.min(h,water)<=0||
     parts.some(p=>p.fixed||p.solid||p.carrier||!(p.mass>0)||p.density!==parts[0].density||
       ![p.x,p.y,p.angle,p.vx,p.vy,p.omega,p.inertia,p.mass,p.density].every(Number.isFinite)))
    throw RangeError('coplanar free polygons required');
  let mass=0,x=0,y=0,px=0,py=0;
  for(const p of parts){
    mass+=p.mass;x+=p.mass*p.x;y+=p.mass*p.y;px+=p.mass*p.vx;py+=p.mass*p.vy;
  }
  x/=mass;y/=mass;
  let inertia=0,L=0,xx=0,yy=0,xy=0,initial=0;
  for(const p of parts){
    const X=p.x-x,Y=p.y-y;
    activate(p,h,water,0,0,settlement);
    const a=p.solid,[c,s]=a.R[0];
    // Rotate each exact planar inertia and translate to the common COM.
    xx+=a.xx*c*c+a.yy*s*s-2*a.xy*s*c+p.mass*Y*Y;
    yy+=a.yy*c*c+a.xx*s*s+2*a.xy*s*c+p.mass*X*X;
    xy+=(a.xx-a.yy)*s*c+a.xy*(c*c-s*s)-p.mass*X*Y;
    inertia+=p.inertia+p.mass*(X*X+Y*Y);
    L+=p.inertia*p.omega+p.mass*(X*p.vy-Y*p.vx);
    initial+=.5*(p.inertia*p.omega**2+p.mass*(p.vx**2+p.vy**2));
    p.mount={r:[X,Y,0],R:a.R};
  }
  const b={parts:parts.slice(),id:parts[0].id,x,y,z:parts[0].z,angle:0,mass,inertia,
    vx:px/mass,vy:py/mass,vz:0,fx:0,fy:0,fz:0,mx:0,my:0,mz:0,
    solid:{R:attitude(0),L:[0,0,L],xx,yy,xy,h,water},
    projectionLoss:initial-.5*((px*px+py*py)/mass+L*L/inertia)};
  b.inverseMoment=M=>inverse(b,M);
  for(const p of parts)p.carrier=b;
  reconstruct(b);
  return b;
}
// Gather distributed hydrostatic, drag and pressure wrenches once. Contact
// rows address the carrier directly, using the original world witnesses.
export function gather(b){
  for(const p of b.parts){
    const x=p.x-b.x,y=p.y-b.y,z=p.z-b.z;
    b.fx+=p.fx;b.fy+=p.fy;b.fz+=p.fz;
    b.mx+=p.mx+y*p.fz-z*p.fy;
    b.my+=p.my+z*p.fx-x*p.fz;
    b.mz+=p.mz+x*p.fy-y*p.fx;
    p.fx=p.fy=p.fz=p.mx=p.my=p.mz=0;
  }
}
function reconstruct(b){
  const {R,L}=b.solid,w=inverse(b,L);
  [b.wx,b.wy,b.omega]=w;b.tilt=Math.acos(Math.max(-1,Math.min(1,R[2][2])));
  for(const p of b.parts){
    const a=p.solid,r=mul(R,p.mount.r),v=cross(w,r);
    p.x=b.x+r[0];p.y=b.y+r[1];p.z=b.z+r[2];
    p.vx=b.vx+v[0];p.vy=b.vy+v[1];p.vz=b.vz+v[2];
    a.R=p.mount.R.map(u=>mul(R,u));
    const [u,vv,t]=a.R.map(axis=>dot(axis,w));
    a.L=mul(a.R,[a.xx*u+a.xy*vv,a.xy*u+a.yy*vv,p.inertia*t]);
    update(p);p.angle=Math.atan2(a.R[0][1],a.R[0][0]);
  }
}
