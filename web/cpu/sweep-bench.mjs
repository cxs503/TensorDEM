// Node only. A compressed 36 x 16 array drives the contact and broad phase.
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {cpus} from 'node:os';
async function build(path){
  const {candidates,body,transform}=await import(path+'polygon.mjs');
  const {contacts}=await import(path+'contact.mjs');
  const cells=Array.from({length:576},(_,i)=>{
    const x=i%36,y=Math.floor(i/36);
    const b=body(i,[[x,y],[x+1,y],[x+1,y+1],[x,y+1]],500);
    b.vx=.025*Math.cos(i);b.vy=.015*Math.sin(i);
    return b;
  });
  const history=new Map(),pool=[],scratch={};
  return ()=>{
    const begin=process.cpuUsage(),start=performance.now();let state,count=0;
    for(let k=0;k<60;k++){
      const s=contacts(.0025,{iterations:6,history,pool});
      for(const b of cells){
        b.fx=b.fy=b.mz=0;
        b.x=.5+(b.id%36)*.995+.0005*Math.sin(k+b.id);
        b.y=.5+Math.floor(b.id/36)*.995;
        transform(b);
      }
      candidates(cells,(a,b)=>s.pair(a,b,0),scratch);
      state=s.solve();count+=s.rows.length;
    }
    const cpu=process.cpuUsage(begin);return [[performance.now()-start,(cpu.user+cpu.system)/1000],count,state,cells.map(b=>[b.fx,b.fy,b.mz])];
  };
}
const now=await build('./'),old=await build(pathToFileURL(resolve(process.argv[2])).href+'/');
const a=[],b=[];
for(let j=0;j<7;j++){
  const [x,y]=j%2?[now(),old()]:[old(),now()].reverse();
  assert.deepEqual(x.slice(1),y.slice(1));a.push(x[0]);b.push(y[0]);
}
const median=t=>t.slice(2).sort((x,y)=>x-y)[2];
console.log(JSON.stringify({node:process.version,cpu:cpus()[0].model,ms:a,reference:b,median:[0,1].map(i=>median(a.map(x=>x[i]))),old:[0,1].map(i=>median(b.map(x=>x[i])))}));
