// Pure numerical inference. This file never receives the filename or target digit.
const normed=a=>{const d=Math.max(1e-12,Math.hypot(...a));return a.map(v=>v/d)};
function encodeSound(raw,filter){
  // 16 kHz to 8 kHz, then find the active part.
  let x=new Float64Array(Math.ceil(raw.length/2));
  for(let i=0;i<x.length;i++)for(let k=-20;k<=20;k++)x[i]+=(raw[2*i+k]||0)*filter[20+k];
  const e=Array.from({length:Math.ceil(x.length/80)},(_,i)=>Math.sqrt(x.subarray(i*80,i*80+80).reduce((s,v)=>s+v*v,0)/80));
  const sort=e.slice().sort((a,b)=>a-b),p=.1*(e.length-1),q=Math.floor(p),peak=Math.max(...e);
  if(peak<1e-10)throw Error('This recording is silent.');
  const floor=sort[q]+(p-q)*(sort[q+1]-sort[q]);
  const th=Math.min(.3*peak,Math.max(.075*peak,2.5*floor)),a=Math.max(0,(e.findIndex(v=>v>th)-3)*80),b=Math.min(x.length,(e.findLastIndex(v=>v>th)+4)*80);
  if(b-a>=800)x=x.slice(a,b);
  x=Float32Array.from(x);
  const amp=x.reduce((s,v)=>Math.max(s,Math.abs(v)),0)+1e-8;
  const buf=new Float64Array(x.length+200);
  for(let i=0;i<x.length;i++)buf[i+100]=(x[i]-.97*(x[i-1]||0))/amp;
  const make=(n,f)=>Array.from({length:n},(_,i)=>f(i)),pi=Math.PI;
  const edges=make(34,i=>700*(Math.exp(Math.log(1+60/700)+i/33*Math.log(4700/760))-1));
  const filt=make(32,j=>make(129,k=>Math.max(0,Math.min((k*31.25-edges[j])/(edges[j+1]-edges[j]),(edges[j+2]-k*31.25)/(edges[j+2]-edges[j+1])))));
  const real=make(129,k=>make(200,j=>Math.cos(2*pi*k*j/256)*(.5-.5*Math.cos(2*pi*j/199))));
  const imag=make(129,k=>make(200,j=>Math.sin(2*pi*k*j/256)*(.5-.5*Math.cos(2*pi*j/199))));
  const n=Math.floor(x.length/80)+1;
  const f=make(n,t=>{
    const power=make(129,k=>{let u=0,v=0;for(let j=0;j<200;j++){u+=real[k][j]*buf[80*t+j];v+=imag[k][j]*buf[80*t+j]}return u*u+v*v});
    const logs=filt.map(row=>Math.log(row.reduce((s,w,j)=>s+w*power[j],0)+1e-7));
    return make(13,k=>logs.reduce((s,w,j)=>s+.25*w*Math.cos(pi*(j+.5)*(k+1)/32),0)*(1+10*Math.sin((k+1)*pi/22)));
  });
  let offset=0;const traj=make(8,i=>{let len=Math.floor(n/8)+(i<n%8?1:0);let rows=f.slice(offset,offset+len);offset+=len;return make(13,k=>rows.reduce((s,r)=>s+r[k],0)/len)});
  const mu=make(13,k=>traj.reduce((s,r)=>s+r[k],0)/8);
  return normed([...normed(traj.flat()),...normed(traj.map(r=>r.map((v,k)=>v-mu[k])).flat())]);
}
function recognize(x,{keys,Z,B,C}){
 const top=[];let id=0;
 for(const chunk of keys)for(let offset=0;offset<chunk.length;offset+=208,id++){
   let sim=0;for(let k=0;k<208;k++)sim+=x[k]*chunk[offset+k];
   if(top.length<6||sim>top[5].sim){
     top.push({sim,id});top.sort((a,b)=>b.sim-a.sim);if(top.length>6)top.pop();
   }
 }
 if(id!==30485||Z.length!==id*10||B.length!==8360||C.length!==40)throw Error('Model download incomplete. Reload and try again.');
 const sum=top.reduce((s,e)=>s+Math.exp(e.sim/.095),Math.exp(.48/.095));
 const z=Array(10).fill(0);
 for(const e of top)for(let c=0;c<10;c++)z[c]+=Math.exp(e.sim/.095)/sum*Z[10*e.id+c];
 const pool=z.map(v=>Math.exp(v-Math.max(...z))),ps=pool.reduce((u,v)=>u+v,0);
 const evidence=z.map((_,c)=>{
    let count=0,mass=0,peak=0;
    for(const e of top){
      const a=Z.subarray(10*e.id,10*e.id+10);
      if(a.indexOf(Math.max(...a))===c){count++;mass+=Math.exp(e.sim/.095)/sum;peak=Math.max(peak,e.sim)}
    }
    return [0,pool[c]/ps,count/6,mass,peak,top[0].sim];
 });
 const before=z.indexOf(Math.max(...z));
 for(let c=0;c<10;c++){
   const evidence=z[c];
   for(let j=0;j<4;j++){
     const row=4*c+j,off=row*209;let h=B[off+208]*evidence;
     for(let k=0;k<208;k++)h+=B[off+k]*x[k];
     z[c]+=.45*C[row]*Math.tanh(h);
   }
 }
 const p=z.map(v=>Math.exp(v-Math.max(...z))),s=p.reduce((u,v)=>u+v,0);
 evidence.forEach((r,i)=>r[0]=p[i]/s);
 return {evidence,scores:p.map(v=>v/s),best:p.indexOf(Math.max(...p)),before,ids:top.map(t=>t.id)};
}
if(typeof module!=='undefined')module.exports={encodeSound,recognize};
