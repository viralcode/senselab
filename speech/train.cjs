'use strict';
const Net=require(process.argv[2]==='direct'?'./direct.cjs':'./network.js'),fs=require('fs'),assert=require('assert/strict');
const {train:n,validation:v,test:t}=require('./split.json'), N=n+v+t;
const read=(path,T)=>{const b=fs.readFileSync('data/'+path);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)};
const raw=read('keys',Float64Array),tg=read('targets',Float64Array),y=read('y',Uint8Array);
const online=read('online',Int32Array),last=read('final',Int32Array)
const keys=Array.from({length:N},(_,id)=>{const x=raw.subarray(208*id,208*(id+1));x.id=id;return x});
const target=i=>Array.from(tg.subarray(10*i,10*i+10));
class Indexed extends Net {
  links(x){
    const i=this.at; let ids=last,offset=x.id*6;
    if(i>=0){
      ids=online;offset=i*42;
      if(i!==x.id){
        let j=0;while(j<6&&ids[offset+j]!==x.id)j++;
        assert(j<6);
        offset+=6*(j+1);
      }
    }
    const rows=[];
    for(let k=0;k<6;k++){
      const id=ids[offset+k];if(id<0)break;
      const node=this.nodes.get(id);
      let sim=0;
      for(let j=0;j<x.length;j++)sim+=x[j]*node.x[j];
      rows.push({node,sim});
    }
    let sum=Math.exp(.48/.095)
    for(let row of rows){row.weight=Math.exp(row.sim/.095);sum+=row.weight}
    for(let row of rows)row.weight/=sum
    return rows;
  }
}
const full=process.argv[2]!=='episodes',label=process.argv[2]||'beliefs';
const net=new Indexed(keys,full), reference=new Net(keys,full),start=Date.now();
const elapsed=()=>((Date.now()-start)/1000).toFixed(1);
function evaluate(name,stop){
  const p=new Float64Array(10*(stop-n));let right=0;
  for(let i=n;i<stop;i++){
    const pred=net.predict(keys[i]);p.set(pred,(i-n)*10);
    assert(pred.every(Number.isFinite));
    right+=pred.indexOf(Math.max(...pred))===y[i];
    if(i===n+v-1){console.log(name,'validation',right,v);right=0}
  }
  if(stop===N)console.log(name,'test',right,t);
  fs.writeFileSync('data/'+name+'.bin',p);
}
for(let pass=1;pass<=2;pass++){
  for(let i=0;i<n;i++){
    net.at=pass===1?i:-1;
    net.teach(i,target(i));
    if(pass===1&&i<100){
      reference.teach(i,target(i));
      assert.deepEqual(net.predict(keys[i]),reference.predict(keys[i]));
      if(i===99)console.log('100 exact matches against network.js',elapsed());
    }
    if((i+1)%2500===0)console.log(label,pass,i+1,elapsed());
  }
  net.at=-1;
  for(const id of [0,100,7500,n-1,n,n+v,N-1]){
    assert.deepEqual(net.links(keys[id]).map(e=>e.node.id),Net.prototype.links.call(net,keys[id]).map(e=>e.node.id));
  }
  console.log('pass',pass,'memories',net.nodes.size,'concepts',net.beliefs.size,elapsed());
  evaluate(label+pass,pass===1?n+v:N);
}
if(label==='beliefs'){
  const write=(name,A)=>fs.writeFileSync('data/'+name+'.bin',A)
  const Z=new Float64Array(n*10),W=new Float64Array(n*832),V=new Float64Array(n*40);
  for(const m of net.nodes.values()){
    assert(m.count===2&&m.width===4);
    Z.set(m.z,m.id*10);W.set(m.w,m.id*832);V.set(m.v,m.id*40);
  }
  write('Z',Z);write('W',W);write('V',V);
  const B=new Float64Array(8360),C=new Float64Array(40);
  for(const b of net.beliefs.values()){B.set(b.w,b.c*836);C.set(b.v,b.c*4)}
  write('B',B);write('C',C);
  fs.writeFileSync('data/bcounts.json',JSON.stringify(Array.from(net.beliefs.values(),b=>[b.c,b.count])));
}
console.log('complete',label,elapsed())
