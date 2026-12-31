const fs=require('fs'),assert=require('assert/strict'),GrowingNet=require('./growing.js'),groups=require('./clusters.js');
const {classes,test,trials,cut}=require('./trials.json');
function read(name,Type){const b=fs.readFileSync('data/'+name+'.bin');return new Type(b.buffer,b.byteOffset,b.length/Type.BYTES_PER_ELEMENT)}
const x=read('x',Float64Array),y=read('y',Uint8Array),keys=Array.from(y,(_,i)=>x.subarray(i*208,i*208+208));
const arg=a=>a.indexOf(Math.max(...a));
let results=[];
for(const {unlabeled,support} of trials){
 const clusters=groups(unlabeled.map(i=>keys[i]),cut);
 const net=new GrowingNet(keys);
 const metric={};
 for(let round=0;round<50;round++){
   for(const i of support[round])net.learn(i,classes[y[i]]);
   if(![1,5,20,50].includes(round+1))continue;
   const out={net:0,nearest:0,vote:0};
   for(const j of test){
     const edges=net.links(keys[j]),pred=net.pooled(edges,keys[j]);
     assert(pred.every(Number.isFinite))
     out.net+=net.labels[arg(pred)]===classes[y[j]];
     out.nearest+=y[edges[0].node.id]===y[j];
     const vote=Array(5).fill(0);
     for(const e of edges)vote[y[e.node.id]]+=e.weight;
     out.vote+=arg(vote)===y[j];
   }
   metric[round+1]=out;
 }
 results.push({clusters,metric});console.log(results.length,clusters.length,metric[50]);
 fs.writeFileSync('speech.json',JSON.stringify(results));
}
