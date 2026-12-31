'use strict'
function network(n,net,edges,features,ids){
 let offset=0
 const read=d=>net.subarray(offset,(offset+=d)),mean=read(13),sd=read(13),A=read(13*24),b=read(24),c=read(24),x=read(n*9),W=read(n*36),V=read(n*4)
 if(offset!==net.length||edges.length!==6*n||features.length!==ids.length*13)throw Error('The model file is incomplete.')
 const memo=new Map()
 function local(i){
  if(memo.has(i))return memo.get(i)
  let s=0
  for(let j=0;j<4;j++){
   let a=0
   for(let t=0;t<9;t++)a+=x[i*9+t]*W[36*i+9*j+t]
   s+=Math.tanh(a)*V[4*i+j]
  }
  memo.set(i,s);return s
 }
 return row=>{
  const out=[]
  for(let j=0;j<64;j++){
   const r=row*64+j,id=ids[r],hidden=Array.from(b)
   for(let t=0;t<13;t++){
    const v=Math.max(-5,Math.min(5,(features[13*r+t]-mean[t])/sd[t]))
    for(let k=0;k<24;k++)hidden[k]+=A[t*24+k]*v
   }
   let base=0,peers=0
   for(let k=0;k<24;k++)base+=Math.max(hidden[k],0)*c[k]
   for(let u=1;u<6;u++)peers+=.09*local(edges[6*id+u])
   out.push({id,words:features[r*13],context:features[r*13+1],linked:base+.55*local(id)+peers})
  }
  return out
 }
}
if(typeof module!=='undefined')module.exports=network
