// Both the personalized notebook and the RE-ARC exercise learn locally.
const MemoryBrain=(()=>{
 const describe=typeof require==='function'?require('./features.js'):describePair
 const unit=a=>{let d=0;for(let x of a)d+=x*x;d=Math.sqrt(d)||1;return Float32Array.from(a,x=>x/d)}
 const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
 function layer(x,w,b){
  const y=Float64Array.from(b)
  for(let i=0;i<x.length;i++)if(x[i])for(let j=0;j<y.length;j++)y[j]+=x[i]*w[i*y.length+j]
  return Float32Array.from(y,s=>Math.max(0,s))
 }
 function encoder(data){
  let at=0
  const take=n=>data.subarray(at,(at+=n)),mu=take(159),sd=take(159),w=take(159*256),b=take(256),v=take(256*96),c=take(96),proj=take(255*8),params=take(1000*4*9)
  if(data.length!==at)throw Error('Incomplete network file')
  function encode(pair){
   const x=Float32Array.from(describe(pair),(n,i)=>Math.min(5,Math.max(-5,(n-mu[i])/sd[i])))
   return unit([...unit(layer(layer(x,w,b),v,c)),...unit(x)])
  }
  function links(x,keys){
   let top=[]
   for(let i=0;i<keys.length;i++){
    const sim=dot(x,keys[i]);if(top.length>=6&&sim<=top[5].sim)continue
    top.push({i,sim});top.sort((a,b)=>b.sim-a.sim);if(top.length>6)top.pop()
   }
   let sum=0;for(let e of top)sum+=e.a=Math.exp((e.sim-top[0].sim)/.045)
   for(let e of top)e.a/=sum
   return top
  }
  function fit(pairs,labels){
   if(!pairs.length||pairs.length>1000)throw Error('Choose between 1 and 1,000 examples')
   const keys=pairs.map(encode),classes=[...new Set(labels)],y=labels.map(l=>classes.indexOf(l))
   const nodes=keys.map((k,i)=>{
    let q=new Float64Array(9);q[8]=1
    for(let j=0;j<8;j++)for(let t=0;t<k.length;t++)q[j]+=k[t]*proj[t*8+j]
    return {x:unit(q),v:new Float64Array(4),w:params.slice(i*36,(i+1)*36),h:new Float64Array(4),edges:links(k,keys)}
   })
   function forward(n,width){
    n.value=2;n.grad=0
    for(let j=0;j<width;j++){
     let t=0;for(let a=0;a<9;a++)t+=n.x[a]*n.w[9*j+a]
     n.h[j]=Math.tanh(t);n.value+=n.h[j]*n.v[j]
    }
   }
   function score(edges){
    const s=new Float64Array(classes.length)
    for(let e of edges)s[y[e.i]]+=e.a*nodes[e.i].value
    return s
   }
   for(let step=0;step<10;step++){
    const width=step===0?2:4
    nodes.forEach(n=>forward(n,width))
    nodes.forEach((n,r)=>{
     const p=score(n.edges);let z=0
     for(let i=0;i<p.length;i++)z+=p[i]=Math.exp(p[i])
     for(let e of n.edges)nodes[e.i].grad+=e.a*(p[y[e.i]]/z-Number(y[e.i]===y[r]))
    })
    for(let n of nodes){
     const g=.45*Math.max(-2,Math.min(2,n.grad))
     for(let j=0;j<width;j++){
      let d=g*n.v[j]*(1-n.h[j]*n.h[j])
      for(let a=0;a<9;a++)n.w[9*j+a]-=d*n.x[a]
      n.v[j]-=g*n.h[j]
     }
    }
   }
   nodes.forEach(n=>forward(n,4))
   return pair=>{
    const edges=links(encode(pair),keys),s=score(edges)
    const winner=classes[s.indexOf(Math.max(...s))]
    return {winner,closest:edges.find(e=>labels[e.i]===winner)?.i??edges[0].i}
   }
  }
  return {fit,encode}
 }
 return encoder
})()
if(typeof module!=='undefined')module.exports=MemoryBrain
