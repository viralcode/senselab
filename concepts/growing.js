/* Browser-side associative network. This module sees no transcripts or answer keys. */
class GrowingNet{
  constructor(keys,withBeliefs=true){
    this.size=0;this.labels=[];this.keys=keys; this.nodes=new Map(); this.beliefs=new Map();this.withBeliefs=withBeliefs
  }
  addLabel(name){
    if(this.labels.includes(name))return this.labels.indexOf(name)
    const old=this.size++
    this.labels.push(name)
    for(const n of this.nodes.values()){
      const v=new Float64Array(4*this.size)
      for(let j=0;j<4;j++)v.set(n.v.subarray(j*old,(j+1)*old),j*this.size)
      n.v=v
      for(const key of ['z','evidence']){
        const a=new Float64Array(this.size);a.set(n[key]);n[key]=a
      }
      n.target.push(0)
    }
    return old
  }
  learn(id,name){
    const c=this.addLabel(name)
    const y=Array(this.size).fill(0);y[c]=1
    return this.teach(id,y)
  }
  create(id){
    let s=(301+id*11939)>>>0
    const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}
    const node={id,x:this.keys[id],w:Float64Array.from({length:4*this.keys[id].length},()=>3.46*(rand()-.5)),v:new Float64Array(4*this.size),h:new Float64Array(4),z:new Float64Array(this.size),width:2,count:0}
    this.nodes.set(id,node)
    return node
  }
  forward(m){
    const dim=m.x.length
    m.z.fill(0)
    for(let j=0;j<m.width;j++){
      let d=0
      for(let k=0;k<dim;k++)d+=m.w[j*dim+k]*m.x[k]
      const h=m.h[j]=Math.tanh(d)
      for(let c=0;c<this.size;c++)m.z[c]+=m.v[j*this.size+c]*h
    }
  }
  links(x){
    const rows=[]
    for(const node of this.nodes.values()){
      let sim=0
      for(let j=0;j<x.length;j++)sim+=x[j]*node.x[j]
      rows.push({node,sim})
    }
    rows.sort((a,b)=>b.sim-a.sim)
    rows.length=Math.min(rows.length,6)
    // Residual mass represents an unknown input, with uniform prior logits.
    let sum=Math.exp(.48/.095)
    for(let row of rows){ row.weight=Math.exp(row.sim/.095);sum+=row.weight }
    for(let row of rows)row.weight/=sum
    return rows
  }
  // Each discovered concept has its own scalar MLP driven by acoustic
  // features and its current evidence from the retrieved episode networks.
  concept(c){
    let s=(301+c*47321)>>>0
    const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}
    const dim=this.keys[0].length+1
    const b={c,count:0,w:Float64Array.from({length:dim*4},()=>1.2*(rand()-.5)),v:new Float64Array(4),dim}
    this.beliefs.set(c,b)
    return b
  }
  pooled(edges,x,cache=null){
    const z=new Float64Array(this.size)
    for(const e of edges)for(let k=0;k<this.size;k++)z[k]+=e.weight*e.node.z[k]
    for(const b of this.beliefs.values()){
      const h=new Float64Array(4),evidence=z[b.c]
      for(let j=0;j<4;j++){
        const off=j*b.dim
        let a=evidence*b.w[off+x.length]
        for(let k=0;k<x.length;k++)a+=x[k]*b.w[off+k]
        h[j]=Math.tanh(a)
        z[b.c]+=.45*b.v[j]*h[j]
      }
      if(cache)cache.push({b,h,evidence})
    }
    const top=Math.max(...z)
    let sum=0
    for(let k=0;k<this.size;k++){z[k]=Math.exp(z[k]-top);sum+=z[k]}
    return Array.from(z,v=>v/sum)
  }
  predict(x){return this.pooled(this.links(x),x)}
  teach(id,target){
    const x=this.keys[id]
    const m=this.nodes.get(id)||this.create(id)
    const total=target.reduce((a,b)=>a+b,0)
    if(!m.evidence)m.evidence=new Float64Array(this.size)
    let mass=0
    for(let k=0;k<this.size;k++){m.evidence[k]=.92*m.evidence[k]+target[k]/total;mass+=m.evidence[k]}
    m.target=Array.from(m.evidence,v=>v/mass)
    if(++m.count>=2)m.width=4
    const c=target.indexOf(Math.max(...target))
    if(this.withBeliefs)(this.beliefs.get(c)||this.concept(c)).count++
    const edges=this.links(x)
    const related=edges.filter(e=>e.node!==m&&e.weight>.0001)
    const group=edges.map(e=>e.node)
    // The current lesson plus one rehearsal per nearby memory. Edges point to
    // all retrieved nodes, but only parameters in the local group are trainable.
    const batch=group.map(n=>({x:n.x,edges:this.links(n.x),label:n.target,scale:n===m?1:.2}))
    for(let i=0;i<10;i++){
      for(let node of group){node.g=new Float64Array(this.size);this.forward(node)}
      for(const b of this.beliefs.values()){
        b.gw=new Float64Array(b.w.length);b.gv=new Float64Array(4)
      }
      for(const q of batch){
        const cache=[],p=this.pooled(q.edges,q.x,cache)
        const dz=p.map((s,k)=>q.scale*(s-q.label[k]))
        for(const {b,h,evidence} of cache){
          const d=.45*dz[b.c]
          for(let j=0;j<4;j++){
            b.gv[j]+=d*h[j]
            const t=d*b.v[j]*(1-h[j]*h[j]),off=j*b.dim
            for(let k=0;k<q.x.length;k++)b.gw[off+k]+=t*q.x[k]
            b.gw[off+q.x.length]+=t*evidence
            dz[b.c]+=t*b.w[off+q.x.length]
          }
        }
        for(const e of q.edges)if(e.node.g){
          for(let k=0;k<this.size;k++)e.node.g[k]+=e.weight*dz[k]
        }
      }
      for(const b of this.beliefs.values()){
        for(let j=0;j<4;j++)b.v[j]-=.15*b.gv[j]
        for(let k=0;k<b.w.length;k++)b.w[k]-=.15*b.gw[k]
      }
      for(let n of group)this.update(n,.58)
    }
    for(let n of group){this.forward(n);n.g=null}
    return related.map(e=>({id:e.node.id,similarity:e.sim,share:e.weight}))
  }
  update(n,lr){
    const d=n.x.length
    for(let j=0;j<n.width;j++){
      let internal=0
      const h=n.h[j]
      for(let c=0;c<this.size;c++){
        internal+=n.g[c]*n.v[j*this.size+c]
        n.v[j*this.size+c]-=lr*h*n.g[c]
      }
      internal*=1-h*h
      for(let k=0;k<d;k++)n.w[j*d+k]-=lr*internal*n.x[k]
    }
  }
}
if(typeof module!=='undefined')module.exports=GrowingNet
