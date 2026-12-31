// Same attribute order and greedy criterion as spatial.py. No answer-key inputs.
'use strict';
function encodeGrid(g,h,w){
 const n=g.length,m=g[0].length,dirs=[[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[1,1],[-1,1],[1,-1]];
 const hist=Array(10).fill(0);for(const r of g)for(const c of r)hist[c]++;
 const bg=hist.indexOf(Math.max(...hist)),rows=g.map((r,i)=>r.map((color,j)=>{
   let a={color,foreground:+(color!==bg)}
   const put=(name,v)=>a[name]=Number(v)
   const add=(name,z)=>{put(name,z);put(name+'_diff',z!==color)}
   add('horizontal_flip',g[i][m-1-j]);add('vertical_flip',g[n-1-i][j]);add('turn',g[n-1-i][m-1-j])
   if(n===m){add('transpose',g[j][i]);add('antidiagonal',g[n-1-j][m-1-i]);add('rotate',g[n-1-j][i]);add('rotate_back',g[j][m-1-i])}
   put('frequency',hist[color]);put('singleton',hist[color]===1);put('frequency_rank',hist.filter(x=>x>hist[color]).length)
   put('boundary',Math.min(i,n-1-i,j,m-1-j)===0)
   for(const [k,r,d] of [['row',i,n],['col',j,m]]){
     const dist=Math.min(r,d-1-r)
     put(k+'_edge',dist===0);put(k+'_depth',dist);put(k+'_half',Math.sign(2*r-d+1)+1);put(k+'_mid',2*r===d-1);put(k+'_odd',r%2)
   }
   for(const [k,r] of [['sum',i+j],['diff',i-j]])for(let z=2;z<=6;z++)put(k+z,(r%z+z)%z)
   const ray=[],near=[]
   dirs.forEach(([di,dj],num)=>{
     let u=i+di,v=j+dj,y=g[u]?.[v]??10
     near.push(y);put('adj'+num,y);put('same'+num,y===color);put('occupied'+num,y!==bg&&y!==10)
     while(g[u]?.[v]===bg){u+=di;v+=dj}
     const b=g[u]?.[v]??10;ray.push(b);put('ray'+num,b);put('sees'+num,b<10)
     if(num%2){const x=ray[num-1];put('line'+num,Math.min(x,b));put('between'+num,x<10&&b<10);put('bridge'+num,x===b?x:10)}
   })
   for(const [lab,values] of [['ray',ray],['near',near]])for(const [type,x] of [['cross',values.slice(0,4)],['all',values],['diagonal',values.slice(4)]]){
     const k=lab+type,p=x.filter(e=>e<10&&e!==bg)
     put(k+'count',p.length);put(k+'any',p.length>0);put(k+'min',Math.min(10,...p));put(k+'max',Math.max(-1,...p)+1);put(k+'match',x.filter(v=>v===color).length)
     for(let c=0;c<10;c++)put(k+'has'+c,x.includes(c))
   }
   for(const [name,line] of [['vertical',g.map(a=>a[j])],['horizontal',r]]){
     const p=line.filter(c=>c!==bg);put(name+'num',p.length);put(name+'full',p.length>0);put(name+'min',Math.min(10,...p))
     for(let c=0;c<10;c++){put(name+'has'+c,line.includes(c));put(name+'count'+c,line.filter(x=>x===c).length)}
   }
   return a
 }))
 const tags=['size','height','width','solid','square','single','largest','smallest','border','tall','odd','thin']
 for(const kind of ['ink','empty','one'])for(const link of [1,2]){
   const seen=new Set(),groups=new Map()
   for(let i=0;i<n;i++)for(let j=0;j<m;j++){
     for(const tag of tags)rows[i][j][kind+link+'_'+tag]=0
     const color=g[i][j]
     const ok=v=>v!==undefined&&(kind==='ink'?v!==bg:kind==='empty'?v===bg:v===color)
     if(seen.has(i*m+j)||!ok(color))continue
     const list=[[i,j]];seen.add(i*m+j)
     for(const [x,y] of list)for(const [di,dj] of dirs.slice(0,4*link)){
       const u=x+di,v=y+dj
       if(ok(g[u]?.[v])&&!seen.has(u*m+v)){seen.add(u*m+v);list.push([u,v])}
     }
     const k=kind==='one'?color:0
     if(!groups.has(k))groups.set(k,[])
     groups.get(k).push(list)
   }
   for(const lists of groups.values()){
     const sizes=lists.map(a=>a.length)
     for(const list of lists){
       const x=list.map(p=>p[0]),y=list.map(p=>p[1]),sz=list.length
       const H=Math.max(...x)-Math.min(...x)+1,W=Math.max(...y)-Math.min(...y)+1
       const vals=[sz,H,W,sz===H*W,H===W,sz===1,sz===Math.max(...sizes),sz===Math.min(...sizes),x.includes(0)||x.includes(n-1)||y.includes(0)||y.includes(m-1),H>W,sz%2,Math.min(H,W)===1]
       for(const [i,j] of list)tags.forEach((t,k)=>rows[i][j][kind+link+'_'+t]=+vals[k])
     }
   }
 }
 const out=[]
 for(let i=0;i<h;i++)for(let j=0;j<w;j++)out.push({...rows[Math.floor((i+.5)*n/h)][Math.floor((j+.5)*m/w)],
   tile:g[i%n][j%m],fliptile:g[i%n][m-1-j%m],nearest_top:g[Math.floor(i*n/h)][Math.floor(j*m/w)],transpose_tile:g[j%n][i%m],corner:g[Math.min(i,n-1)][Math.min(j,m-1)]})
 return out
}
function gridTask({train,queries}){
 const shape=g=>[g.length,g[0].length],clamp=x=>Math.min(30,Math.max(1,x))
 function dimension(x,i){
   const pairs=train.map(t=>[shape(t.input)[i],shape(t.output)[i]])
   if(pairs.every(([a,b])=>a===b))return x
   if(pairs.every(([a,b])=>b===pairs[0][1]))return pairs[0][1]
   for(let k=1;k<=7;k++)for(const z of [0,-1,1,-2,2]){
     if(pairs.every(([a,b])=>a*k+z===b))return clamp(x*k+z)
     if(pairs.every(([a,b])=>Math.floor((a+z)/k)===b))return clamp(Math.floor((x+z)/k))
   }
   return x
 }
 const dims=queries.map(g=>shape(g).map(dimension))
 const blocks=train.map(t=>encodeGrid(t.input,...shape(t.output))).concat(queries.map((q,i)=>encodeGrid(q,...dims[i])))
 const names=Object.keys(blocks[0][0]).filter(k=>blocks.every(b=>k in b[0]))
 const rows=blocks.flat(),target=train.flatMap(t=>t.output.flat()),n=target.length
 const vals=names.map(k=>Int32Array.from(rows.slice(0,n),r=>r[k]))
 const levels=vals.map(v=>Math.max(...v)+1),chosen=[],features=[]
 let group=new Int32Array(n),ng=1
 function entropy(f){let s=0;for(const v of f.values())s+=v*Math.log(v);return s}
 const tally=new Map()
 for(const y of target)tally.set(y,1+(tally.get(y)||0))
 let H=n*Math.log(n)-entropy(tally)
 for(let step=0;step<7&&H>1e-5;step++){
   let gain=0,best=null
   for(let j=0;j<names.length;j++){
     if(chosen.includes(j))continue
     const x=vals[j],p=new Map(),q=new Map(),z=new Int32Array(n)
     for(let i=0;i<n;i++){
       const pair=group[i]*levels[j]+x[i],label=pair*10+target[i]
       z[i]=pair;p.set(pair,(p.get(pair)||0)+1);q.set(label,(q.get(label)||0)+1)
     }
     if(p.size===ng)continue
     const h=entropy(p)-entropy(q),score=(H-h)/(1+.045*(p.size-ng))
     if(score>gain+1e-6){gain=score;best={j,h,z,p}}
   }
   if(!best)break
   chosen.push(best.j);H=best.h;ng=best.p.size
   const lookup=new Map(Array.from(best.p.keys(),(v,i)=>[v,i]))
   group=best.z.map(v=>lookup.get(v));if(ng>=71)break
 }
 if(!chosen.length)chosen.push(0)
 for(const j of chosen)features.push(names[j])
 const ids=rows.map(row=>features.map(k=>row[k]))
 const compare=(a,b)=>{for(let i=0;i<a.length;i++)if(a[i]!==b[i])return a[i]-b[i];return 0}
 const distinct=[...new Map(ids.map(x=>[x.join(),x])).values()].sort(compare),look=new Map(distinct.map((x,i)=>[x.join(),i]))
 const inv=ids.map(x=>look.get(x.join())),hist=distinct.map(()=>Array(10).fill(0)),count=distinct.map(()=>0)
 target.forEach((y,i)=>{hist[inv[i]][y]++;count[inv[i]]++})
 const used=count.map((_,i)=>i).filter(i=>count[i]).sort((a,b)=>count[b]-count[a]).slice(0,96)
 const allowed=features.map((_,j)=>[...new Set(used.map(i=>distinct[i][j]))].sort((a,b)=>a-b))
 const keys=distinct.map(x=>{const a=allowed.flatMap((v,j)=>v.map(el=>+(el===x[j]))),d=Math.max(1,Math.sqrt(a.reduce((s,v)=>s+v,0)));return a.map(v=>v/d)})
 return {keys,dims,features,train:used,labels:used.map(i=>hist[i].indexOf(Math.max(...hist[i]))),support:inv.slice(0,n),query:inv.slice(n),target}
}
if(typeof module!=='undefined')module.exports=gridTask
