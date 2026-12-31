// One experience per selected demonstration cell, one growing output per color.
const Net=require('./growing.js'), tasks=require('./data/'+process.argv[2]+'.json'),fs=require('fs')
function feat(g,i,j,h,w){
 const H=g.length,W=g[0].length,r=Math.floor((i+.5)*H/h),c=Math.floor((j+.5)*W/w),a=[]
 for(const [di,dj] of [[0,0],[0,1],[0,-1],[1,0],[-1,0],[1,1],[1,-1],[-1,1],[-1,-1]]){
  const v=g[r+di]?.[c+dj]??10
  for(let k=0;k<11;k++)a.push(v===k?(!di&&!dj?2:1):0)
 }
 const u=(i+.5)/h,v=(j+.5)/w;a.push(u,v,1-u,1-v)
 const z=Math.hypot(...a);return Float64Array.from(a,q=>q/z)
}
function dim(pairs,size){
 if(pairs.every(([x,y])=>x===y))return size
 if(pairs.every(([x,y])=>y===pairs[0][1]))return pairs[0][1]
 if(pairs.every(([x,y])=>y*pairs[0][0]===x*pairs[0][1]))return Math.max(1,Math.min(30,Math.round(size*pairs[0][1]/pairs[0][0])))
 return size
}
let seed=7834
function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
const out={}
for(const [k,{train,queries}] of Object.entries(tasks)){
 const cells=[]
 for(const {input:g,output:t} of train)for(let i=0;i<t.length;i++)for(let j=0;j<t[0].length;j++)cells.push([g,i,j,t.length,t[0].length,t[i][j]])
 for(let i=cells.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[cells[j],cells[i]]=[cells[i],cells[j]]}
 const selected=cells.slice(0,48),model=new Net(selected.map(x=>feat(...x)))
 selected.forEach((row,i)=>model.learn(i,row[5]))
 out[k]=queries.map(g=>{
   const h=dim(train.map(({input:x,output:y})=>[x.length,y.length]),g.length)
   const w=dim(train.map(({input:x,output:y})=>[x[0].length,y[0].length]),g[0].length)
   return Array.from({length:h},(_,i)=>Array.from({length:w},(_,j)=>{
     const p=model.predict(feat(g,i,j,h,w));return model.labels[p.indexOf(Math.max(...p))]
   }))
 })
}
fs.writeFileSync('data/'+process.argv[2]+'-old.json',JSON.stringify(out))
