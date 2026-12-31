'use strict';
// Identical feature extraction in Node and in the browser. No task ID, query or answer.
function describePair({input:a,output:b}){
 const f=[]
 function stats(g){
  const h=g.length,w=g[0].length,n=h*w,hist=Array(10).fill(0),edge=Array(10).fill(0)
  let x=0,y=0,u=0,v=0,d=0,four=0,rows=0,cols=0,ur=0,uc=0
  for(let i=0;i<h;i++){
   const s=new Set(g[i]);rows+=s.size;ur+=+(s.size===1)
   for(let j=0;j<w;j++){
    const c=g[i][j];hist[c]++
    if(!i||!j||i===h-1||j===w-1)edge[c]++
    if(i&&g[i-1][j]!==c)x++
    if(j&&g[i][j-1]!==c)y++
    if(g[h-i-1][j]===c)u++
    if(g[i][w-j-1]===c)v++
    if(i&&j){d+=+(g[i-1][j-1]===c);four+=+(g[i-1][j]===c&&g[i][j-1]===c&&g[i-1][j-1]===c)}
   }
  }
  for(let j=0;j<w;j++){const s=new Set(g.map(r=>r[j]));cols+=s.size;uc+=+(s.size===1)}
  const cnt=hist.filter(Boolean).length
  const sorted=hist.slice().sort((a,b)=>b-a)
  const dom=hist.indexOf(sorted[0])
  f.push(h/30,w/30,+ (h===w),+(h===1),+(w===1),cnt/10,Math.log1p(n)/7,x/n,y/n,u/n,v/n,+(u===n),+(v===n),d/n,four/n,rows/h/10,cols/w/10,ur/h,uc/w,edge[dom]/(2*h+2*w),hist.filter(t=>t===1).length/10)
  for(const q of sorted.slice(0,6))f.push(q/n)
  for(const q of hist)f.push(q/n,+(q>0))
  return {h,w,hist,n,dom,cnt}
 }
 const A=stats(a),B=stats(b)
 f.push(Math.log(A.h/B.h),Math.log(A.w/B.w),+(A.h===B.h),+(A.w===B.w),+(A.h===B.w&&A.w===B.h),+(A.dom===B.dom),(A.cnt-B.cnt)/10)
 for(const [i,j] of [[A.h,B.h],[A.w,B.w]]) f.push(+(i%j===0),+(j%i===0),+(i===2*j),+(j===2*i),+(i===2*j+1),+(j===2*i+1))
 for(let c=0;c<10;c++)f.push(+(A.hist[c]>0&&B.hist[c]===0),+(A.hist[c]===0&&B.hist[c]>0))
 let change=0,add=0,del=0,trans=new Set(),from=new Set(),to=new Set(),diffrow=new Set(),diffcol=new Set()
 if(A.w===B.w&&A.h===B.h)
  for(let i=0;i<A.h;i++)for(let j=0;j<A.w;j++){
   let l=a[i][j],r=b[i][j]
   if(l===r)continue
   change++;add+=+(l===A.dom);del+=+(r===A.dom)
   trans.add(l*10+r);from.add(l);to.add(r);diffrow.add(i);diffcol.add(j)
  }
 f.push(change/A.n,add/A.n,del/A.n,add/(change||1),del/(change||1),trans.size/10,from.size/10,to.size/10,diffrow.size/A.h,diffcol.size/A.w)
 for(let k=0;k<8;k++){
  let match=0
  for(let i=0;i<B.h;i++)for(let j=0;j<B.w;j++){
   let y=(i+.5)/B.h,x=(j+.5)/B.w
   if(k&1)y=1-y
   if(k&2)x=1-x
   if(k&4)[y,x]=[x,y]
   match+=+(a[Math.floor(y*A.h)][Math.floor(x*A.w)]===b[i][j])
  }
  f.push(match/B.n,+(match===B.n))
 }
 return f
}
if(typeof module!=='undefined')module.exports=describePair
