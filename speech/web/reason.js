// Two jointly trained neural checks. The support network processes a proposed
// digit, and the contradiction network assesses its strongest alternative.
function checkClaim(pred,c,weights){
 const evalHead=(x,[A,b,C,d])=>d[0]+A.reduce((s,row,i)=>s+C[0][i]*Math.tanh(b[i]+row.reduce((v,w,j)=>v+w*x[j],0)),0);
 const other=pred.scores.map((p,i)=>[p,i]).filter(r=>r[1]!==c).sort((a,b)=>b[0]-a[0])[0][1];
 const u=evalHead(pred.evidence[c],weights.support),v=evalHead(pred.evidence[other],weights.contradict);
 const sig=x=>1/(1+Math.exp(-x));
 return {other,support:sig(u),contradict:sig(v),decision:sig(u-v)};
}
// Two pre-norm Transformer encoder layers. Four heads, 12 dimensions per head.
function attention(x,t){
 const arr=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
 const soft=a=>{const p=a.map(v=>Math.exp(v-Math.max(...a))),s=p.reduce((a,b)=>a+b,0);return p.map(v=>v/s)};
 function linear(a,name){
  const W=t[name+'.weight']||t[name+'_weight'],b=t[name+'.bias']||t[name+'_bias'];
  return b.map((v,i)=>a.reduce((s,w,k)=>s+w*W[i*a.length+k],v));
 }
 const plus=(a,b)=>a.map((v,i)=>v+b[i]);
 function norm(a,name){
  const m=a.reduce((s,v)=>s+v,0)/a.length;
  const d=Math.sqrt(1e-5+a.reduce((s,v)=>s+(v-m)**2,0)/a.length);
  return a.map((v,i)=>(v-m)/d*t[name+'.weight'][i]+t[name+'.bias'][i]);
 }
 function gelu(z){
   const a=Math.abs(z)/Math.SQRT2,r=1/(1+.3275911*a);
   const erf=1-(((((1.061405429*r-1.453152027)*r)+1.421413741)*r-.284496736)*r+.254829592)*r*Math.exp(-a*a);
   return z*.5*(1+Math.sign(z)*erf);
 }
 let rows=arr(8,i=>plus(linear(arr(26,k=>14*x[i*13+(k%13)+(k>=13?104:0)]),'input'),t.pos.slice(i*48,i*48+48)));
 for(let j=0;j<2;j++){
   const name='blocks.'+j+'.';
   const qkv=rows.map(a=>linear(norm(a,name+'norm1'),name+'self_attn.in_proj'));
   rows=rows.map((row,i)=>{
     const value=[];
     for(let h=0;h<48;h+=12){
       const p=soft(qkv.map(a=>{let d=0;for(let k=h;k<h+12;k++)d+=qkv[i][k]*a[k+48];return d/Math.sqrt(12)}));
       for(let k=h;k<h+12;k++)value.push(p.reduce((s,w,u)=>s+w*qkv[u][96+k],0));
     }
     const r=plus(row,linear(value,name+'self_attn.out_proj'));
     return plus(r,linear(linear(norm(r,name+'norm2'),name+'linear1').map(gelu),name+'linear2'));
   });
 }
 const avg=arr(48,i=>rows.reduce((s,r)=>s+r[i],0)/8);
 return soft(linear(norm(avg,'out.0'),'out.1'));
}
if(typeof module!=='undefined')module.exports={checkClaim,attention};
