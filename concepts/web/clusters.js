// Average-link clustering with a data-dependent number of groups. No class names.
function groups(keys,cut){
  const n=keys.length;
  const sim=keys.map(()=>new Float64Array(n));
  const result=keys.map((_,i)=>[i])
  for(let i=0;i<n;i++)for(let j=0;j<i;j++){
    let s=0;for(let k=0;k<keys[i].length;k++)s+=keys[i][k]*keys[j][k]
    sim[i][j]=sim[j][i]=s
  }
  while(true){
    let best=cut,a=-1,b=-1;
    for(let i=0;i<n;i++)if(result[i])for(let j=0;j<i;j++)if(result[j]&&sim[i][j]>best){a=i;b=j;best=sim[i][j]}
    if(a<0)break;
    const u=result[a].length,v=result[b].length
    for(let k=0;k<n;k++)if(result[k]&&k!==a&&k!==b)sim[a][k]=sim[k][a]=(u*sim[a][k]+v*sim[b][k])/(u+v)
    result[a].push(...result[b]);result[b]=null
  }
  return result.filter(x=>x).sort((a,b)=>b.length-a.length)
}
if(typeof module!=='undefined')module.exports=groups;
