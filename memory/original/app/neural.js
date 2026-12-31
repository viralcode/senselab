// Spatial experiences are unique attribute combinations in the demonstrations.
// Assign local IDs by support order so queries cannot affect initialization.
const Net=typeof require==='function'?require('./growing.js'):GrowingNet;
function infer(task){
  const {keys,train,labels,query,dims,support,target}=task;
  const mem=new Net(train.map(i=>keys[i]));
  const ids=train.map((_,i)=>i)
  for(let c of [...new Set(labels)])mem.addLabel(c)
  for(let i of ids)mem.learn(i,labels[i])
  for(let i of ids.slice().reverse())mem.learn(i,labels[i])
  const predictions=[],simple=[],weighted=[],internal=[];
  const best=a=>mem.labels[a.indexOf(Math.max(...a))]
  for(const k of keys){
    const e=mem.links(k),p=mem.pooled(e,k),v=new Float64Array(mem.size);
    if(!p.every(Number.isFinite))throw Error('invalid probabilities')
    for(const {node,weight} of e)v[mem.labels.indexOf(labels[node.id])]+=weight
    predictions.push(best(p));simple.push(labels[e[0].node.id]);weighted.push(best(v))
    internal.push(Array.from(p,x=>Math.round(x*10000)/10000))
  }
  const grids=pred=>{let j=0;return dims.map(([h,w])=>Array.from({length:h},()=>Array.from({length:w},()=>pred[query[j++]])))}
  const coverage=Array.from(new Set(query)).filter(i=>train.includes(i)).length/new Set(query).size
  const fit=support.reduce((a,i,j)=>a+(predictions[i]===target[j]),0)/target.length
  return {neural:grids(predictions),nearest:grids(simple),weighted:grids(weighted),fit,coverage,features:task.features,memories:ids.length}
}
if(typeof module!=='undefined')module.exports=infer
if(typeof require!=='undefined' && require.main===module){
 const rl=require('readline').createInterface({input:process.stdin,crlfDelay:Infinity})
 rl.on('line',line=>process.stdout.write(JSON.stringify(infer(JSON.parse(line)))+'\n'))
}
