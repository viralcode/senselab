const infer=require('./app/neural.js'),gridTask=require('./app/spatial.js')
for(const split of ['arc','arc2']){
  const tasks=require('./app/'+split+'.json'),expected=require('./data/'+split+'-nets.json')
  let mismatch=0,feature=0
  for(const [k,t] of Object.entries(tasks)){
    const a=infer(gridTask(t)),b=expected[k]
    if(a.features.join()!=b.details.neural.features.join())feature++
    if(JSON.stringify(a.neural)!==JSON.stringify(b.pred.neural)){if(mismatch<4)console.log(k,a.features,b.details.neural.features);mismatch++}
  }
  console.log(split,{total:Object.keys(tasks).length,feature,mismatch})
  if(mismatch||feature)process.exitCode=1
}
