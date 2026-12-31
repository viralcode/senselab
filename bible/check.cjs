const fs=require('fs'),network=require('./web/network.js'),meta=require('./web/meta.json'),verses=require('./web/verses.json'),grades=require('./web/grade.json'),saved=require('./predictions.json')
function data(name,type){const buf=fs.readFileSync('./web/'+name+'.bin');return new type(buf.buffer,buf.byteOffset,buf.byteLength/type.BYTES_PER_ELEMENT)}
const predict=network(meta.n,data('net',Float32Array),data('edges',Uint16Array),data('features',Float32Array),data('ids',Uint16Array))
for(const mode of ['linked','words','context']){
 let diff=0,total=0,hits=[0,0,0,0]
 for(let i=0;i<grades.length;i++){
  const out=predict(i).sort((a,b)=>b[mode]-a[mode])
  const expected=saved[verses[i+meta.n][0]][mode]
  if(expected.join(' ')!==out.slice(0,10).map(x=>verses[x.id][0]).join(' '))diff++
  if(grades[i].length){
   total++
   for(const [j,n] of [1,3,5,10].entries())if(out.slice(0,n).some(x=>grades[i].includes(x.id)))hits[j]++
  }
 }
 console.log(mode,total,hits,diff,'different top-10 lists')
 if(meta.counts[mode].join()!=hits.join()||total!==meta.test)process.exitCode=1
}
