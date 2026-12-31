const fs=require('fs'),brain=require('./phone/brain.js')(new Float32Array(fs.readFileSync('phone/weights.bin').buffer))
const support=require('./phone/teach.json'),q=require('./phone/challenge.json'),y=require('./phone/answers.json')
for(let count of [1,5,20]){
 const m=brain.fit(support.flatMap(row=>row.slice(0,count)),support.flatMap((_,k)=>Array(count).fill(k)))
 const hits=q.map((row,i)=>Number(m(row).winner===y[i])).reduce((x,y)=>x+y)
 console.log('Browser model',count,hits,q.length)
}
