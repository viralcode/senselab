const fs=require('fs'),assert=require('assert'),path=require('path');
const root=path.resolve(process.argv[2]||'dist')
const Net=require(root+'/network.js')
const read=f=>JSON.parse(fs.readFileSync(root+'/'+f+'.js','utf8').trim().split(/=(.*);/s)[1])
const cases=read('cases'),d=read('features'),net=new Net(d.keys)
const best=x=>x.indexOf(Math.max(...x))
const test=m=>d.probes.map(x=>best(m.predict(x)))
const count=a=>a.filter((v,i)=>v==d.truth[i]).length
function teach(n,i,guess=cases[i].ans){return n.teach(i,d.images[i][guess])}
const base=net.predict(d.keys[0]);assert(base.every(z=>z===.1))
const other=net.predict(d.keys[9])
teach(net,0)
console.log('Before and after 1 tap, case 1 and 10',base[0],net.predict(d.keys[0])[0],other[0],net.predict(d.keys[9])[0])
assert(net.predict(d.keys[9])[0]>other[0])
let w=net.nodes.get(0).w.slice()
teach(net,9)
assert.notDeepEqual(net.nodes.get(0).w,w)
teach(net,0)
assert(net.nodes.get(0).width===4)
const recovered=new Net(d.keys)
for(let i of [0,9,0])teach(recovered,i)
assert.deepStrictEqual(net.predict(d.keys[0]),recovered.predict(d.keys[0]))
let e=new Net(d.keys)
teach(e,0,1)
assert(best(e.predict(d.keys[0]))===8)
teach(e,0,0)
console.log('Retaught after deliberately incorrect 8',e.predict(d.keys[0]))
assert(best(e.predict(d.keys[0]))===0)
const trained=new Net(d.keys)
const fixed=best(d.images[0][cases[0].ans])
for(let i=0;i<60;i++){
  teach(trained,i)
  if([9,19,29,39,49,59].includes(i))console.log(i+1,'lessons',count(test(trained)),'of 120')
}
let ref=new Net(d.keys)
for(let i=0;i<60;i++){let m=ref.create(i);m.z.set(d.images[i][cases[i].ans])}
console.log('Simple acoustic vote',count(test(ref)),'of 120')
let scores=[],s=123
for(let trial=0;trial<10;trial++){
 const m=new Net(d.keys)
 const ids=cases.map((c,i)=>i)
 for(let j=59;j>0;j--){s=(Math.imul(1664525,s)+1013904223)>>>0;let k=Math.floor(s/4294967296*(j+1));[ids[j],ids[k]]=[ids[k],ids[j]]}
 for(const i of ids)teach(m,i)
 scores.push(count(test(m)))
}
console.log('Random orders',scores.join(','))
let twice=new Net(d.keys)
for(let i=0;i<6;i++){teach(twice,0);console.log('repeat',i+1,twice.predict(d.keys[0])[0])}
for(let i=0;i<2;i++){teach(twice,0,1);console.log('conflict',i+1,twice.predict(d.keys[0])[0])}
const abl=new Net(d.keys,false)
for(let i=0;i<60;i++)teach(abl,i)
console.log('No concept network',count(test(abl)),'of 120')
