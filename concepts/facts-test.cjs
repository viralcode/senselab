const assert=require('node:assert/strict'),Facts=require('./web/facts.js');
let total=0;
for(let i=0;i<100;i++){
 const f=new Facts(),w='v'+i,thing='x'+i,owner='p'+i
 function check(q,a){const r=f.ask(q);assert.equal(r.answer,a);total++}
 f.put(thing+' is a '+w);f.put('a '+w+' is a machine');f.put('a machine can roll')
 check('Can '+thing+' roll?','Yes.');check('Can '+thing+' swim?', 'I don’t know.')
 f.put(thing+' cannot roll');check('Can '+thing+' roll?','No.')
 f.put(owner+' carries '+thing);f.put(owner+' is in city'+i)
 check('Where is '+thing+'?','city'+i)
 f.put('Actually, '+owner+' moved to harbor'+i)
 check('Where is '+thing+'?','harbor'+i);check('Where was '+thing+' before?','city'+i)
 for(const v of ['ab','cd']){f.put(v+' is a '+w);f.put(v+' can float')}
 assert.equal(f.ask('Can '+thing+' float?').status,'Hypothesis');total++
 f.put('cd cannot float');assert.equal(f.ask('Can '+thing+' float?').status,'Conflicting examples');total++
 f.put('harbor'+i+' is in '+thing);check('Where is '+thing+'?','I don’t know.')
}
console.log(total,'template checks passed, nine checks repeated with renamed entities.')
