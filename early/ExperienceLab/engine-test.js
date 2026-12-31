'use strict';
/* Run with node --test engine-test.js (Node.js 20+, no packages). */
const test = require('node:test');
const assert = require('node:assert/strict');
const {ExperienceGraph} = require('./engine.js');

function trained(rows, mode='mutual') {
  const model = new ExperienceGraph({seed:17,mode});
  for (const row of rows) model.teach(...row);
  return model;
}
const related = [['amber glass','safe'], ['amber wax','fragile'], ['spoon cover','other']];
const compositional = [
  ['kiv mip sol','blue | circle | one'], ['dax tov sol','red | triangle | one'],
  ['dax mip sol','red | circle | one'], ['kiv mip bin','blue | circle | two'],
];

function checkGradients(model, indices, focus) {
  const {g} = model._loss(indices,focus,true);
  const eps = 1e-5;
  let checked = 0, worst = 0;
  const peak = {W:0,V:0,gate:0};
  // Differentiate the scalar objective independently for EVERY coordinate.
  // The blocked mode intentionally uses a modified derivative, so this
  // central-difference test is restricted to the mutual objective.
  function checkVector(row, grad, type) {
    assert.equal(row.length,grad.length);
    for (let i=0; i<row.length; i++) {
      const old = row[i];
      let plus, minus;
      try {
        row[i] = old + eps;
        plus = model._loss(indices, focus, false).loss;
        row[i] = old - eps;
        minus = model._loss(indices, focus, false).loss;
      } finally {
        row[i] = old;
      }
      const numeric = (plus-minus)/(2*eps);
      const err = Math.abs(grad[i]-numeric);
      assert.ok(err < 1e-7, type+'['+i+'] gradient '+grad[i]+' vs finite difference '+numeric);
      checked++;
      worst = Math.max(worst,err);
      peak[type] = Math.max(peak[type], Math.abs(grad[i]));
    }
  }
  for (const [i,node] of model.nodes.entries()) {
    for (const name of ['W','V']) {
      node[name].forEach((row,j) => checkVector(row,g[i][name][j],name));
    }
    checkVector(node.gate,g[i].gate,'gate');
  }
  assert.equal(checked,model.info().weights);
  for (const [type,value] of Object.entries(peak))
    assert.ok(value>1e-7,'No measurable '+type+' derivative');
  return {checked,worst};
}

test('internal, output and gate gradients agree with central differences', t => {
  const single = checkGradients(trained(related),[0],null);
  const multi = checkGradients(trained(compositional),null,new Set(['kiv','tov']));
  t.diagnostic((single.checked+multi.checked)+' coordinates, maximum absolute error '+
    Math.max(single.worst,multi.worst).toExponential(3));
});

test('each isolated loss reaches its peer and leaves an unrelated node alone', () => {
  const m = trained(related);
  const blocked = trained(related,'blocked');
  for (const [source,peer] of [[1,2],[2,1]]) {
    const impacts = m.probe(source).impacts;
    assert.deepEqual(impacts.map(p=>p.id).sort(),[1,2]);
    for (const p of impacts) assert.ok(p.hidden>0 && p.output>0 && p.gate>0);
    // With peer parameter gradients blocked, link weights remain trainable.
    const isolated = blocked.probe(source).impacts.find(i=>i.id===peer);
    assert.equal(isolated?.hidden ?? 0,0);
    assert.equal(isolated?.output ?? 0,0);
    // Also verify actual parameter changes after a single-source update.
    const copy = ExperienceGraph.fromJSON(m.toJSON());
    const snapshot = copy.toJSON().nodes;
    copy._apply(copy._loss([source-1]).g,0.2);
    assert.notDeepEqual(copy.nodes[peer-1].W,snapshot[peer-1].W);
    assert.notDeepEqual(copy.nodes[peer-1].V,snapshot[peer-1].V);
    assert.deepEqual(copy.toJSON().nodes[2],snapshot[2]);
  }
});

test('new relationships expand hidden layers and unrelated examples stay small', () => {
  const m = trained(related.slice(0,1));
  assert.equal(m.list()[0].neurons,4);
  m.teach(...related[1]);
  m.teach(...related[2]);
  assert.deepEqual(m.list().map(n=>n.neurons),[6,6,4]);
  assert.equal(m.info().links,1);
  for (const word of ['iron','wood','paint']) m.teach('amber '+word,'safe');
  assert.equal(m.list()[0].neurons,8);
  assert.equal(m.list()[2].neurons,4);
  for (const n of m.nodes) {
    assert.ok([...n.W,...n.V].every(row=>row.length===n.h));
  }
});

test('minimal contrasts isolate head roles and compose all unseen combinations', () => {
  const m = trained(compositional);
  assert.equal(m.info().parts,3);
  for (const [j,words] of [['kiv','dax'],['mip','tov'],['sol','bin']].entries()) {
    const mask = Array.from({length:6},(_,k)=>+(Math.floor(k/2)===j));
    for (const w of words) assert.deepEqual(m.features.get(w).mask,mask);
  }
  for (const [phrase,label] of [
    ['kiv tov sol','blue | triangle | one'], ['kiv tov bin','blue | triangle | two'],
    ['dax tov bin','red | triangle | two'], ['dax mip bin','red | circle | two']
  ]) {
    assert.equal(m.list().some(n=>n.text===phrase),false);
    const out = m.ask(phrase);
    assert.equal(out.abstain,false);
    assert.equal(out.answer,label);
    assert.equal(out.parts.length,3);
    assert.ok(out.trace.length>=2);
  }
  const noContrast = trained(compositional.slice(0,2));
  for (const f of noContrast.features.values()) assert.ok(f.mask.every(x=>x===1));
});

test('queries do not change the checkpoint, and save/load preserves continued learning', () => {
  const m = trained(compositional);
  const baseline = JSON.stringify(m);
  const query = 'kiv tov bin';
  const result = m.ask(query);
  assert.ok(result.steps>0);
  assert.equal(m.ask(query,{adapt:false}).steps,0);
  assert.equal(m.ask('unfamiliar zeppelin').abstain,true);
  assert.deepEqual(m.ask(query),result);
  assert.equal(JSON.stringify(m),baseline);
  const checkpoint = JSON.parse(baseline);
  const restored = ExperienceGraph.fromJSON(checkpoint);
  checkpoint.nodes[0].W[0][0] += 1;
  assert.equal(JSON.stringify(restored),baseline);
  assert.deepEqual(restored.ask(query),result);
  for (const model of [m,restored]) model.teach('lum mip sol','green | circle | one');
  assert.deepEqual(restored.toJSON(),m.toJSON());
});

test('correction, duplicate suppression, invalid training and forgetting', () => {
  const m = trained(related);
  const initial = m.toJSON();
  assert.equal(m.teach(' AMBER   wax ','FRAGILE').kind,'unchanged');
  assert.throws(()=>m.teach('new data','two | parts'));
  assert.throws(()=>m.teach('!!!','no words'));
  assert.deepEqual(m.toJSON(),initial);
  const fixed = m.teach('amber wax','safe');
  assert.equal(fixed.kind,'corrected');
  assert.equal(fixed.id,2);
  assert.equal(m.info().experiences,3);
  assert.ok(!m.toJSON().labels[0].includes('fragile'));
  assert.equal(m.ask('amber wax').answer,'safe');
  assert.deepEqual(ExperienceGraph.fromJSON(m.toJSON()).toJSON(),m.toJSON());
  m.forget(2);
  assert.equal(m.info().experiences,2);
  assert.equal(m.info().links,0);
  assert.equal(m.ask('wax').abstain,true);
  assert.throws(()=>m.forget(2));
  m.forget(1);
  m.forget(3);
  assert.equal(m.info().experiences,0);
  assert.equal(m.ask('amber wax').abstain,true);
  assert.equal(m.teach('jet blue','plane | blue').id,4);
});

test('reject invalid checkpoints, duplicate IDs and labels, and malformed tensors', () => {
  const m = trained(compositional);
  for (const edit of [
    s=>s.format='unknown', s=>s.seed=-1, s=>s.mode='unknown', s=>s.steps=-1,
    s=>s.nodes[0].id=s.nodes[1].id, s=>s.next=1, s=>s.nodes[0].text=s.nodes[1].text,
    s=>s.labels[0].push('blue'), s=>s.nodes[0].answer='blue', s=>s.nodes[0].h=7,
    s=>s.nodes[0].W.pop(), s=>s.nodes[0].V[0].pop(), s=>s.nodes[0].gate.push(0),
    s=>s.nodes[0].W[0][0]=NaN, s=>s.nodes[0].V[0][0]=Infinity, s=>s.nodes[0].gate[0]='0'
  ]) {
    const snapshot = m.toJSON();
    edit(snapshot);
    assert.throws(()=>ExperienceGraph.fromJSON(snapshot),String(edit));
  }
  assert.throws(()=>ExperienceGraph.fromJSON(null));
});

test('reject missing or conflicting role evidence and unfamiliar negation', () => {
  const model = trained(require('./examples.js')[0].rows);
  for(const input of ['Kestrel to Tokyo','Kestrel to Harbor or Summit','Kestrel is not going to Harbor']) {
    assert.equal(model.ask(input).abstain,true,input);
  }
  assert.equal(model.ask('Kestrel to Harbor').answer,'Drone | East');
  assert.equal(model.ask('Kestrel to Harbor').abstain,false);
  assert.equal(trained([['red blue','first'],['blue red','second']]).ask('blue red').abstain,true);
});

test('a simulated step changes only the copy and fits the source better',()=>{
  const m=trained(require('./examples.js')[0].rows);
  const original=JSON.stringify(m);
  const probe=m.probe(5);
  assert.ok(probe.after<probe.loss);
  assert.deepEqual(probe.impacts.map(i=>i.id),[4,5,6]);
  assert.equal(JSON.stringify(m),original);
});

test('maximum model size, nonfinite values and counter limits',()=>{
  const m=trained(Array.from({length:80},(_,i)=>['test phrase '+i,'Class '+(i%4)]));
  assert.equal(m.info().experiences,80);
  assert.throws(()=>m.teach('new extra example','new'));
  assert.equal(m.info().experiences,80);
  const checkpoint=m.toJSON();
  assert.deepEqual(ExperienceGraph.fromJSON(checkpoint).toJSON(),checkpoint);
  assert.throws(()=>ExperienceGraph.fromJSON({...checkpoint,next:Number.MAX_SAFE_INTEGER}));
  assert.throws(()=>ExperienceGraph.fromJSON({...checkpoint,steps:Number.MAX_SAFE_INTEGER}));
});

test('a new destination can transfer from one vehicle and survive reloading',()=>{
  const m=trained(require('./examples.js')[0].rows);
  assert.equal(m.ask('Atlas to Tokyo').abstain,true);
  const report=m.teach('Kestrel to Tokyo','Drone | Central');
  assert.deepEqual(report.impacts.map(v=>v.id),[1,2,10,11]);
  const saved=ExperienceGraph.fromJSON(JSON.parse(JSON.stringify(m)));
  const reply=saved.ask('Atlas to Tokyo');
  assert.equal(reply.abstain,false);
  assert.equal(reply.answer,'Truck | Central');
  for(const row of saved.list()){
    const guess=saved.ask(row.text);
    assert.equal(guess.abstain,false);
    assert.equal(guess.answer,row.answer);
  }
});
