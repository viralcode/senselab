'use strict';

/*
 * Offline evaluation for the text classifier. Node.js, no packages.
 * node benchmark.js           readable summary and selected errors
 * node benchmark.js --json    all results and predictions on stdout
 * node benchmark.js --check   check data and baseline without the engine
 *
 * Synthetic English examples fixed before seeing any model scores. The
 * three runs reuse the same queries, so they are not independent test sets.
 * The baseline and all graph variants see the very same order in each run.
 */
const assert = require('node:assert/strict');
const seeds = [1, 2, 3];
const methods = ['mutual', 'frozen', 'blocked', 'private', 'tfidf'];
const support = {
  name: 'Support routing',
  train: [
    ['My credit card was charged twice for the same subscription', 'Billing'],
    ['I need a copy of the invoice from last month', 'Billing'],
    ['Why did my monthly payment increase this year?', 'Billing'],
    ['Please update the billing address on my account', 'Billing'],
    ['The payment failed after I entered my new card', 'Billing'],

    ['I forgot my password and cannot sign in', 'Access'],
    ['The login code never reached my phone', 'Access'],
    ['My account is locked after too many attempts', 'Access'],
    ['Send a new password reset link to my email', 'Access'],
    ['I lost the phone with my two factor authentication app', 'Access'],

    ['The tracking number for my shipment is missing', 'Delivery'],
    ['Please change the delivery address before the order ships', 'Delivery'],
    ['My package is late and has not arrived', 'Delivery'],
    ['The courier left my parcel at the wrong house', 'Delivery'],
    ['When will my order arrive?', 'Delivery'],

    ['These shoes are too small and I need an exchange', 'Returns'],
    ['Please send a return label for the damaged item', 'Returns'],
    ['I sent my jacket back but still have no refund', 'Returns'],
    ['Can I return a gift without the receipt?', 'Returns'],
    ['How long do I have to send a product back?', 'Returns'],
  ],
  test: [
    ['Where do I download the invoice for my subscription?', 'Billing'],
    ['My bank shows the same payment twice', 'Billing'],
    ['The address printed on the invoice is wrong', 'Billing'],
    ['Can you explain the extra fee on my statement?', 'Billing'],

    ['My phone broke and I cannot receive the login code', 'Access'],
    ['The link to reset my password has expired', 'Access'],
    ['Can you unlock my account so I can sign in?', 'Access'],
    ['The verification email never came through', 'Access'],

    ['My parcel tracking has not changed in a week', 'Delivery'],
    ['Can the courier bring the order to a new address?', 'Delivery'],
    ['It says delivered but the package is missing', 'Delivery'],
    ['What day should I expect my shipment?', 'Delivery'],

    ['I want to exchange this jacket for a larger size', 'Returns'],
    ['Where can I print a label to send this back?', 'Returns'],
    ['My refund is late even though you received the item', 'Returns'],
    ['Can I take these shoes back with no receipt?', 'Returns'],
  ],
};

// 10 cargo names x 4 station names. The model receives only text and label.
// In each five-cargo group, omit two names per station. For the two stations
// on each side, omissions are disjoint. Therefore every cargo appears in at
// least one training example on each side. Both factors must be inferred.
function actionTask() {
  const cargo = ['pallet', 'crate', 'barrel', 'case', 'parcel',
                 'wagon', 'trailer', 'trolley', 'cart', 'caravan'];
  const stations = ['Birch', 'Cedar', 'Oak', 'Pine'];
  const omitted = [[0, 1], [2, 3], [1, 2], [3, 4]];
  const task = { name: 'Warehouse rover', train: [], test: [] };
  for (const [i, item] of cargo.entries()) {
    for (const [j, site] of stations.entries()) {
      const label = (i < 5 ? 'lift' : 'tow') + (j < 2 ? ' west' : ' east');
      const withheld = omitted[j].indexOf(i % 5);
      if (withheld < 0) task.train.push([`Move the ${item} to ${site}`, label]);
      else task.test.push([withheld === 0 ? `Take the ${item} to ${site}`
        : `For ${site}, dispatch the ${item}`, label]);
    }
  }
  const keys = rows => rows.map(([s]) => [
    cargo.find(word => s.split(/\W+/).includes(word)),
    stations.find(word => s.includes(word))
  ].join('/'));
  assert.equal(new Set(keys(task.train.concat(task.test))).size, 40);
  const known = keys(task.train).flatMap(s => s.split('/'));
  assert(cargo.concat(stations).every(word => known.includes(word)));
  return task;
}

function tokens(text) {
  return text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
}

function validate(task, trainSize) {
  assert.equal(task.train.length, trainSize);
  assert.equal(task.test.length, 16);
  const seen = new Set();
  for (const group of [task.train, task.test]) {
    const counts = new Map();
    for (const [text, label] of group) {
      const key = tokens(text).join(' ');
      assert(key && !seen.has(key), 'Empty or duplicated input ' + text);
      seen.add(key);
      counts.set(label, (counts.get(label) || 0) + 1);
      assert(task.train.some(([, answer]) => answer === label));
    }
    assert.equal(counts.size, 4);
    for (const n of counts.values()) assert.equal(n, group.length / 4);
  }
}

function shuffled(rows, seed) {
  const a = rows.slice();
  let state = seed;
  for (let i = a.length - 1; i > 0; i--) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const j = Math.floor(state / 4294967296 * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// Word unigram cosine with smoothed IDF, training vocabulary only.
// Ties favor the first nearest neighbor in the seeded presentation order.
// No common words means no prediction. Baseline has no tuned threshold.
function nearest(rows) {
  const df = new Map();
  for (const [text] of rows) {
    for (const w of new Set(tokens(text))) df.set(w, (df.get(w) || 0) + 1);
  }
  function vector(text) {
    const v = new Map();
    for (const w of tokens(text)) if (df.has(w)) v.set(w, (v.get(w) || 0) + 1);
    let sq = 0;
    for (const [w, n] of v) {
      const value = (1 + Math.log(n)) * (1 + Math.log((1 + rows.length) / (1 + df.get(w))));
      v.set(w, value);
      sq += value * value;
    }
    for (const [w, value] of v) v.set(w, value / Math.sqrt(sq));
    return v;
  }
  const indexed = rows.map(([text, label]) => [vector(text), label]);
  return text => {
    const query = vector(text);
    let best = 0, answer = '';
    for (const [v, label] of indexed) {
      let cosine = 0;
      for (const [w, value] of query) cosine += value * (v.get(w) || 0);
      if (cosine > best + 1e-12) {
        best = cosine;
        answer = label;
      }
    }
    return { answer, abstain: !answer };
  };
}

function score(predictions) {
  const n = predictions.length;
  const accepted = predictions.filter(p => !p.abstain);
  const right = accepted.filter(p => p.guess === p.expected).length;
  return {
    total: n, answered: accepted.length, correct: right,
    accuracy: right / n, coverage: accepted.length / n,
    selective: accepted.length ? right / accepted.length : null,
    bestGuess: predictions.filter(p => p.guess === p.expected).length / n,
  };
}

function run(task, mode, Graph) {
  const runs = seeds.map(seed => {
    const rows = shuffled(task.train, seed);
    let ask;
    if (mode === 'tfidf') ask = nearest(rows);
    else {
      const m = new Graph({seed, mode:mode==='frozen'?'mutual':mode});
      for (const [text, label] of rows) m.teach(text, label);
      ask = text => m.ask(text,{adapt:mode!=='frozen'});
    }
    const predictions = task.test.map(([input, expected]) => {
      const {answer, abstain} = ask(input);
      assert.equal(typeof answer, 'string');
      assert.equal(typeof abstain, 'boolean');
      return {input, expected, guess: answer, abstain: abstain || answer === ''};
    });
    return {seed, metrics: score(predictions), predictions};
  });
  // For equal-sized runs, pooled accuracy and coverage equal seed means.
  // Selective accuracy is weighted by the number of answered questions.
  return {mode, pooled: score(runs.flatMap(r => r.predictions)), runs};
}

function report(tasks) {
  const fmt = n => n === null ? 'n/a' : (100*n).toFixed(1) + '%';
  console.log('Matched seeds ' + seeds.join(', ') + '. Each run reuses the same held-out queries.');
  console.log('Abstentions count as misses for accuracy. Selective accuracy counts answered queries only.');
  console.log('Best guess includes withheld predictions when available. No answer counts as a miss.');
  for (const {name, nTrain, nTest, results} of tasks) {
    console.log('\n' + name + ' | ' + nTrain + ' taught | ' + nTest + ' held out');
    for (const {mode, pooled, runs} of results) {
      console.log(mode.padEnd(9), 'accuracy',fmt(pooled.accuracy),' coverage',fmt(pooled.coverage),
        ' selective',fmt(pooled.selective),' best guess',fmt(pooled.bestGuess),
        ' | accuracy by seed',runs.map(r => fmt(r.metrics.accuracy)).join(', '));
      const mistakes = runs[0].predictions.filter(p => p.abstain || p.guess !== p.expected);
      for (const p of mistakes.slice(0,2)) {
        console.log('  Seed ' + runs[0].seed, JSON.stringify(p.input), 'expected',p.expected,
          '| guess',p.guess || '(none)',p.abstain ? '(abstained)' : '(incorrect)');
      }
    }
  }
}

function main(args) {
  const tasks = [support, actionTask()];
  validate(tasks[0],20);
  validate(tasks[1],24);
  const check = args.includes('--check');
  const Graph = check ? null : require('./engine.js').ExperienceGraph;
  const results = tasks.map(task => ({
    name: task.name, nTrain: task.train.length, nTest: task.test.length,
    results: (check ? ['tfidf'] : methods).map(mode => run(task,mode,Graph))
  }));
  if (args.includes('--json')) console.log(JSON.stringify(results,null,2));
  else report(results);
}

if (require.main === module) main(process.argv.slice(2));
