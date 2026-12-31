#!/usr/bin/env node
// Black-box CLI tests. Every command starts a fresh process, including reads.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const script = path.join(__dirname, 'cli.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'experience-graph-'));
const file = name => path.join(tmp, name);
const model = file('inbox with spaces.json');
const batch = file('lessons.jsonl');
const read = () => fs.readFileSync(model);
let launches = 0;

function invoke(args, expectSuccess = true) {
  const result = spawnSync(process.execPath, [script, '--model', model, ...args], {
    cwd: tmp, encoding: 'utf8', timeout: 20000
  });
  launches++;
  if (result.error) throw result.error;
  assert.equal(result.status, expectSuccess ? 0 : 1, JSON.stringify(args) + '\n' + result.stderr);
  if (!expectSuccess) assert.match(result.stderr, /^Error: /);
  return expectSuccess ? result.stdout : result.stderr;
}

function run(...args) {
  return JSON.parse(invoke(['--json', ...args]));
}

function rejectUnchanged(...args) {
  const before = read();
  const reason = invoke(args, false);
  assert.deepEqual(read(), before, 'Failed command changed the checkpoint');
  return reason;
}

try {
  invoke(['list'], false);
  assert.equal(run('init').count, 0);
  rejectUnchanged('init');
  assert.equal(run('ask', 'invoice').abstain, true);
  assert.deepEqual(run('list'), []);

  // Store an error, then teach its correction without duplicating the ID.
  assert.equal(run('teach', 'invoice copy', 'Access').count, 1);
  const first = run('list')[0];
  assert.equal(run('teach', 'Invoice   Copy', 'Billing').count, 1);
  const corrected = run('list')[0];
  assert.equal(corrected.id, first.id);
  assert.equal(corrected.answer, 'Billing');
  const correctedBytes = read();
  run('teach', 'Invoice Copy', 'Billing');
  assert.deepEqual(read(), correctedBytes, 'Replaying the same correction changed the model');

  fs.writeFileSync(batch, [
    { text: 'invoice payment', answer: 'Billing' },
    { text: 'login code expired', answer: 'Access' },
    { text: 'new login password', answer: 'Access' }
  ].map(r => JSON.stringify(r)).join('\r\n') + '\r\n');
  assert.equal(run('import', batch).count, 4);
  assert.equal(run('info').count, 4);
  const checkpoint = read();
  const ask = run('ask', 'Please send a copy of my invoice');
  assert.equal(ask.answer, 'Billing');
  assert.equal(ask.abstain, false);
  assert.ok(ask.steps > 0 && ask.trace.length > 0);
  assert.ok(ask.confidence > 0 && ask.confidence <= 1);
  assert.deepEqual(run('ask', ask.text), ask, 'Reload changed inference');
  assert.match(invoke(['ask', 'new login code']), /^Access\n/);
  assert.equal(run('ask', 'mango orchard').abstain, true);
  assert.deepEqual(read(), checkpoint, 'Asking modified the saved checkpoint');

  for (const invalid of [
    ['teach', '', 'Billing'], ['teach', 'x'.repeat(321), 'Billing'],
    ['teach', 'valid input', 'a'.repeat(81)], ['teach', '!!', 'Billing'],
    ['teach', 'invoice', 'two | labels'], ['ask', '  '],
    ['forget', '2a'], ['forget', '99'], ['import', model]
  ]) rejectUnchanged(...invalid);

  // First row is valid. Check parse failures and engine failures on row two.
  for (const line of ['not JSON', '{"text":4,"answer":"x"}',
    '{"text":"another case","answer":"two | parts"}']) {
    fs.writeFileSync(batch, '{"text":"new order","answer":"Orders"}\n' + line);
    assert.match(rejectUnchanged('import', batch), /Line 2/);
  }
  const lock = model + '.lock';
  fs.writeFileSync(lock, 'another process');
  assert.match(rejectUnchanged('teach', 'new lesson', 'Access'), /locked/i);
  assert.equal(fs.readFileSync(lock, 'utf8'), 'another process');
  fs.unlinkSync(lock);

  // A damaged checkpoint must never be replaced, even by a valid lesson.
  const bad = JSON.parse(checkpoint);
  bad.nodes[0].W = [];
  fs.writeFileSync(model, JSON.stringify(bad));
  rejectUnchanged('teach', 'new lesson', 'Access');
  fs.writeFileSync(model, checkpoint);

  assert.equal(run('forget', String(first.id)).count, 3);
  assert.ok(run('list').every(r => r.id !== first.id));
  for (const r of run('list')) run('forget', String(r.id));
  assert.equal(run('info').count, 0);

  // Reuse the empty model for two answer parts. The fourth pair is unseen.
  run('teach', 'kiv mip', 'blue | circle');
  run('teach', 'dax tov', 'red | triangle');
  run('teach', 'dax mip', 'red | circle');
  const combo = run('ask', 'kiv tov');
  assert.equal(combo.answer, 'blue | triangle');
  assert.equal(combo.abstain, false);
  assert.equal(combo.parts.length, 2);
  rejectUnchanged('teach', 'kiv tov', 'blue |');
  const remaining = fs.readdirSync(tmp).sort();
  assert.deepEqual(remaining, [path.basename(batch), path.basename(model)].sort());
  console.log('CLI smoke tests passed (' + launches + ' independent Node processes).');
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
