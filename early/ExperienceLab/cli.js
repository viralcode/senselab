#!/usr/bin/env node
// Experience Graph • concept and architecture by Jijo John
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { TextDecoder } = require('node:util');

const help = `Experience Graph • concept by Jijo John
node cli.js [--model FILE] [--json] COMMAND [arguments]

  init                Create a new model without replacing an existing file
  teach TEXT ANSWER   Add a lesson or correct an existing one
  ask TEXT            Predict an answer without changing the saved model
  list                Show stored lessons and IDs
  forget ID           Remove a lesson by its current ID
  import FILE.jsonl   Teach one {"text":"...","answer":"..."} per line
  info                Show model path, lesson count, and answer labels

Default model: ./experience-model.json in the current working directory.
Quote multiword arguments. Use -- before text beginning with a dash.`;

function parse(argv) {
  const args = [];
  let model, json = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--') { args.push(...argv.slice(i + 1)); break; }
    if (a === '--help' || a === '-h') return { command: 'help' };
    if (a === '--json') { json = true; continue; }
    if (a === '--model') {
      if (model !== undefined || !argv[i+1]?.trim() || argv[i+1].startsWith('-'))
        throw Error('Use --model FILE once, with a nonempty path.');
      model = argv[++i];
    } else if (a.startsWith('-')) {
      throw Error('Unknown option ' + a + '. Use --help for usage.');
    } else args.push(a);
  }
  const command = args.shift() || 'help';
  const counts = { help: 0, init: 0, teach: 2, ask: 1, list: 0, forget: 1, import: 1, info: 0 };
  if (!Object.hasOwn(counts, command) || counts[command] !== args.length)
    throw Error('Invalid command or argument count. Run node cli.js --help.');
  return { command, args, json, file: path.resolve(model ?? 'experience-model.json') };
}

function field(value, name, max) {
  if (typeof value !== 'string' || !value.trim() || value.trim().length > max)
    throw Error(name + ' must be a nonempty string of up to ' + max + ' characters.');
  if (/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/u.test(value))
    throw Error(name + ' contains control characters.');
  return value.trim();
}

function readText(file, limit) {
  const stat = fs.lstatSync(file);
  if (!stat.isFile()) throw Error('Expected a regular file, not a link or directory, at ' + file);
  if (stat.size > limit) throw Error('File too large: ' + file);
  return new TextDecoder('utf-8', { fatal: true }).decode(fs.readFileSync(file));
}

function readLessons(file) {
  const rows = [];
  readText(file, 1024 * 1024).split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    try {
      const record = JSON.parse(line);
      const text = field(record?.text, 'text', 320);
      const answer = field(record?.answer, 'answer', 80);
      rows.push({ text, answer, number: i + 1 });
    } catch (error) {
      throw Error('Line ' + (i+1) + ': ' + error.message);
    }
  });
  if (!rows.length) throw Error('No lessons found in the import file.');
  if (rows.length > 80) throw Error('Import at most 80 rows at a time.');
  return rows;
}

// Serialize writers across commands. Existing lock files are never removed
// by a new process that did not acquire them.
function withLock(file, fn) {
  const lock = file + '.lock';
  let fd;
  try {
    fd = fs.openSync(lock, 'wx', 0o600);
  } catch (error) {
    if (error.code === 'EEXIST') throw Error('Model is locked. Check for another writer at ' + lock);
    throw error;
  }
  try {
    fs.writeFileSync(fd, String(process.pid) + '\n');
    return fn();
  } finally {
    fs.closeSync(fd);
    fs.unlinkSync(lock);
  }
}

const modelLimit = 64 * 1024 * 1024;
function save(file, model, previous, Graph) {
  const data = JSON.stringify(model.toJSON()) + '\n';
  if (Buffer.byteLength(data) > modelLimit) throw Error('Model exceeds the 64 MiB CLI limit.');
  Graph.fromJSON(JSON.parse(data)); // Never replace a model with an unreadable checkpoint.
  const tmp = path.join(path.dirname(file), '.experience-' + randomUUID() + '.tmp');
  const fd = fs.openSync(tmp, 'wx', 0o600);
  try {
    try {
      fs.writeFileSync(fd, data, 'utf8');
      fs.fsyncSync(fd);
    } finally { fs.closeSync(fd); }
    if (previous === undefined) {
      fs.linkSync(tmp, file); // Atomic creation, refuses an existing path.
    } else {
      if (readText(file, modelLimit) !== previous)
        throw Error('The model changed during training. Retry with the latest version.');
      fs.renameSync(tmp, file);
    }
  } finally {
    fs.rmSync(tmp, { force: true });
  }
}

function run(opts) {
  const { command, args, file, json } = opts;
  if (command === 'help') return console.log(help);
  const { ExperienceGraph } = require('./engine.js');
  const print = (data, text) => console.log(json ? JSON.stringify(data) : text);
  let previous, model;
  if (command === 'init') {
    if (fs.lstatSync(file, { throwIfNoEntry: false }))
      throw Error('Model path already exists. Choose a new --model path.');
    model = new ExperienceGraph({ seed: 1, mode: 'mutual' });
  } else {
    if (!fs.lstatSync(file, { throwIfNoEntry: false }))
      throw Error('No model at ' + file + '. Create it first with init.');
    previous = readText(file, modelLimit);
    model = ExperienceGraph.fromJSON(JSON.parse(previous));
  }

  if (command === 'ask') {
    const r = model.ask(field(args[0], 'question', 320));
    const text = r.abstain ? 'Insufficient evidence' : r.answer;
    return print(r, [text, 'Model score ' + (100 * r.confidence).toFixed(1) + '%', r.reason]
      .filter(Boolean).join('\n'));
  }
  if (command === 'list') {
    const rows = model.list();
    const lines = rows.map(r => [r.id, JSON.stringify(r.text), JSON.stringify(r.answer)].join('\t'));
    return print(rows, ['ID\tTEXT\tANSWER', ...lines].join('\n'));
  }
  if (command === 'info') {
    const rows = model.list();
    const labels = [...new Set(rows.map(r => r.answer))];
    return print({ file, count: rows.length, labels },
      [file, rows.length + ' lessons', 'Labels ' + JSON.stringify(labels)].join('\n'));
  }

  let action = 'Created model';
  if (command === 'teach') {
    model.teach(field(args[0], 'text', 320), field(args[1], 'answer', 80));
    action = 'Saved lesson';
  } else if (command === 'forget') {
    if (!/^\d+$/.test(args[0]) || !Number.isSafeInteger(Number(args[0])))
      throw Error('Expected a numeric lesson ID from list.');
    const id = Number(args[0]);
    if (!model.list().some(r => r.id === id)) throw Error('No lesson with ID ' + id);
    model.forget(id);
    action = 'Removed lesson ' + id;
  } else if (command === 'import') {
    if (path.resolve(args[0]) === file) throw Error('Use a separate JSONL source file.');
    const rows = readLessons(args[0]);
    for (const row of rows) {
      try { model.teach(row.text, row.answer); }
      catch (error) { throw Error('Line ' + row.number + ': ' + error.message); }
    }
    action = 'Processed ' + rows.length + ' rows';
  }
  save(file, model, previous, ExperienceGraph);
  const count = model.list().length;
  print({ action, file, count }, [action, count + ' lessons', file].join(' • '));
}

try {
  const opts = parse(process.argv.slice(2));
  if (['init', 'teach', 'import', 'forget'].includes(opts.command)) withLock(opts.file, () => run(opts));
  else run(opts);
} catch (error) {
  console.error('Error: ' + error.message);
  process.exitCode = 1;
}
