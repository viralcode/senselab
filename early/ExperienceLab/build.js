'use strict';
const fs=require('node:fs');
const path=require('node:path');
const read=f=>fs.readFileSync(path.join(__dirname,f),'utf8');
let file=read('index.template.html');
for(const name of ['engine','examples','app']){
  file=file.replace('/* '+name.toUpperCase()+' */',()=>read(name+'.js'));
}
fs.writeFileSync(path.join(__dirname,'ExperienceGraph.html'),file);
const {ExperienceGraph}=require('./engine.js');
fs.mkdirSync(path.join(__dirname,'examples'),{recursive:true});
for(const p of require('./examples.js')){
  const m=new ExperienceGraph();
  for(const r of p.rows)m.teach(...r);
  const base=path.join(__dirname,'examples',p.name.toLowerCase().replace(/ /g,'-'));
  fs.writeFileSync(base+'.json',JSON.stringify(m));
  fs.writeFileSync(base+'.jsonl',p.rows.map(([text,answer])=>JSON.stringify({text,answer})).join('\n')+'\n');
}
