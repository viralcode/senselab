(function(){
'use strict';
const $=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons={
  guide:'<circle cx="12" cy="12" r="9"/><path d="M9.3 9a2.8 2.8 0 1 1 4.2 2.4c-1 .6-1.5 1.2-1.5 2.6m0 3v-.1"/>',
  open:'<path d="M3 17V5h7l2 3h8v3M3 19l3-8h16l-3 8Z"/>',
  save:'<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
  plus:'<path d="M5 12h14M12 5v14"/>',
  arrow:'<path d="M4 12h16m-7-7 7 7-7 7"/>',left:'<path d="M20 12H4m7-7-7 7 7 7"/>',
  models:'<path d="m2 8 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5"/>',
  ask:'<path d="M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-8l-6 4v-4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z"/><path d="M8 9h8m-8 4h5"/>',
  close:'<path d="M6 6l12 12M18 6 6 18"/>'
};
for(const button of document.querySelectorAll('[data-icon]')){
  const label=button.textContent;
  button.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" class="icon">'+icons[button.dataset.icon]+'</svg>'+(label?'<span>'+label+'</span>':'');
}
const pct=x=>(x*100).toFixed(1)+'%',num=id=>String(id).padStart(2,'0');
const KEY='jj.eg.offline.v2';
let restoreFailed=false,previousStorage=null,m,current,models=[],page=0,last=null,active=new Set(),msgTimer,focused,local=true;
const size=7;
function toast(text){$('toast').textContent=text;$('toast').hidden=false;clearTimeout(msgTimer);msgTimer=setTimeout(()=>$('toast').hidden=true,4400)}
function modal(title,html){
  if($('shade').hidden)focused=document.activeElement;
  $('modTitle').textContent=title;$('body').innerHTML=html;$('shade').hidden=false;
  $('body').parentElement.scrollTop=0;$('close').focus();
}
function close(){ $('shade').hidden=true;if(focused&&document.contains(focused))focused.focus() }
$('close').onclick=close;
$('shade').onclick=e=>{if(e.target===$('shade'))close()};
document.addEventListener('keydown',e=>{
  if($('shade').hidden)return;
  if(e.key==='Escape')close();
  if(e.key==='Tab'){
    const xs=[...$('shade').querySelectorAll('button:not([disabled]),input,textarea')];
    if(e.shiftKey&&xs[0]===document.activeElement){e.preventDefault();xs[xs.length-1].focus()}
    else if(!e.shiftKey&&xs[xs.length-1]===document.activeElement){e.preventDefault();xs[0].focus()}
  }
});
function save(){
  current.data=m.toJSON();
  try{
    if(restoreFailed || previousStorage!==localStorage.getItem(KEY))throw Error('Storage changed');
    const data=JSON.stringify({models,index:models.indexOf(current)});
    localStorage.setItem(KEY,data);previousStorage=data;local=true;
  }
  catch(e){local=false}
  $('state').textContent=local?'Saved locally':'Session only';
  $('state').classList.toggle('off',!local);
  $('state').title=local?'Export a backup before clearing local browser data.':'Export to keep your work before closing this page.';
  $('storageWarn').hidden=local;
  if(!local)toast('Automatic save unavailable. Export your model before closing.');
}
function build(index){
  const graph=new ExperienceGraph();
  presets[index].rows.forEach(row=>graph.teach(...row));
  return {name:presets[index].name,preset:index,data:graph.toJSON()};
}
function choose(model){
  const graph=ExperienceGraph.fromJSON(model.data);
  current=model;m=graph;page=0;$('search').value='';$('teachForm').reset();
  $('question').value=presets[model.preset]?.questions[0]||'';
  $('title').textContent=model.name;$('intro').textContent=presets[model.preset]?.label||'Teach with examples, then ask about a new situation.';
  close();save();refresh();tab(m.nodes.length?'ask':'teach');
}
function tab(what){
  const ask=what==='ask';
  $('err').textContent='';$('asking').classList.toggle('chosen',ask);$('teaching').classList.toggle('chosen',!ask);
  $('asking').setAttribute('aria-pressed',String(ask));$('teaching').setAttribute('aria-pressed',String(!ask));
  $('askForm').hidden=!ask;$('bottom').hidden=!ask;$('teachForm').hidden=ask;
}
function refresh(){
  const stats=m.info();
  $('stats').innerHTML=[['experiences','Networks'],['links','Links'],['neurons','Hidden neurons'],['weights','Weights']].map(([id,name])=>
    '<div><b>'+stats[id].toLocaleString()+'</b><small>'+name+'</small></div>').join('');
  $('format').textContent=stats.parts>1?'Give '+stats.parts+' answer parts separated by |. For example, '+m.nodes[0].answer:
    stats.parts?'Use one short answer. Reuse a label to teach another example of the same class.':'Use a short label like Billing. For multiple parts, separate them with | as in Drone | North.';
  $('memcount').textContent=m.nodes.length+' of 80 used';
  predict();
}
function predict(){
  const text=$('question').value.trim();$('err').textContent='';
  $('result').hidden=false;
  last=text?m.ask(text,{adapt:$('adapt').checked}):null;
  active=new Set(last?last.trace.map(r=>r.id):[]);
  $('recruited').textContent=active.size+' of '+m.nodes.length+' active';
  const known=last&&!last.abstain;
  $('answer').innerHTML=known?last.parts.map(x=>esc(x.answer)).join('<i>·</i>'):last?'Need more evidence':'Ready to learn';
  $('score').textContent=known?pct(last.confidence)+' model score':'';
  $('track').hidden=!known;$('level').style.width=known?pct(last.confidence):'0';
  $('why').textContent=known?(active.size+' network'+(active.size===1?'':'s')+' contributed. '+
    (last.steps?'Related examples were replayed in '+last.steps+' temporary updates.':'Replay was switched off.')+
    (last.unknown.length?' Unfamiliar terms include '+last.unknown.slice(0,3).join(', ')+'.':'')):
    last?last.reason+' Teach this situation with the expected answer.':'Enter a situation above or teach the model a new example.';
  $('trace').disabled=!active.size;$('trace').textContent='View contributions';
  $('fix').textContent=known?'Give feedback':'Teach answer';
  const choices=presets[current.preset]?.questions||[];
  $('suggest').innerHTML=choices.filter(q=>q!==text).slice(0,2).map(q=>'<button type="button" data-q="'+esc(q)+'">'+esc(q)+'</button>').join('');
  $('suggest').hidden=!choices.length;
  map();memory();
}
function memory(){
  const query=$('search').value.toLowerCase().trim();
  const all=m.list().reverse().filter(r=>(r.text+' '+r.answer).toLowerCase().includes(query));
  page=Math.max(0,Math.min(Math.ceil(all.length/size)-1,page));
  const start=page*size;
  $('rows').innerHTML=all.slice(start,start+size).map(r=>
    '<tr class="'+(active.has(r.id)?'active':'')+'"><td class="tabnum">'+num(r.id)+'</td><td>'+esc(r.text)+'</td><td><span class="tag">'+esc(r.answer)+'</span></td><td>'+r.neurons+'</td><td>'+r.links+'</td><td><button class="simple" data-id="'+r.id+'">Inspect</button></td></tr>').join('');
  $('prev').disabled=!page;$('next').disabled=start+size>=all.length;
  $('range').textContent=all.length?(start+1)+'–'+Math.min(start+size,all.length)+' of '+all.length:query?'No matching examples':'No experiences yet';
}
function map(){
  const rows=m.list(),count=rows.length;
  if(!count){$('canvas').innerHTML='<p id="gempty">Teach an example to create the first network.</p>';return}
  const W=650,H=300,r=count<=13?19:count<25?14:count<45?11:8;
  const pos=new Map(rows.map(({id},i)=>[id,{x:325+Math.cos(i*2.4)*Math.sqrt((i+1)/count)*260,y:150+Math.sin(i*2.4)*Math.sqrt((i+1)/count)*120}]));
  const edges=m.connections.map(e=>({...e,p:pos.get(e.a),q:pos.get(e.b)}));
  const ps=[...pos.values()];
  for(let s=0;s<135;s++){
    for(const p of ps){p.dx=(W/2-p.x)*.017;p.dy=(H/2-p.y)*.032}
    function pull(p,q,a){
      const x=(p.x-q.x)*a,y=(p.y-q.y)*a;p.dx+=x;p.dy+=y;q.dx-=x;q.dy-=y;
    }
    for(let i=0;i<count;i++)for(let j=0;j<i;j++){
      const p=ps[i],q=ps[j],d2=(p.x-q.x)**2+(p.y-q.y)**2+.01;
      pull(p,q,Math.min(.5,(count<15?455:195)/d2));
    }
    for(const {p,q} of edges)pull(p,q,-.042/Math.max(1,edges.length/count*.6));
    for(const p of ps){p.x+=p.dx*.51;p.y+=p.dy*.51}
  }
  for(const [axis,limit,pad] of [['x',W,62],['y',H,39]]){
    const vals=ps.map(p=>p[axis]),min=Math.min(...vals),range=Math.max(...vals)-min;
    for(const p of ps)p[axis]=count===1?limit/2:pad+(p[axis]-min)/(range||1)*(limit-pad*2);
  }
  for(let s=0;s<32;s++)for(let i=0;i<count;i++)for(let j=0;j<i;j++){
    const p=ps[i],q=ps[j],x=p.x-q.x,y=p.y-q.y,d=Math.hypot(x,y)||.01;
    const overlap=(r*2+12-d)*.51;
    if(overlap>0)for(const [a,sign] of [[p,1],[q,-1]]){
      a.x=Math.max(40,Math.min(610,a.x+x/d*overlap*sign));
      a.y=Math.max(33,Math.min(265,a.y+y/d*overlap*sign));
    }
  }
  let svg='<svg viewBox="0 0 650 300" aria-label="Experience networks linked by shared words" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="aura"><stop stop-color="#2bdcc7" stop-opacity=".27"/><stop offset="1" stop-color="#2bdcc7" stop-opacity="0"/></radialGradient></defs>';
  for(const {p,q,a,b,terms} of edges){
    const on=last&&terms.some(t=>last.matches.includes(t));
    svg+='<line x1="'+p.x+'" y1="'+p.y+'" x2="'+q.x+'" y2="'+q.y+'" stroke="'+(on?'#58e7d1':'#8580cc')+'" opacity="'+(on?.89:Math.min(.54,18/edges.length))+'" stroke-width="'+(on?2.1:1.35)+'"><title>'+esc(terms.join(', '))+'</title></line>';
  }
  for(const {id,text,neurons} of rows){
    const p=pos.get(id),on=active.has(id),color=on?'#65f8d9':'#ada8ff';
    svg+='<g transform="translate('+p.x+' '+p.y+')" tabindex="0" role="button" class="point" data-id="'+id+'" aria-label="'+esc('Network '+id+' '+text)+'"><title>'+esc(text)+'</title>';
    if(on)svg+='<circle r="'+r*2.55+'" fill="url(#aura)"/>';
    svg+='<circle class="outer" r="'+(r+5)+'" stroke="'+color+'" stroke-opacity=".34" fill="'+(on?'#145359':'#252951')+'"/>';
    if(count<25)for(let k=0;k<neurons;k++){
      const t=k*Math.PI*2/neurons+.3;
      svg+='<circle cx="'+(r+5)*Math.cos(t)+'" cy="'+(r+5)*Math.sin(t)+'" r="1.65" fill="'+color+'"/>';
    }
    svg+='<circle r="'+r+'" stroke="'+color+'" stroke-width="1.5" fill="'+(on?'#6ef0d8':'#413d80')+'"/><text text-anchor="middle" y=".34em" font-family="Arial,sans-serif" font-size="'+Math.min(14,r*.86)+'" font-weight="bold" fill="'+(on?'#142d38':'#f3efff')+'">'+num(id)+'</text></g>';
  }
  // Place short matching labels next to the contributing groups.
  if(last&&last.trace.length&&count<=16&&last.matches.length<=4){
    const boxes=[];
    for(const term of last.matches){
      const hits=last.trace.filter(v=>v.terms.includes(term)).map(v=>pos.get(v.id));
      if(!hits.length)continue;
      const label=term.length>14?term.slice(0,12)+'…':term;
      const w=Math.max(60,label.length*8.4+21),cx=hits.reduce((s,p)=>s+p.x,0)/hits.length,cy=hits.reduce((s,p)=>s+p.y,0)/hits.length;
      let best,low=Infinity;
      for(let x=w/2+9;x<W-w/2-5;x+=9)for(let y=17;y<289;y+=8){
        if(ps.some(p=>Math.abs(x-p.x)<w/2+r+9&&Math.abs(y-p.y)<r+22))continue;
        if(boxes.some(b=>Math.abs(b.x-x)<(w+b.w)/2+8&&Math.abs(b.y-y)<34))continue;
        const cost=Math.hypot(cx-x,cy-y);
        if(cost<low){best={x,y,w};low=cost}
      }
      if(best&&low<112){
        const {x,y}=best;boxes.push(best);
        svg+='<g pointer-events="none" transform="translate('+x+' '+y+')"><rect x="'+(-w/2)+'" y="-12" width="'+w+'" height="24" rx="6" fill="#133e49" stroke="#40988f"/><text fill="#a8fff0" text-anchor="middle" y="4.5" font-family="Arial,sans-serif" font-size="14" font-weight="600">'+esc(label)+'</text></g>';
      }
    }
  }
  $('canvas').innerHTML=svg+'</svg>';
}
function inspect(id){
  const n=m.list().find(x=>x.id===id);if(!n)return;
  const probe=m.probe(id),affected=probe.impacts;
  const links=m.connections.filter(e=>e.a===id||e.b===id);
  modal('Network '+num(id),'<h3>'+esc(n.text)+'</h3><p><span class="tag">'+esc(n.answer)+'</span></p>'+
    '<p>'+n.neurons+' hidden neurons · '+n.links+' direct links</p>'+
    '<h3>Backpropagation check</h3><p>Only this experience supplies an error. These are the resulting gradient magnitudes inside each network. This check leaves saved weights unchanged.</p>'+
    '<div class="row small"><span>Network / shared terms</span><span>Hidden · Output</span></div>'+
    affected.map(x=>{const link=links.find(e=>e.a===x.id||e.b===x.id);return '<div class="row details"><div><strong>'+num(x.id)+'</strong> '+esc(x.id===id?'Self':link?.terms.join(', ')||'')+'</div><span class="num">'+x.hidden.toExponential(1)+' · '+x.output.toExponential(1)+'</span></div>'}).join('')+
    '<details class="pad"><summary>Simulate one training step</summary><p>Only network '+num(id)+' supplies feedback. A lower loss means a better fit for that experience. Other networks can improve or get worse. The simulation uses a copy.</p>'+
    affected.map(x=>'<div class="row details"><strong>'+num(x.id)+'</strong><span class="num">'+x.before.toPrecision(4)+' → '+x.after.toPrecision(4)+'</span></div>').join('')+
    '<p>'+(m.nodes.length-affected.length)+' other networks received no direct gradient.</p></details>'+
    '<div class="row pad"><button class="warn" id="forget">Forget</button><button id="revise" class="main">Edit answer</button></div>');
  $('revise').onclick=()=>{close();teach(n.text,n.answer)};
  $('forget').onclick=()=>confirmAction('Forget network '+num(id)+'?', 'This removes its example and rebuilds the remaining networks. Export a backup first if you want to reverse this.',()=>{
    m.forget(id);save();close();refresh();toast('Experience removed. Model rebuilt.');
  });
}
function confirmAction(title,description,fn){
  modal(title,'<p>'+esc(description)+'</p><div class="row pad"><button id="cancel">Cancel</button><button id="ok" class="warn">Confirm</button></div>');
  $('cancel').onclick=close;$('ok').onclick=fn;
}
function teach(text='',answer=''){
  tab('teach');$('example').value=text;$('label').value=answer;
  $('teaching').scrollIntoView({block:'nearest'});$(text?'label':'example').focus();
}
$('askForm').onsubmit=e=>{e.preventDefault();predict()};
$('suggest').onclick=e=>{if(e.target.dataset.q){$('question').value=e.target.dataset.q;predict()}};
$('adapt').onchange=predict;
$('question').oninput=()=>{if(last&&last.text!==$('question').value.trim()){
  last=null;active.clear();$('result').hidden=true;$('trace').disabled=true;
  $('fix').textContent='Teach answer';$('recruited').textContent='0 of '+m.nodes.length+' active';map();memory();
}};
$('asking').onclick=()=>{tab('ask');predict()};
$('teaching').onclick=()=>teach();
$('fix').onclick=()=>teach($('question').value.trim());
$('trace').onclick=()=>{
  if(!last)return;
  modal('How this prediction formed','<p><strong>'+esc(last.text)+'</strong></p>'+
    '<p>Matched '+esc(last.matches.join(', '))+'. '+(last.unknown.length?'Unfamiliar terms: '+esc(last.unknown.join(', '))+'.':'')+'</p>'+
    '<h3>Temporary replay</h3><p>Before · '+esc(last.before.answer)+' ('+pct(last.before.confidence)+')<br>After '+last.steps+' steps · '+esc(last.answer)+' ('+pct(last.confidence)+')</p>'+
    '<p>Scores show model preference. They are not measured odds of being right.</p>'+
    last.parts.map((part,i)=>'<h3>Answer part '+(i+1)+'</h3><p>'+part.options.slice(0,4).map(o=>esc(o.answer)+' '+pct(o.score)).join(' · ')+'</p>').join('')+
    '<h3>Evidence from each network</h3><p>Positive values favor the top choices over their runners-up. Negative values oppose them. Select an ID to check the gradients.</p>'+
    last.trace.map(v=>'<div class="row details"><button data-id="'+v.id+'">'+num(v.id)+'</button><div class="text">'+esc(v.text)+'<br><small>'+esc(v.terms.join(', '))+'</small></div><span class="num">'+(v.score>0?'+':'')+v.score.toFixed(3)+'</span></div>').join(''));
};
$('teachForm').onsubmit=e=>{
  e.preventDefault();
  try{
    const x=$('example').value.trim(),r=m.teach(x,$('label').value);
    save();page=0;$('search').value='';$('question').value=x;$('teachForm').reset();
    tab('ask');refresh();
    toast(r.kind==='unchanged'?'This example is already saved.':(r.kind==='corrected'?'Answer corrected':'Network '+num(r.id)+' added')+' · '+Math.max(0,r.impacts.length-1)+' peers received feedback · '+r.grown.length+' networks grew');
  }catch(e){$('err').textContent=e.message}
};
$('search').oninput=()=>{page=0;memory()};
$('prev').onclick=()=>{page--;memory()};$('next').onclick=()=>{page++;memory()};
function clicked(e){const el=e.target.closest('[data-id]');if(el)inspect(Number(el.dataset.id))}
for(const id of ['canvas','rows','body'])$(id).addEventListener('click',clicked);
$('canvas').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();clicked(e)}};
function newModel(data,name){
  modal(data?'Open checkpoint':'New model','<form id="create"><label for="name">Model name</label><input id="name" maxlength="54" required placeholder="My model" value="'+esc(name||'')+'"><p>'+(data?'This adds a separate copy of the imported model.':'Start with an empty memory. Other models stay available under Switch model.')+'</p><div class="error" id="createErr"></div><button class="main full pad" type="submit">'+(data?'Open model':'Create model')+'</button></form>');
  $('name').focus();
  $('create').onsubmit=e=>{
    e.preventDefault();const title=$('name').value.trim();
    if(!title||models.some(r=>r.name.toLowerCase()===title.toLowerCase())){$('createErr').textContent='Choose a unique name.';return}
    const model={name:title,data:data||new ExperienceGraph().toJSON(),preset:-1};
    models.push(model);choose(model);
  };
}
$('new').onclick=()=>newModel();
$('switch').onclick=()=>{
  modal('Switch model',models.map((model,i)=>'<button class="picker '+(model===current?'selected':'')+'" data-model="'+i+'">'+esc(model.name)+(model===current?' · Current':'')+'<small>'+model.data.nodes.length+' experiences · '+esc(presets[model.preset]?.label||'Personal model')+'</small></button>').join('')+
    '<div class="row pad"><button id="remove" class="warn">'+(current.preset<0?'Delete current':'Reset current demo')+'</button><button class="main" id="blank">New model</button></div>');
  for(const btn of document.querySelectorAll('[data-model]'))btn.onclick=()=>choose(models[Number(btn.dataset.model)]);
  $('blank').onclick=()=>newModel();
  $('remove').onclick=()=>confirmAction(current.preset<0?'Delete this model?':'Reset this demo?',current.name+' will lose your changes. Export a copy first to keep them.',()=>{
    if(current.preset<0){models.splice(models.indexOf(current),1);choose(models[0])}
    else{const i=models.indexOf(current);models[i]=build(current.preset);choose(models[i])}
  });
};
$('save').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(m.toJSON())],{type:'application/json'}));
  a.download=(current.name.replace(/[^A-Za-z0-9_-]+/g,'-')||'ExperienceGraph')+'.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),20000);
};
$('open').onclick=()=>$('upload').click();
$('upload').onchange=async()=>{
  const f=$('upload').files[0];if(!f)return;
  try{
    if(f.size>64*1024*1024)throw Error('Select a checkpoint smaller than 64 MiB.');
    const data=ExperienceGraph.fromJSON(JSON.parse(await f.text())).toJSON();
    newModel(data,f.name.replace(/\.json$/i,'').slice(0,45)+' copy');
  }catch(e){toast('Unable to open this checkpoint. '+e.message)}
  $('upload').value='';
};
$('guide').onclick=()=>modal('Using Experience Graph',
  '<p>Architecture by Jijo John. This offline experiment learns short labels and combinations of labels from examples.</p>'+
  '<h3>1 · Try a new combination</h3><p>In Fleet dispatch, ask “Kestrel to Harbor”. No saved lesson contains that trip. The model combines a vehicle learned from Kestrel examples with a region learned from Harbor examples.</p>'+
  '<h3>2 · Teach your own model</h3><p>Choose New model, then teach a situation and its expected answer. For example, teach “My password expired” → “Access” and “Invoice missing” → “Billing”. Add several examples per answer.</p>'+
  '<h3>3 · Combine parts</h3><p>Use | between parts, as in Drone | North. Keep the same number of parts. Pairs of examples that change one word and one answer part help the model isolate each word’s effect.</p>'+
  '<h3>4 · Inspect and correct</h3><p>Numbers identify small networks. Links indicate shared word stems. The dots around a node in a small map show its hidden neurons. Select a node to inspect how its error flows to other networks. Correcting an example or forgetting it rebuilds the model.</p>'+
  '<h3>Limits and local storage</h3><p>The model ignores word order and may miss negation and unfamiliar words. It predicts within learned labels. Its scores are uncalibrated. Each model holds up to 80 examples. Models and raw examples stay in your browser when storage is available. Export a JSON backup before moving this file or clearing browser data.</p>');
let existing;
try{previousStorage=localStorage.getItem(KEY);existing=JSON.parse(previousStorage||'null')}catch(e){restoreFailed=true}
if(existing&&Array.isArray(existing.models)&&existing.models.length&&existing.models[existing.index]){
  try{
    for(const model of existing.models)ExperienceGraph.fromJSON(model.data);
    models=existing.models;choose(models[existing.index]);
  }catch(e){restoreFailed=true;$('state').textContent='Restore failed';toast('Could not restore local data. Open an exported checkpoint.')}
}
if(!m){if(previousStorage)restoreFailed=true;models=presets.map((_,i)=>build(i));choose(models[0])}
})();
