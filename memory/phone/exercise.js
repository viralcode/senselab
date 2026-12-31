'use strict'
const $=id=>document.getElementById(id)
function read(k,v){try{return JSON.parse(localStorage.getItem('sl.rule.1.'+k))??v}catch{return v}}
function store(k,v){try{localStorage.setItem('sl.rule.1.'+k,JSON.stringify(v))}catch{$('warn').textContent='Storage is unavailable. Changes last for this session only.'}}
const get=async path=>{const r=await fetch(path);if(!r.ok)throw Error('Unable to load examples. Please reload.');return path.endsWith('.bin')?new Float32Array(await r.arrayBuffer()):r.json()}
const colors=['#131e29','#197ddd','#ed4850','#28b06b','#ffd547','#909498','#ce3a93','#ff8e27','#66dbec','#862846']
function grids(box,pair){
 box.replaceChildren()
 for(let t of ['input','output']){
  if(t==='output')box.append('→')
  const g=pair[t],d=document.createElement('div'),c=document.createElement('canvas'),b=document.createElement('b')
  b.textContent=t==='input'?'Input':'Output'
  c.width=g[0].length*24;c.height=g.length*24;c.setAttribute('aria-label',t+' grid')
  const ctx=c.getContext('2d')
  ctx.fillStyle='#485d63';ctx.fillRect(0,0,c.width,c.height)
  g.forEach((row,i)=>row.forEach((v,j)=>{ctx.fillStyle=colors[v];ctx.fillRect(j*24,i*24,23,23)}))
  d.append(c,b);box.append(d)
 }
}
let brain,pairs,tests,keys,model,lessons,ticket=0,level=read('level',0),index=read('index',0),saved=read('saved',[])
const buttons=Array.from(document.querySelectorAll('[data-n]'))
function draw(){
 $('match').hidden=true;$('index').textContent=(index+1)+' / '+tests.length.toLocaleString('en-US')
 grids($('problem'),tests[index]);$('predict').disabled=!model
}
async function choose(n){
 const version=++ticket;level=n;store('level',n)
 model=null;draw()
 buttons.forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.n===n)))
 if(!n){$('status').textContent='Choose a level to start learning.';return}
 $('status').textContent='Training from saved examples…'
 await new Promise(r=>setTimeout(r,40))
 if(version!==ticket)return
 lessons=pairs.flatMap(p=>p.slice(0,n))
 model=brain.fit(lessons,pairs.flatMap((p,i)=>Array(n).fill(i)))
 $('status').textContent=lessons.length.toLocaleString('en-US')+' connected networks trained on this device.'
 draw()
}
function fail(e){$('warn').textContent=e.message}
buttons.forEach(b=>b.onclick=()=>choose(+b.dataset.n).catch(fail))
$('next').onclick=()=>{++ticket;index=(index+1)%tests.length;store('index',index);draw();if(!model&&level)choose(level).catch(fail)}
$('reset').onclick=()=>{if(!brain)return;index=0;store('index',0);choose(0).catch(fail)}
const id=i=>'Rule '+String(i+1).padStart(2,'0')
$('predict').onclick=async()=>{
 const version=++ticket
 try{
  $('predict').disabled=true
  const {winner,closest}=model(tests[index])
  if(!keys)keys=await get('answers.json')
  if(version!==ticket)return
  const ok=winner===keys[index],box=$('match'),h=document.createElement('h2'),p=document.createElement('p'),d=document.createElement('div')
  h.textContent=ok?'Correct · '+id(winner):'Miss · predicted '+id(winner)
  p.textContent=(ok?'The rule matched. ':'The reference is '+id(keys[index])+'. ')+'Here is a saved example from the predicted family.'
  d.className='grids';grids(d,lessons[closest]);box.className=ok?'':'bad';box.replaceChildren(h,p,d);box.hidden=false
 }catch(e){fail(e)}finally{if(version===ticket)$('predict').disabled=false}
}
function count(){$('library').textContent=saved.length+' examples · '+new Set(saved.map(x=>x.label)).size+' names'}
function getPair(){
 const p=JSON.parse($('pair').value)
 for(let g of [p.input,p.output]){
  if(!Array.isArray(g)||!g.length||g.length>30||!g.every(r=>Array.isArray(r)&&r.length>0&&r.length<=30&&r.length===g[0].length&&r.every(c=>Number.isInteger(c)&&c>=0&&c<=9)))throw Error('Use rectangular grids up to 30 × 30, with colors 0 to 9.')
 }
 return {input:p.input,output:p.output}
}
$('clear').onclick=()=>{if(saved.length&&!confirm('Remove all your saved examples on this device?'))return;saved=[];store('saved',saved);count();$('readout').textContent='Notebook cleared.'}
$('save').onclick=()=>{
 try{
  const pair=getPair(),label=$('label').value.trim()
  if(!label)throw Error('Give this rule a name first.')
  const items=saved.filter(x=>JSON.stringify(x.pair.input)!==JSON.stringify(pair.input))
  if(items.length>=300)throw Error('The notebook is full at 300 examples.')
  saved=[...items,{label,pair}];store('saved',saved);count()
  $('readout').textContent='Remembered “'+label+'”.'
 }catch(e){$('readout').textContent=e.message}
}
$('recall').onclick=()=>{
 try{
  if(!brain)throw Error('The network is still loading.')
  if(new Set(saved.map(x=>x.label)).size<2)throw Error('Teach at least two names using different inputs first.')
  const pair=getPair(),m=brain.fit(saved.map(r=>r.pair),saved.map(r=>r.label))
  const seen=saved.some(x=>JSON.stringify(x.pair)===JSON.stringify(pair))
  $('readout').textContent=(seen?'Previously taught pair. ':'New pair. ')+'Closest rule is “'+m(pair).winner+'”. This always chooses a saved name.'
 }catch(e){$('readout').textContent=e.message}
}
count()
Promise.all(['weights.bin','teach.json','challenge.json'].map(get)).then(([data,t,q])=>{
 pairs=t;tests=q;brain=MemoryBrain(data)
 buttons.forEach(b=>b.disabled=false);$('next').disabled=false
 return choose([1,5,20].includes(level)?level:0)
}).catch(fail)
