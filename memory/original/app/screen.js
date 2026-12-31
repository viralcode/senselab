'use strict';
const $=id=>document.getElementById(id),write=(id,v)=>{$(id).textContent=v}
const colors=['#131e29','#197ddd','#ed4850','#28b06b','#ffd547','#909498','#ce3a93','#ff8e27','#66dbec','#862846']
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
let index=[],current=null,source=null,active='',pool='',revision=0,brush=2,own=false
const cache={}
async function get(s){
 if(!cache[s]){const r=await fetch(s+'.json');if(!r.ok)throw Error('Unable to load puzzle data. Retry when connected.');cache[s]=await r.json()}
 return cache[s]
}
function tag(parent,name,text,cs){
 const e=document.createElement(name);if(text!=null)e.textContent=text
 if(cs)e.className=cs
 parent.append(e);return e
}
function board(a,canvas=document.createElement('canvas')){
 const m=a[0].length,n=a.length,scale=32
 canvas.width=m*scale;canvas.height=n*scale
 canvas.setAttribute('role','img');canvas.setAttribute('aria-label',n+' rows by '+m+' columns')
 const c=canvas.getContext('2d')
 c.fillStyle='#44505b';c.fillRect(0,0,m*scale,n*scale)
 a.forEach((row,i)=>row.forEach((v,j)=>{c.fillStyle=colors[v];c.fillRect(j*scale+1,i*scale+1,scale-2,scale-2)}))
 return canvas
}
function changes(){return own||!equal(current,source)}
function cell(parent,title,g,summary,ok){
 const e=tag(parent,'div',null,'box')
 tag(e,'b',title)
 if(g)e.append(board(g));else tag(e,'div','?','empty')
 if(summary)tag(e,'small',summary,ok==null?'':ok?'pass':'fail')
}
function show(p=null,truth=null,combined=null){
 write('tests','');write('status','')
 current.queries.forEach((grid,i)=>{
   if(current.queries.length>1)tag($('tests'),'small','Test '+(i+1))
   const block=tag($('tests'),'div',null,'compare')
   cell(block,'Input',grid)
   const score=g=>equal(g,truth[i])?'Exact match':'Miss'
   cell(block,'Neural · live',p?.neural[i],truth&&p?score(p.neural[i]):null,truth&&p?equal(p.neural[i],truth[i]):null)
   if(truth){
     cell(block,'Combined · saved',combined.grid[i],score(combined.grid[i]),equal(combined.grid[i],truth[i]))
     cell(block,'Reference',truth[i],'Answer key')
   }
 })
 if(p){
   const box=$('status')
   tag(box,'b',truth?(equal(p.neural,truth)?'Neural solver got it right.':'Neural solver missed this puzzle.'):'New prediction computed locally.',truth?(equal(p.neural,truth)?'pass':'fail'):'')
   tag(box,'p',p.memories+' experience networks trained in two passes. Features selected from the examples include '+p.features.map(f=>({raycrosscount:'number of visible marks along the row and column',rayallcount:'number of visible marks in all eight directions',color:'cell color',foreground:'foreground or background',empty1_size:'area of the empty region',empty1_height:'height of the empty region'}[f]||f.replaceAll('_',' '))).join(', ')+'.')
   if(truth){
     const label={objects:'object rules',geometry:'geometry',prior:'original rules',relations:'relational trees',neural:'the experience network'}
     tag(box,'p','The combined system used '+label[combined.method]+' and '+(equal(combined.grid,truth)?'solved':'missed')+' this puzzle. The old system '+(equal(combined.old,truth)?'solved it.':'missed it.'))
   }else tag(box,'p','This input has no reference answer. The benchmark totals above are unchanged.')
 }
}
function setup(task,custom){
 own=custom;source=task;current=structuredClone(task)
 $('editor').hidden=true;write('trials','Edit input');write('pairs','');write('notice','')
 write('testTitle',custom?'Custom input':'Unseen input')
 for(const t of current.train){
   const d=tag($('pairs'),'div',null,'pair');d.append(board(t.input));tag(d,'span','→');d.append(board(t.output))
 }
 write('caption',own?'Using your puzzle. Choose Next to return to the benchmark.':active==='137f0df0'?'Featured success · Change the input to test a new prediction.':'Public puzzle · '+active+' · Every test grid must match exactly.')
 show();$('run').disabled=false
}
async function load(){
 const v=++revision;$('run').disabled=true;active=$('puzzle').value;pool=$('set').value
 const tasks=await get(pool);if(v!==revision)return;setup(tasks[active],false)
}
function changeSet(first=false){
 const set=$('set').value
 write('puzzle','')
 for(const [s,k] of index)if(s===set)$('puzzle').add(new Option(k,k))
 if(first)$('puzzle').value='137f0df0'
 const scores=set==='arc'?['15 / 400','19 / 400','91 / 400']:['0 / 120','0 / 120','1 / 120']
 ;['oldTotal','newTotal','allTotal'].forEach((id,i)=>write(id,scores[i]))
 load().catch(err=>write('notice',err.message))
}
$('set').onchange=()=>changeSet()
$('puzzle').onchange=()=>load().catch(err=>write('notice',err.message))
$('next').onclick=()=>{const e=$('puzzle');e.selectedIndex=(e.selectedIndex+1)%e.length;e.onchange()}
$('run').onclick=async()=>{
 const v=++revision
 $('run').disabled=true;write('notice','');write('run','Training…')
 try{
   await new Promise(r=>setTimeout(r,40))
   if(v!==revision)return
   const p=infer(gridTask(current))
   if(changes())show(p)
   else{
     const [truth,combined]=await Promise.all([get(pool+'-key'),get(pool+'-scores')])
     if(v===revision)show(p,truth[active],combined[active])
   }
 }catch(e){write('notice',e.message)}
 finally{write('run','Train & predict on this device');$('run').disabled=false}
}
function repaint(){revision++;board(current.queries[0],$('paint'));show()}
$('trials').onclick=()=>{if(!current)return;const ed=$('editor');ed.hidden=!ed.hidden;write('trials',ed.hidden?'Edit input':'Close editor');board(current.queries[0],$('paint'))}
$('reset').onclick=()=>{current=structuredClone(source);repaint()}
colors.forEach((color,i)=>{
 const el=tag($('brush'),'button');el.style.background=color;el.setAttribute('aria-label','Color '+i);el.setAttribute('aria-pressed',String(i===brush))
 el.onclick=()=>{brush=i;Array.from($('brush').children).forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)))}
})
$('paint').onclick=e=>{
 const a=current.queries[0],m=a[0].length,n=a.length,rect=e.currentTarget.getBoundingClientRect()
 const z=Math.min(rect.width/m,rect.height/n),x=Math.floor((e.clientX-rect.left-(rect.width-m*z)/2)/z),y=Math.floor((e.clientY-rect.top-(rect.height-n*z)/2)/z)
 if(a[y]?.[x]!==undefined){a[y][x]=brush;repaint()}
}
$('use').onclick=()=>{
 try{
   const raw=JSON.parse($('custom').value)
   const valid=g=>Array.isArray(g)&&g.length>0&&g.length<=30&&g.every(a=>Array.isArray(a)&&a.length===g[0].length&&a.length>0&&a.length<=30&&a.every(v=>Number.isInteger(v)&&v>=0&&v<=9))
   const list=a=>Array.isArray(a)&&a.length>=1&&a.length<=8
   if(!list(raw.train)||!list(raw.queries)||!raw.train.every(t=>valid(t.input)&&valid(t.output))||!raw.queries.every(valid))throw Error('Use 1 to 8 valid teaching pairs and 1 to 8 input grids.')
   revision++;setup(raw,true);write('invalid','');$('testTitle').scrollIntoView({block:'start'})
 }catch(e){write('invalid',e.message)}
}
get('index').then(x=>{index=x;changeSet(true)}).catch(e=>write('notice',e.message))
