'use strict';
const el=id=>document.getElementById(id),txt=(id,v)=>{el(id).textContent=v};
const add=(id,tag,v)=>{const c=document.createElement(tag);c.textContent=v;el(id).append(c);return c};
function storage(key,v){
 try{if(v!==undefined)localStorage.setItem('open2-'+key,JSON.stringify(v));else return JSON.parse(localStorage.getItem('open2-'+key)||'[]')}
 catch{txt('saved','Storage unavailable. Changes may last only until reload.');return []}
}
const facts=new Facts();
for(const s of storage('rows'))facts.put(s)
function draw(){
 txt('count',facts.rows.length+' stored fact'+(facts.rows.length===1?'':'s'));txt('history','')
 for(const r of facts.rows)add('history','div',r.id+' · '+r.raw)
 el('history').scrollTop=el('history').scrollHeight
 storage('rows',facts.rows.map(r=>r.raw))
}
function say(s){
 if(!s.trim())return
 const query=facts.ask(s),rec=query?null:facts.put(s)
 if(rec)draw()
 el('reply').hidden=false;txt('trace','')
 txt('state',query?query.status:rec?'Remembered':'Unsupported wording')
 txt('answer',query?query.answer:rec?rec.raw:'Try a short sentence from “What can I say?”')
 if(query)for(const row of query.trace)add('trace','li',row.raw)
}
el('chat').onsubmit=e=>{e.preventDefault();say(el('text').value);el('text').value=''}
el('undo').onclick=()=>{facts.rows.pop();draw();el('reply').hidden=true}
el('clear').onclick=()=>{if(confirm('Delete the facts in this tab?')){facts.rows=[];draw();el('reply').hidden=true}}
el('example').onclick=()=>{
 for(const s of ['Pip is a dax','A dax can glow','Mira carries Pip','Mira is in London'])say(s)
 say('Where is Pip?')
}
for(const s of ['Can Pip glow?','Mira moved to Toronto','Where is Pip?','Where was Pip before?'])add('suggest','button',s).onclick=()=>say(s)
draw()
function switchTo(isAudio){
 el('textSection').hidden=isAudio;el('audioSection').hidden=!isAudio
 el('textTab').setAttribute('aria-pressed',String(!isAudio));el('audioTab').setAttribute('aria-pressed',String(isAudio))
}
el('textTab').onclick=()=>switchTo(false);el('audioTab').onclick=()=>switchTo(true)
async function get(path,binary=false){const r=await fetch(path);if(!r.ok)throw Error('Unable to load recordings. Reload to retry.');return binary?r.arrayBuffer():r.json()}
let model,info,filter,custom,level,clipIndex=0,file=null,url=null,locked=false,generation=0
function stats(){
 txt('stats',model.nodes.size+' sound nets · '+model.size+' labels')
 txt('record',level+' / 50 examples per command. '+(model.labels.length?'Learned labels: '+model.labels.join(', '):''))
}
function act(fn){
 return async e=>{
   e?.preventDefault();if(locked)return;locked=true
   txt('message','');const controls=el('audioSection').querySelectorAll('button,input')
   controls.forEach(c=>c.disabled=true)
   try{
     if(!info){
       const data=await Promise.all([get('examples.json'),get('filter.json')]);[info,filter]=data
       custom=storage('audio');model=new GrowingNet(info.x.slice());level=0
       for(const lesson of custom)apply(lesson)
       stats()
     }
     await fn()
   }catch(err){txt('message',err.message)}
   finally{locked=false;controls.forEach(c=>c.disabled=false)}
 }
}
function apply(lesson){
 if(lesson.series){
   for(const [i,id] of info.support[level].entries())model.learn(id,info.names[i])
   level++
 }else{
   let id=model.keys.findIndex(key=>key.every((v,i)=>v===lesson.x[i]))
   if(id<0)id=model.keys.push(lesson.x)-1
   model.learn(id,lesson.name)
 }
}
function teach(lesson){
 apply(lesson);custom.push(lesson);storage('audio',custom);stats();el('forecast').hidden=true
}
el('audioTab').onclick=()=>{switchTo(true);act(()=>{})()}
for(const [id,n] of [['one',1],['five',5]])el(id).onclick=act(async()=>{
 if(level===50){txt('message','All 50 examples per word are already trained.');return}
 for(let i=0;i<n&&level<50;i++){teach({series:true});await new Promise(r=>setTimeout(r,0))}
})
el('reset').onclick=act(()=>{
 if(confirm('Erase the new sound lessons in this tab?')){
   custom=[];level=0;model=new GrowingNet(info.x.slice());storage('audio',[]);stats();el('forecast').hidden=true
 }
})
function select(){
 generation++;el('forecast').hidden=true;txt('message','')
 if(url)URL.revokeObjectURL(url)
 url=file?URL.createObjectURL(file):null
 el('sound').src=url||'samples/'+clipIndex+'.wav';txt('clip',file?'Your recording':'New voice · '+(clipIndex+1)+' / 25')
}
el('own').onchange=e=>{if(e.target.files.length){file=e.target.files[0];select()}}
el('next').onclick=()=>{if(!file)clipIndex=(clipIndex+1)%25;file=null;el('own').value='';select()}
async function input(file,i){
 if(!file){
  const buf=await get('samples/'+i+'.wav',true),data=new DataView(buf);
  for(let j=12;j<buf.byteLength-8;){
   const len=data.getUint32(j+4,true);
   if(data.getUint32(j)===0x64617461)return new Int16Array(buf,j+8,len/2);
   j+=8+len+(len%2);
  }
  throw Error('Unreadable sample.');
 }
 if(file.size>8000000)throw Error('Choose a short recording under 8 MB.');
 const ctx=new OfflineAudioContext(1,16000,16000);
 const audio=await ctx.decodeAudioData(await file.arrayBuffer());
 if(audio.duration<.1||audio.duration>10)throw Error('Use a single sound lasting 0.1 to 10 seconds.');
 return audio.getChannelData(0);
}
el('predict').onclick=act(async()=>{
 if(model.size<2){txt('message','Teach at least two labels first, or tap Add 1 per word.');return}
 const x=encodeSound(await input(file,clipIndex),filter)
 const p=model.predict(x),best=p.indexOf(Math.max(...p))
 txt('forecast','');el('forecast').hidden=false
 add('forecast','b',model.labels[best]+' · '+(100*p[best]).toFixed(1)+'%')
 if(!file)add('forecast','div','Recorded word: '+info.test[clipIndex].split('/')[0])
 else if(model.keys.some((k,j)=>model.nodes.has(j)&&k.every((v,i)=>v===x[i])))add('forecast','div','This exact sound was taught. Try another recording.')
 const clue=facts.ask('What is '+model.labels[best]+'?')
 if(clue&&clue.status!=='Unknown')add('forecast','div','Linked fact: '+clue.trace[0].raw)
})
el('teach').onsubmit=act(async()=>{
 if(!file)throw Error('Choose your own audio for this lesson. Test clips are reserved for evaluation.')
 const name=el('label').value.trim().toLowerCase()
 if(!name)return
 const x=encodeSound(await input(file,clipIndex),filter)
 teach({name,x});txt('message','Learned “'+name+'”. Try a different recording.');el('label').value=''
})
el('group').onclick=act(()=>{
 const found=groups(info.x,info.cut)
 const biggest=found[0]
 const counts={}
 for(const id of biggest){const word=info.files[id].split('/')[0];counts[word]=(counts[word]||0)+1}
 el('groupResult').hidden=false;txt('groupResult','')
 add('groupResult','b',found.length+' groups for five actual words')
 add('groupResult','div','After grouping, the label check found these words in the largest group: '+Object.entries(counts).map(([s,n])=>s+' × '+n).join(', ')+'.')
})
