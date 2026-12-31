// Only explicit teaching events enter the optimizer. History reconstructs the same weights.
const STORE='senseLab.live.v1',MAX=1000;
let teaching=true, events=[], brain=new ExperienceNet(features.keys), recent=null, savedOK=true, testReport='', resume=0;
const pct=p=>(100*p).toFixed(1)+'%';
function checkData(d){
 if(!d||d.version!==1||!Array.isArray(d.events)||d.events.length>MAX||!d.events.every(e=>Array.isArray(e)&&e.length===2&&Number.isInteger(e[0])&&e[0]>=0&&e[0]<cases.length&&Number.isInteger(e[1])&&e[1]>=0&&e[1]<3))throw Error('Invalid lesson data')
 return d.events;
}
function record(){
 return JSON.stringify({version:1,events,index});
}
function save(){
 try{localStorage.setItem(STORE,record());savedOK=true}catch(e){savedOK=false}
}
function rebuild(){
 brain=new ExperienceNet(features.keys);recent=null;testReport='';
 for(const [i,k] of events)brain.teach(i,features.images[i][k]);
}
try{
 const data=localStorage.getItem(STORE)
 if(data){
  const d=JSON.parse(data);events=checkData(d);rebuild();
  if(Number.isInteger(d.index)&&d.index>=0&&d.index<cases.length)resume=d.index
 }
}catch(e){savedOK=false}
function lesson(k){
 if(events.length>=MAX){alert('This demo holds 1,000 lessons. Save a backup before resetting.');return}
 const before=brain.predict(features.keys[index]),target=features.images[index][k];
 const related=brain.teach(index,target);
 events.push([index,k]);testReport='';
 recent={index,k,d:best(target),before,related};save();show();
}
function livePanel(){
 const p=brain.predict(features.keys[index]),pick=best(p),r=recent?.index===index?recent:null, num=events.length;
 const informed=!!num&&p[pick]>.10001;
 $('count').textContent=num+' lesson'+(num===1?'':'s')+' · '+brain.beliefs.size+' digit'+(brain.beliefs.size===1?'':'s');
 $('saved').textContent=!savedOK?'Temporary · back up below':num?'Saved in this browser':'On this device';
 $('undo').disabled=!num;$('clearLive').disabled=!num;$('exportLive').disabled=!num;
 $('score').disabled=!num;
 $('bars').innerHTML=p.map((v,j)=>'<div class="'+(informed&&pick===j?'lead':'')+'" title="'+j+' · '+pct(v)+'"><i><b style="height:'+Math.max(2,100*v)+'%"></b></i>'+j+'</div>').join('');
 if(r){
  $('delta').textContent='Digit '+r.d+' · '+pct(r.before[r.d])+' to '+pct(p[r.d]);
  const m=brain.nodes.get(index),b=brain.beliefs.get(r.d);
  $('changes').textContent='I read your choice as '+r.d+'. My guess is now '+pick+'. '+b.count+' lesson'+(b.count===1?'':'s')+' for '+r.d+' across all voices. This recording has '+m.width+' hidden units.';
 }else{
  $('delta').textContent=informed?'My guess is '+pick+' · '+pct(p[pick]):'No preference yet · 10% each';
  $('changes').textContent=num?(brain.nodes.has(index)?'I remember this clip. Teach it again or choose another picture to correct me.':'I haven’t trained on this clip. This guess uses other lessons.'):'All ten digits start equally likely. Your tap changes the weights.';
 }
 $('netCount').textContent=brain.nodes.size+' sound '+(brain.nodes.size===1?'net':'nets');
 $('testResult').textContent=testReport;
 $('beliefs').textContent=brain.beliefs.size?Array.from(brain.beliefs).sort((a,b)=>a[0]-b[0]).map(([c,b])=>'Digit '+c+' ('+b.count+')').join(' · '):'No lessons yet.';
 $('buttons').replaceChildren()
 if(r){
   const next=cases.findIndex((v,i)=>i!==index&&v.d===cases[index].d&&!brain.nodes.has(i));
   if(next>=0){
    const b=document.createElement('button');b.textContent='Try a different voice';b.onclick=()=>select(next);$('buttons').append(b);
   }
 }
}
function bindLive(){
 $('live').onclick=()=>{teaching=true;mixing=false;alt=0;guess=-1;voice();show()};
 $('undo').onclick=()=>{if(!events.length)return;const [i]=events.pop();rebuild();select(i);save();show()};
 $('score').onclick=()=>{
   if(!events.length)return;
   const n=features.probes.reduce((a,x,i)=>a+Number(best(brain.predict(x))===features.truth[i]),0)
   testReport=n+' of 120 correct ('+pct(n/120)+') across 10 possible digits.';$('testResult').textContent=testReport
 };
 $('clearLive').onclick=()=>{if(confirm('Remove every live lesson in this browser? You can load a saved backup later.')){events=[];rebuild();select(0);save();show();$('backupInfo').textContent='Lessons cleared.'}};
 $('exportLive').onclick=()=>{
   const a=document.createElement('a');a.download='SenseLab-'+events.length+'-lessons.json';
   const url=URL.createObjectURL(new Blob([record()],{type:'application/json'}));a.href=url;
   document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
   $('backupInfo').textContent='Keep the JSON file to replay these lessons on another device.';
 };
 $('importLive').onclick=()=>$('fileLive').click();
 $('fileLive').onchange=async e=>{
   const file=e.target.files[0];if(!file)return;
   e.target.value='';
   try{
     if(file.size>80000)throw Error();
     const incoming=checkData(JSON.parse(await file.text()));
     if(events.length&&!confirm('Replace the current lessons with this backup?'))return;
     events=incoming;rebuild();select(events.at(-1)?.[0]??0);save();show();
     $('backupInfo').textContent='Loaded '+events.length+' lessons.'
   }catch(e){$('backupInfo').textContent='Choose a valid Sense Lab lesson backup.'}
 };
}
