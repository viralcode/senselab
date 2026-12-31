'use strict';
const el=id=>document.getElementById(id),player=el('sound');
let clip=0,own=null,model=null,blob=null,version=0;
function select(){
 version++;
 el('result').hidden=true;el('claimBox').hidden=true;
 player.pause();
 if(blob)URL.revokeObjectURL(blob);
 blob=own?URL.createObjectURL(own):null;
 player.src=blob||'model/'+clip+'.wav';
 el('title').textContent=own?'Your recording':'Test clip '+(clip+1)+' of 30';
 el('status').textContent=model?'Ready to run on your device.':'First run downloads 28 MB. No training or uploads.';
}
el('next').onclick=()=>{clip=own?clip:(clip+1)%30;own=null;el('file').value='';select()};
el('file').onchange=e=>{if(e.target.files.length){own=e.target.files[0];select()}};
async function get(file,json=false){
 const r=await fetch('model/'+file);
 if(!r.ok)throw Error('Could not download the model. Check your connection and try again.');
 return json?r.json():r.arrayBuffer();
}
async function loadModel(){
 let count=0;
 const arrays=await Promise.all(['keys0','keys1','keys2','keys3','Z','B','C'].map(async name=>{
 const a=await get(name+'.bin');el('status').textContent='Loading model · '+(++count)+' of 7 parts';return new Float32Array(a)}));
 return {keys:arrays.slice(0,4),Z:arrays[4],B:arrays[5],C:arrays[6],filter:await get('filter.json',true),heads:await get('verifier.json',true),attention:await get('attention.json',true)};
}
async function input(file,i){
 if(!file){
  const buf=await get(i+'.wav'),data=new DataView(buf);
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
 if(audio.duration<.1||audio.duration>10)throw Error('Use a single digit lasting 0.1 to 10 seconds.');
 return audio.getChannelData(0);
}
el('run').onclick=async()=>{
 const id=version,file=own,i=clip;
 el('run').disabled=true;el('result').hidden=true;el('claimBox').hidden=true;
 try{
   el('status').textContent='Reading audio…';
   const wave=await input(file,i);
   if(!model)model=await loadModel();
   if(version!==id)return;
   el('status').textContent='Comparing 30,485 memories…';
   await new Promise(r=>setTimeout(r,25));
   const features=encodeSound(wave,model.filter),p=recognize(features,model),att=attention(features,model.attention);
   const target=file?null:(await get('clips.json',true))[i].digit;
   if(version!==id)return;
   el('number').textContent=p.best;
   el('answer').textContent=file?'Your clip':(target===p.best?'Correct':'Missed')+' · recording says '+target;
   el('ranking').innerHTML=p.scores.map((s,c)=>({s,c})).sort((a,b)=>b.s-a.s).slice(0,3).map(({s,c})=>'<div class="row"><b>'+c+'</b><div class="track"><div style="width:'+s*100+'%"></div></div><span class="pct">'+(100*s).toFixed(1)+'%</span></div>').join('');
   el('find').textContent='The closest experience IDs were '+p.ids.join(', ')+'. Their pooled scores favored '+p.before+'. After applying the belief networks, the top digit was '+p.best+'.';
   el('status').textContent='Computed on this device. Top three scores below.';
   el('result').hidden=false;
   const pair=att.map((s,k)=>(s+p.scores[k])*.5);
   const view=(name,a)=>'<div class="row"><span>'+name+'</span><b>'+a.indexOf(Math.max(...a))+' · '+(100*Math.max(...a)).toFixed(1)+'%</b></div>';
   el('otherModels').innerHTML=view('Experience',p.scores)+view('Transformer',att)+view('Combined',pair);
   const update=()=>{
     const digit=Number(el('digit').value),q=checkClaim(p,digit,model.heads);
     el('verdict').textContent=(q.decision>=.65?'Supports ':q.decision<=.35?'Contradicts ':'Uncertain about ')+digit;
     el('checks').textContent='Support for '+digit+' · '+(100*q.support).toFixed(1)+'%  /  Against · '+(100*q.contradict).toFixed(1)+'% (alternative '+q.other+')';
   };
   el('digit').value=String(p.best);el('digit').onchange=update;update();el('claimBox').hidden=false;
 }catch(e){if(id===version)el('status').textContent=e.name==='EncodingError'?'Could not decode this clip. Try a WAV file.':e.message}
 finally{el('run').disabled=false}
};
