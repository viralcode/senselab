const $=id=>document.getElementById(id),best=v=>v.indexOf(Math.max(...v)),toggle=(id,v)=>$(id).setAttribute("aria-pressed",v);
let index=0,stage=0,guess=-1,alt=0,reveal=0,trained=0,mixing=false;
cases.forEach((r,i)=>$('choose').add(new Option('Case '+(i+1),i)));
for(let k=0;k<3;k++){
 const b=document.createElement('button');
 b.innerHTML='<img alt="Option '+(k+1)+'"><span></span>';
 b.onclick=()=>{if(teaching)lesson(k);else{guess=k;show()}};
 $('options').append(b);
}
function voice(){
 let c=cases[index],name='clips/'+c.sounds[alt];
 $('voice').pause();$('voice').src=name+'.mp3';$('voice').load();
 $('alt').href=name+'.wav';$('speaker').textContent='Speaker · '+c.sp;
 $('credits').textContent='Audio file '+c.files[alt]+'. MNIST test images '+c.ids.join(', ')+'.';
}
function show(){
 const c=cases[index];$('choose').value=index;
 $('mixPanel').hidden=!mixing;$('matchPanel').hidden=mixing;
 toggle('live',teaching);toggle('learn',!mixing&&!teaching);toggle('mix',mixing);
 $('title').textContent=mixing?'Can sound fill the gap?':'Which digit do you hear?';
 $('intro').textContent=mixing?'Press play. Reveal the picture or switch the voice to see which clue changes the answer.':'Press play, then tap the matching image. See how the model changes its guess as it learns.';
 for(const id of ['liveState','liveResult','stats'])$(id).hidden=!teaching;
 $('stage').hidden=teaching;$('feedback').hidden=teaching;$('summary').hidden=teaching;
 if(teaching){
   $('title').textContent='Teach a spoken digit';
   $('intro').textContent='Press play. Tap the matching picture to train the network. Tap it again to reinforce it.';
   [...$('options').children].forEach((b,i)=>{
      b.firstChild.src='clips/'+c.ids[i]+'.png';
      const chosen=recent?.index===index&&recent.k===i;
      b.className=chosen?'trained':'';
      b.lastChild.textContent=chosen?'Taught':'Teach '+['A','B','C'][i];
   });
   livePanel();return;
 }
 const scores=c.scores[stage],pick=best(scores),sum=scores.reduce((u,v)=>u+v,0),labels=['A','B','C'];
 [...$('counts').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===stage));
 [...$('options').children].forEach((b,i)=>{
  b.firstChild.src='clips/'+c.ids[i]+'.png';
  b.className=guess<0?'':i===c.ans?'correct':i===guess?'chosen':'';
  b.lastChild.textContent=labels[i]+(guess<0?'':' · '+Math.round(100*scores[i]/sum)+'%');
 });
 $('feedback').innerHTML=guess<0?'Tap a digit to compare your choice with the model.':'<b>'+(guess===c.ans?'You got it.':'You chose '+labels[guess]+'.')+' The voice says '+c.d+'.</b>The model picks '+labels[pick]+'. '+(pick===c.ans?'That matches the voice.':'The correct image is '+labels[c.ans]+'.')+' Try a different training stage.';
 $('partial').src='clips/'+c.ids[c.ans]+(reveal?'':'m')+'.png';
 $('reveal').textContent=reveal?'Hide middle':'Reveal image';$('mislead').textContent=alt?'Restore voice':'Try a wrong voice';
 toggle('direct',!trained);toggle('weak',!!trained);
 const w=Number($('mixLevel').value),v=c.v[reveal],a=c.audio[trained][alt],z=v.map((x,i)=>x+w*Math.log(a[i]+1e-6)),pred=best(z);
 $('weight').textContent=w.toFixed(2);
 $('fusion').innerHTML='<b>Combined guess &nbsp;'+pred+' · '+(pred===c.d?'Correct':'Incorrect')+'</b>Vision picks '+best(v)+'. Sound picks '+best(a)+'.<br>The image is '+c.d+'. The voice says '+((c.d+alt)%10)+'.';
}
function select(i){recent=null;index=(i+cases.length)%cases.length;guess=-1;alt=reveal=0;$('mixLevel').value=1;if(teaching&&events.length)save();voice();show()}
$('choose').onchange=e=>select(+e.target.value);$('prev').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);
$('learn').onclick=()=>{teaching=false;guess=-1;mixing=false;alt=0;voice();show()};$('mix').onclick=()=>{teaching=false;mixing=true;show()};
$('reveal').onclick=()=>{reveal=1-reveal;show()};$('mislead').onclick=()=>{alt=1-alt;voice();show()};
$('direct').onclick=()=>{trained=0;show()};$('weak').onclick=()=>{trained=1;show()};$('mixLevel').oninput=show;
[...$('counts').children].forEach((b,i)=>b.onclick=()=>{stage=i;show()});bindLive();select(resume);
