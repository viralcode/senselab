'use strict'
const $=s=>document.getElementById(s),tabs=Array.from(document.querySelectorAll('[data-mode]'))
let mode='linked',predict,rows,labels,start,bm,lookup,luke,grades,serial=0
const books='Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|1 Samuel|2 Samuel|1 Kings|2 Kings|1 Chronicles|2 Chronicles|Ezra|Nehemiah|Esther|Job|Psalms|Proverbs|Ecclesiastes|Song of Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|Matthew|Mark|Luke|John|Acts|Romans|1 Corinthians|2 Corinthians|Galatians|Ephesians|Philippians|Colossians|1 Thessalonians|2 Thessalonians|1 Timothy|2 Timothy|Titus|Philemon|Hebrews|James|1 Peter|2 Peter|1 John|2 John|3 John|Jude|Revelation'.split('|')
const codes='Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh Esth Job Ps Prov Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos Obad Jonah Mic Nah Hab Zeph Hag Zech Mal Matt Mark Luke John Acts Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim Titus Phlm Heb Jas 1Pet 2Pet 1John 2John 3John Jude Rev'.split(' ')
function label(r){let [k,c,n]=r.split('.');return books[codes.indexOf(k)]+' '+c+':'+n}
async function get(path,Type){const r=await fetch(path);if(!r.ok)throw Error('Could not load the network. Please reload.');return Type?new Type(await r.arrayBuffer()):r.json()}
function fail(e){$('status').textContent=e.message}
function text(root,type,value){const t=document.createElement(type);t.textContent=value;root.append(t);return t}
function bookChapter(c,n){
 $('chapter').value=c;$('number').replaceChildren()
 for(let r of luke)if(r[0].split('.')[1]===String(c)){
  let u=r[0].split('.')[2];$('number').add(new Option('Verse '+u,u))
 }
 if(n)$('number').value=n
 show().catch(fail)
}
async function show(){
 const id=++serial,k=$('chapter').value+'.'+$('number').value,ref='Luke.'+k,i=lookup.get(ref)-start
 $('ref').textContent=label(ref);$('verse').textContent=rows[start+i][1];$('results').replaceChildren()
 $('preset').value=Array.from($('preset').options).some(o=>o.value===k)?k:''
 tabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)))
 $('explain').textContent=({linked:'Live neural ranking of 64 candidates using each verse and its neighbors.',bm25:'Saved word search across the other 65 books, using just this verse.',context:'Text similarity including nearby verses, without neural scoring.'})[mode]
 let chosen=mode==='bm25'?bm[ref].slice(0,5).map(r=>lookup.get(r)):predict(i).sort((a,b)=>b[mode]-a[mode]).slice(0,5).map(x=>x.id)
 if(!grades)grades=await get('grade.json')
 if(id!==serial)return
 let key=grades[i],hits=chosen.filter(t=>key.includes(t)).length
 $('status').replaceChildren()
 text($('status'),'strong',key.length?(hits+' of 5 listed in OpenBible cross-references'):'No eligible cross-reference for grading')
 chosen.forEach((t,j)=>{
  let card=document.createElement('article'),head=document.createElement('div'),hit=key.includes(t)
  if(hit)card.className='hit'
  head.className='split';card.append(head)
  text(head,'b',(j+1)+' · '+label(rows[t][0]))
  text(head,'small',!key.length?'Ungraded':hit?'✓ Listed link':'Unlisted')
  text(card,'p',rows[t][1]);$('results').append(card)
 })
}
async function init(){
 const [meta,v,e,f,m,d,control]=await Promise.all([get('meta.json'),get('verses.json'),get('edges.bin',Uint16Array),get('features.bin',Float32Array),get('net.bin',Float32Array),get('ids.bin',Uint16Array),get('bm25.json')])
 rows=v;start=meta.n;bm=control;predict=network(start,m,e,f,d)
 lookup=new Map(rows.map((r,i)=>[r[0],i]));luke=rows.slice(start)
 for(let c=1;c<=24;c++)$('chapter').add(new Option('Chapter '+c,c))
 for(let t of ['preset','chapter','number','next'])$(t).disabled=false
 $('preset').onchange=()=>{if($('preset').value)bookChapter(...$('preset').value.split('.'));else $('chapter').focus()}
 $('chapter').onchange=()=>bookChapter($('chapter').value)
 $('number').onchange=()=>show().catch(fail)
 $('next').onclick=()=>{
  const i=lookup.get('Luke.'+$('chapter').value+'.'+$('number').value)-start
  bookChapter(...luke[(i+1)%luke.length][0].split('.').slice(1))
 }
 tabs.forEach(b=>b.onclick=()=>{mode=b.dataset.mode;show().catch(fail)})
 let q=location.hash.slice(1)
 bookChapter(...(lookup.has('Luke.'+q)?q:'15.22').split('.'))
}
init().catch(fail)
