// Append-only, local symbolic memory with typed links and provenance.
class Facts {
 constructor(){this.rows=[]}
 clean(s){return s.trim().toLowerCase().replace(/\s+/g,' ').replace(/[.?!]+$/,'').replace(/^(a|an|the) /,'')}
 put(raw){
   const s=this.clean(raw).replace(/^(actually|correction|now),? /,'').replace(' is now ',' is ').replace("can't ","cannot ")
   let m,rel,key,val,owner;
   if(m=s.match(/^(.+?) (can|cannot|can not) (.+)$/)){
     rel='ability';owner=m[1];key=this.clean(m[3]);val=m[2]==='can'
   }else if(m=s.match(/^(.+?) (?:is (?:in|at|inside)|moved to|went to) (.+)$/)){
     rel='place';owner=m[1];key='';val=this.clean(m[2])
   }else if(m=s.match(/^(.+?) (?:carries|holds|has picked up) (.+)$/)){
     rel='place';owner=m[2];key='';val=this.clean(m[1])
   }else if(m=s.match(/^(.+?) is (?:a|an) (.+)$/)){
     rel='type';owner=m[1];key='';val=this.clean(m[2])
   }else return null
   owner=this.clean(owner)
   if(!owner||!/^[- 'a-z0-9]+$/.test(owner)||val===''||this.rows.length>=500)return null
   const row={id:this.rows.length+1,raw,owner,rel,key,val}
   this.rows.push(row);return row
 }
 last(who,rel,key='',until=this.rows.length){
   return this.rows.slice(0,until).reverse().find(r=>r.owner===who&&r.rel===rel&&r.key===key)
 }
 location(owner,until){
   let path=[],seen=new Set()
   while(!seen.has(owner)){
     seen.add(owner)
     const row=this.last(owner,'place','',until)
     if(!row)return {value:path.length?owner:null,path}
     path.push(row);owner=row.val
   }
   return {value:null,path}
 }
 ask(raw){
   const s=this.clean(raw)
   let m,trace=[],answer='I don’t know.',status='Unknown'
   if(m=s.match(/^where (is|was) (.+?)(?: before| now)?$/)){
     const who=this.clean(m[2]),current=this.location(who,this.rows.length)
     let result=current
     if(m[1]==='was'||s.endsWith(' before')){
       result={value:null,path:[]}
       for(let t=this.rows.length-1;t>0;t--){
         const r=this.location(who,t)
         if(r.value&&r.value!==current.value&&!this.last(r.value,'place','',this.rows.length)){result=r;break}
       }
     }
     trace=result.path
     if(result.value){answer=result.value;status=result.path.length>1?'Linked facts':'Recorded'}
   }else if(m=s.match(/^(?:what|who) is (.+)$/)){
     const row=this.last(this.clean(m[1]),'type')
     if(row){answer=row.val;trace=[row];status='Recorded'}
   }else if(m=s.match(/^can (?:a |an |the )?([^ ]+) (.+)$/)){
     const who=m[1],key=this.clean(m[2]);let cur=who,seen=new Set()
     while(!seen.has(cur)){
       seen.add(cur)
       const rule=this.last(cur,'ability',key)
       if(rule){trace.push(rule);status=trace.length>1?'Inherited':'Recorded';answer=rule.val?'Yes.':'No.';break}
       const type=this.last(cur,'type')
       if(!type)break
       trace.push(type);cur=type.val
     }
     if(status==='Unknown'){
       const kind=this.last(who,'type')?.val||who
       const peers=[]
       for(const name of new Set(this.rows.map(r=>r.owner))){
         const type=this.last(name,'type'),obs=this.last(name,'ability',key)
         if(type?.val===kind&&obs)peers.push([type,obs])
       }
       if(peers.length>=2){
         const yes=peers.filter(p=>p[1].val).length
         status=yes===peers.length||yes===0?'Hypothesis':'Conflicting examples'
         answer=(status==='Hypothesis'?(yes?'Possibly yes. ':'Possibly no. '):'Unsure. ')+yes+' of '+peers.length+' observed members can '+key+'.'
         trace=[this.last(who,'type'),...peers.flat()].filter(Boolean)
       }
     }
   }else return null
   return {answer,status,trace}
 }
}
if(typeof module!=='undefined')module.exports=Facts
