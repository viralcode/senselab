/* Experience Graph • architecture proposed by Jijo John.
   Local, dependency-free reference implementation. See README.md for math.
   No remote models, network requests or answer-key lookup. */
(function(root,factory){
  const api=factory();
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  else Object.assign(root,api);
})(typeof globalThis==='object'?globalThis:this,function(){
  'use strict';
  const MAX=80, SCHEMA='experience-graph-2', SEPARATOR=' | ';
  const skip=new Set(('a an the to is was be been i me my we our us this that these those it its of for at from on in by please and or with you can could would will how what why do does did need want am are have has had if into your his her their they just help').split(' '));
  const zero=n=>Array(n).fill(0);
  const norm=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0));
  function key(s){return s.normalize('NFKC').toLowerCase().trim().replace(/\s+/gu,' ')}
  function clean(s,n,kind){
    if(typeof s!=='string'||!s.trim())throw Error('Enter '+kind+'.');
    const t=s.trim().replace(/\s+/gu,' ');
    if(t.length>n)throw Error(kind+' exceeds '+n+' characters.');
    return t;
  }
  function stem(t){
    if(t.length>4&&/ies$/.test(t))return t.slice(0,-3)+'y';
    if(t.length>4&&/s$/.test(t)&&!/(ss|us|is|as)$/.test(t))t=t.slice(0,-1);
    if(t.length>5&&/ing$/.test(t)) t=t.slice(0,-3).replace(/([bglmnprst])\1$/,'$1');
    else if(t.length>4&&/ed$/.test(t)) t=t.slice(0,-2).replace(/([bglmnprst])\1$/,'$1');
    return t;
  }
  function terms(s){
    const raw=key(s).match(/[\p{L}\p{N}\p{M}]+/gu)||[];
    const useful=raw.filter(t=>!skip.has(t));
    return [...new Set((useful.length?useful:raw).map(stem))];
  }
  function split(s){
    const a=clean(s,80,'an answer').split('|').map(t=>t.trim());
    if(a.length>5||a.some(x=>!x)||a.join(SEPARATOR).length>80)
      throw Error('Use 1 to 5 nonempty answer parts, up to 80 characters total.');
    return a;
  }
  function rand(seed){
    let s=seed>>>0;
    return ()=>((s=(Math.imul(1664525,s)+1013904223)>>>0)/4294967296-.5);
  }
  function soft(a){
    const top=Math.max(...a),e=a.map(x=>Math.exp(x-top)),s=e.reduce((v,w)=>v+w,0);
    return e.map(x=>x/s);
  }
  function draw(ids,k,scale,random){return ids.map(()=>Array.from({length:k},()=>random()*scale))}
  function stable(rows){return rows.sort((a,b)=>b.score-a.score||a.id-b.id)}
  class ExperienceGraph{
    constructor({seed=17,mode='mutual'}={}){
      if(!Number.isInteger(seed)||seed<0||seed>4294967295)throw Error('Invalid seed.');
      if(!['mutual','private','blocked','equal'].includes(mode))throw Error('Invalid training mode.');
      this.seed=seed; this.mode=mode; this.next=1; this.nodes=[]; this.heads=[];
      this.steps=0;this.last=null;this._index();
    }
    _index(){
      this.features=new Map();this.connections=[];
      let off=0;
      for(const head of this.heads){head.start=off;off+=head.labels.length}
      this.K=off;
      for(const [i,n] of this.nodes.entries()){
        n.features=terms(n.text);
        n.targets=split(n.answer).map((s,j)=>this.heads[j].labels.findIndex(l=>key(l)===key(s)));
        n.parts=[];n.neighbors=new Set();
        n.features.forEach((t,r)=>{
          if(!this.features.has(t))this.features.set(t,{t,items:[]});
          const f=this.features.get(t);
          const e={i,r,n,f};f.items.push(e);n.parts.push(e);
        });
      }
      const pairs=new Map();
      for(const f of this.features.values()){
        f.idf=1+Math.log((this.nodes.length+1)/(f.items.length+1));
        for(const a of f.items)for(const b of f.items)if(a.i<b.i){
          const code=a.i*MAX+b.i;
          if(!pairs.has(code))pairs.set(code,{a:a.n.id,b:b.n.id,terms:[]});
          pairs.get(code).terms.push(f.t);
          a.n.neighbors.add(b.n.id); b.n.neighbors.add(a.n.id);
        }
      }
      this.connections=[...pairs.values()];
      // For a structured answer, isolate evidence from minimal pairs.
      // If only one word and one answer part differ, teach that contrast
      // to just that head. Ambiguous swaps provide no extra supervision.
      this.nodes.forEach(n=>n.contrasts=[]);
      for(const f of this.features.values())f.roles=new Set();
      if(this.heads.length>1)for(let i=0;i<this.nodes.length;i++)for(let j=0;j<i;j++){
        const a=this.nodes[i],b=this.nodes[j];
        if(a.features.length!==b.features.length||a.features.length<2)continue;
        const diff=a.targets.map((t,k)=>t!==b.targets[k]?k:-1).filter(k=>k>=0);
        if(diff.length!==1)continue;
        const left=a.parts.filter(e=>!b.features.includes(e.f.t));
        if(left.length!==1)continue;
        a.contrasts.push([left[0],diff[0]]);
        b.contrasts.push([b.parts.find(e=>!a.features.includes(e.f.t)),diff[0]]);
      }
      for(const n of this.nodes)for(const [e,j] of n.contrasts)e.f.roles.add(j);
      for(const f of this.features.values()){
        f.mask=this.heads.flatMap((head,j)=>head.labels.map(()=>
          f.roles.size===1&&!f.roles.has(j)?0:1));
      }
    }
    _append(text,answer,id){
      if(!Number.isSafeInteger(this.next+1)||!Number.isSafeInteger(this.steps+32))
        throw Error('Model counter exhausted. Create a fresh model.');
      const parts=split(answer);
      if(this.nodes.length>=MAX)throw Error('Model full. Save a copy and start a new model, or forget an example.');
      if(this.heads.length&&parts.length!==this.heads.length)
        throw Error('This model needs '+this.heads.length+' answer part(s). Separate parts with |.');
      const xs=terms(text);
      if(!xs.length||xs.length>48)throw Error('Use 1 to 48 distinct words or numbers.');
      parts.forEach((s,j)=>{
        if(!this.heads[j])this.heads[j]={labels:[]};
        const labels=this.heads[j].labels;
        if(!labels.some(t=>key(t)===key(s))){
          const pos=this.heads.slice(0,j+1).reduce((sum,h)=>sum+h.labels.length,0);
          labels.push(s);
          for(const n of this.nodes)n.V.splice(pos,0,zero(n.h));
        }
      });
      const k=this.heads.reduce((s,h)=>s+h.labels.length,0);
      const rng=rand(this.seed+Math.imul(id,73013)),h=4;
      const n={id,text,answer:parts.join(SEPARATOR),h,W:draw(xs,h,1.25,rng),V:draw(zero(k),h,.38,rng),gate:zero(xs.length)};
      this.nodes.push(n);this._index();
      const grown=[];
      for(const p of this.nodes){
        // New context capacity is added gradually, with zero initial output.
        const wanted=4+2*Math.min(4,Math.floor(Math.sqrt(p.neighbors.size)));
        if(p.h>=wanted)continue;
        const random=rand(this.seed+Math.imul(p.id,11713)+p.h);
        for(const row of p.W)while(row.length<wanted)row.push(random()*1.25);
        for(const row of p.V)while(row.length<wanted)row.push(0);
        grown.push({id:p.id,from:p.h,to:wanted});p.h=wanted;
      }
      const pulse=this._loss([this.nodes.length-1],null,true);
      const impacts=this._gradStats(pulse.g);
      const rounds=this.nodes.length<=10?32:20;
      for(let s=0;s<rounds;s++){
        const grad=this._loss(null,null,true);
        this._apply(grad.g,.52);this.steps++;
      }
      this.last={id,kind:'added',grown,impacts,lossBefore:pulse.loss,
        lossAfter:this._loss([this.nodes.length-1],null,false).loss,rounds};
    }
    teach(text,answer){
      text=clean(text,320,'a situation');answer=split(answer).join(SEPARATOR);
      if(this.heads.length&&split(answer).length!==this.heads.length)
        throw Error('Use '+this.heads.length+' answer part(s) for this model. Separate parts with |.');
      const existing=this.nodes.find(n=>key(n.text)===key(text));
      if(existing){
        if(key(existing.answer)===key(answer)) return {kind:'unchanged',id:existing.id};
        // Rebuild without the incorrect observation, preserving IDs.
        const rows=this.list().filter(n=>n.id!==existing.id);
        rows.push({text,answer,id:existing.id});
        this._rebuild(rows);this.last.kind='corrected';
      }else{
        this._append(text,answer,this.next);this.next++;
      }
      return this.last;
    }
    _rebuild(rows){
      const m=new ExperienceGraph({seed:this.seed,mode:this.mode});m.next=this.next;
      for(const r of rows)m._append(r.text,r.answer,r.id);
      Object.assign(this,m);
    }
    forget(id){
      if(!this.nodes.some(n=>n.id===id))throw Error('Unknown experience ID.');
      this._rebuild(this.list().filter(n=>n.id!==id));this.last=null;
    }
    list(){
      return this.nodes.map(n=>({id:n.id,text:n.text,answer:n.answer,neurons:n.h,links:n.neighbors.size}));
    }
    info(){
      return {experiences:this.nodes.length,links:this.connections.length,
        terms:this.features.size,neurons:this.nodes.reduce((s,n)=>s+n.h,0),
        weights:this.nodes.reduce((s,n)=>s+(n.W.length+n.V.length)*n.h+n.gate.length,0),
        steps:this.steps,mode:this.mode,parts:this.heads.length};
    }
    _forward(){
      const K=this.K;
      for(const f of this.features.values()){
        const weights=soft(f.items.map(e=>e.n.gate[e.r]));
        f.out=zero(K);f.d=zero(K);
        f.items.forEach((e,b)=>{
          const {n,r}=e;
          e.share=weights[b];e.z=n.W[r].map(Math.tanh);e.out=zero(K);e.local=zero(K);
          for(let k=0;k<K;k++){
            let v=0;
            for(let u=0;u<n.h;u++)v+=n.V[k][u]*e.z[u];
            e.out[k]=v*f.mask[k];f.out[k]+=e.out[k]*e.share;
          }
        });
      }
    }
    _loss(indices=null,focus=null,back=true){
      this._forward();
      const K=this.K,priv=this.mode==='private';
      let loss=0;
      for(const i of (indices||this.nodes.keys())){
        const n=this.nodes[i],scores=zero(K),ds=zero(K);
        // Replay emphasizes words present in the current question, retaining
        // context to avoid treating each fragment as a complete label.
        const w=n.parts.map(e=>focus&&!focus.has(e.f.t)?.45:1);
        const size=norm(w);
        n.parts.forEach((e,r)=>{
          const out=priv?e.out:e.f.out;
          for(let k=0;k<K;k++)scores[k]+=w[r]/size*out[k];
        });
        this.heads.forEach(({start,labels},j)=>{
          // The null logit anchors one-class models and has no parameters.
          const p=soft([...scores.slice(start,start+labels.length),0]);
          loss-=Math.log(Math.max(1e-30,p[n.targets[j]]));
          for(let k=0;k<labels.length;k++)ds[start+k]=p[k]-(k===n.targets[j]?1:0);
        });
        for(const [e,j] of n.contrasts){
          const {start,labels}=this.heads[j],w=1.5/Math.sqrt(n.contrasts.length);
          const logits=priv?e.out:e.f.out;
          const prob=soft([...logits.slice(start,start+labels.length),0]);
          loss-=w*Math.log(Math.max(1e-30,prob[n.targets[j]]));
          if(back)for(let k=0;k<labels.length;k++){
            const d=w*(prob[k]-(k===n.targets[j]?1:0));
            e.f.d[start+k]+=d;e.local[start+k]+=d;
          }
        }
        if(back)n.parts.forEach((e,r)=>{
          for(let k=0;k<K;k++){
            const d=ds[k]*w[r]/size;
            e.f.d[k]+=d;e.local[k]+=d;
          }
        });
      }
      if(!back)return {loss};
      const g=this.nodes.map(n=>({W:n.W.map(()=>zero(n.h)),V:n.V.map(()=>zero(n.h)),gate:zero(n.gate.length)}));
      for(const f of this.features.values())for(const e of f.items){
        const {i,r,n,share,z,out,local}=e,grad=g[i];
        let gate=0;
        for(let k=0;k<K;k++){
          const d=f.mask[k]*(priv?local[k]:share*(this.mode==='blocked'?local[k]:f.d[k]));
          if(!priv&&this.mode!=='equal')gate+=share*f.d[k]*(out[k]-f.out[k]);
          if(d===0)continue;
          for(let u=0;u<n.h;u++){
            grad.V[k][u]+=d*z[u];
            grad.W[r][u]+=d*n.V[k][u]*(1-z[u]*z[u]);
          }
        }
        grad.gate[r]=gate;
      }
      return {loss,g};
    }
    _gradStats(g){
      return g.map((q,i)=>({id:this.nodes[i].id,hidden:norm(q.W.flat()),
        output:norm(q.V.flat()),gate:norm(q.gate)})).filter(x=>x.hidden+x.output+x.gate>1e-12);
    }
    _apply(g,rate,allowed=null){
      g.forEach((grad,i)=>{
        if(allowed&&!allowed.has(i))return;
        const n=this.nodes[i];
        const lr=rate/Math.sqrt(this.heads.length);
        for(const key of ['W','V']){
          for(let a=0;a<n[key].length;a++)for(let u=0;u<n.h;u++)
            n[key][a][u]-=lr*grad[key][a][u];
        }
        for(let a=0;a<n.gate.length;a++)
          n.gate[a]=Math.max(-1.5,Math.min(1.5,n.gate[a]-.08*lr*grad.gate[a]));
      });
    }
    probe(id){
      const i=this.nodes.findIndex(n=>n.id===id);
      if(i<0)throw Error('Unknown experience ID.');
      const {loss,g}=this._loss([i]);
      const copy=ExperienceGraph.fromJSON(this.toJSON());
      copy._apply(g,.52);
      const impacts=this._gradStats(g).map(impact=>{
        const j=this.nodes.findIndex(n=>n.id===impact.id);
        return {...impact,before:this._loss([j],null,false).loss,after:copy._loss([j],null,false).loss};
      });
      return {id,loss,impacts,after:copy._loss([i],null,false).loss};
    }
    _read(matches){
      this._forward();
      const weights=matches.map(t=>Math.sqrt(this.features.get(t).idf));
      const scale=norm(weights),scores=zero(this.K),votes=new Map();
      matches.forEach((t,r)=>{
        const f=this.features.get(t);
        for(const {n,out,share} of f.items){
          if(!votes.has(n.id))votes.set(n.id,{id:n.id,text:n.text,answer:n.answer,terms:[],logits:zero(this.K)});
          const v=votes.get(n.id);v.terms.push(t);
          for(let k=0;k<this.K;k++){
            const value=out[k]*share*weights[r]/scale;
            scores[k]+=value;v.logits[k]+=value;
          }
        }
      });
      const parts=this.heads.map(({start,labels})=>{
        const probs=soft([...scores.slice(start,start+labels.length),0]);
        const options=stable(labels.map((answer,j)=>({id:start+j,answer,score:probs[j]})));
        return {answer:options[0].answer,score:options[0].score,options,
          unknown:probs[probs.length-1],margin:options[0].score-Math.max(options[1]?.score||0,probs[probs.length-1])};
      });
      const trace=stable([...votes.values()].map(({logits,...v})=>{
        let score=0;
        for(const {options} of parts)score+=logits[options[0].id]-(options.length>1?logits[options[1].id]:0);
        return {...v,score};
      }));
      return {answer:parts.map(p=>p.answer).join(SEPARATOR),confidence:Math.min(...parts.map(p=>p.score)),trace,parts};
    }
    ask(text,{adapt=true}={}){
      text=clean(text,320,'a question');
      const words=terms(text),matches=words.filter(t=>this.features.has(t));
      const unknown=words.filter(t=>!this.features.has(t));
      const coverage=matches.length/Math.max(1,words.length);
      const base={text,matches,unknown,coverage,steps:0};
      if(!matches.length)return {...base,answer:'',abstain:true,confidence:0,trace:[],parts:[],
        reason:this.nodes.length?'No learned words match this question.':'Teach the first experience to start.'};
      const before=this._read(matches);
      const active=new Set(matches.flatMap(t=>this.features.get(t).items.map(e=>e.i)));
      let after=before,steps=0;
      if(adapt){
        // Inference is transactional. Only the copy receives temporary gradients.
        const copy=ExperienceGraph.fromJSON(this.toJSON()),focus=new Set(matches);
        for(let s=0;s<5;s++){
          const {g}=copy._loss([...active],focus);
          copy._apply(g,.22,active);steps++;
        }
        after=copy._read(matches);
      }
      let reason='';
      // Word order is discarded. Don't break ties between incompatible
      // lessons with the same retained words or infer a missing role.
      const matchSet=new Set(matches);
      const duplicates=this.nodes.filter(n=>n.features.length===matchSet.size&&
        n.features.every(t=>matchSet.has(t)));
      const conflict=new Set(duplicates.map(n=>key(n.answer))).size>1;
      const missing=[],clashes=[];
      for(let j=0;j<this.heads.length;j++){
        const clues=matches.map(t=>this.features.get(t)).filter(f=>f.roles.size===1&&f.roles.has(j));
        const values=new Set();
        for(const f of clues){
          const ys=new Set(f.items.map(e=>e.n.targets[j]));
          if(ys.size===1)values.add([...ys][0]);
        }
        if(values.size>1)clashes.push(j+1);
        if(matches.every(t=>!this.features.get(t).mask[this.heads[j].start]))missing.push(j+1);
      }
      if(conflict)reason='Different answers were taught for the same set of words.';
      else if(missing.length)reason='No matching evidence for answer part '+missing.join(', ')+'.';
      else if(clashes.length)reason='Conflicting clues for answer part '+clashes.join(', ')+'.';
      else if(unknown.some(t=>['not','never','without','except','cannot'].includes(t)))reason='An unfamiliar negative word could change the meaning.';
      else if(coverage<.22)reason='Too few familiar words.';
      else if(after.parts.some(p=>p.margin<.09||p.score<.40))reason='The leading answers are too close or weak.';
      else if(before.answer!==after.answer)reason='The answer changed during replay.';
      return {...base,...after,steps,abstain:!!reason,reason,
        before:{answer:before.answer,confidence:before.confidence}};
    }
    toJSON(){
      return {format:SCHEMA,seed:this.seed,mode:this.mode,next:this.next,steps:this.steps,
        labels:this.heads.map(h=>h.labels.slice()),
        nodes:this.nodes.map(({id,text,answer,h,W,V,gate})=>({id,text,answer,h,
          W:W.map(a=>a.slice()),V:V.map(a=>a.slice()),gate:gate.slice()}))};
    }
    static fromJSON(obj){
      const fail=()=>{throw Error('Invalid or incompatible Experience Graph checkpoint.')};
      if(!obj||obj.format!==SCHEMA||!Array.isArray(obj.nodes)||obj.nodes.length>MAX||
        !Array.isArray(obj.labels)||obj.labels.length>5||!Number.isSafeInteger(obj.next)||obj.next<1||
        !Number.isSafeInteger(obj.steps)||obj.steps<0||obj.next>=Number.MAX_SAFE_INTEGER||obj.steps>Number.MAX_SAFE_INTEGER-32||obj.seed===undefined||!obj.mode)fail();
      const m=new ExperienceGraph({mode:obj.mode,seed:obj.seed});
      const ids=new Set(),texts=new Set(),heads=[];
      function vector(a,l){if(!Array.isArray(a)||a.length!==l||!a.every(x=>Number.isFinite(x)&&Math.abs(x)<1000))fail();return a.slice()}
      for(const n of obj.nodes){
        if(!n||!Number.isSafeInteger(n.id)||n.id<1||n.id>=obj.next||ids.has(n.id)||
          ![4,6,8,10,12].includes(n.h)||clean(n.text,320,'a situation')!==n.text||
          texts.has(key(n.text)))fail();
        const parts=split(n.answer);
        if(parts.length!==obj.labels.length||parts.join(SEPARATOR)!==n.answer)fail();
        parts.forEach((v,j)=>{
          if(!heads[j])heads[j]={labels:[]};
          const labels=heads[j].labels;
          if(!labels.some(l=>key(v)===key(l)))labels.push(v);
        });
        ids.add(n.id);texts.add(key(n.text));
      }
      if(JSON.stringify(heads.map(h=>h.labels))!==JSON.stringify(obj.labels))fail();
      const K=heads.reduce((s,h)=>s+h.labels.length,0);
      m.heads=heads;m.steps=obj.steps;m.next=obj.next;
      for(const {id,text,answer,h,W,V,gate} of obj.nodes){
        const count=terms(text).length;
        if(!count||count>48||!Array.isArray(W)||!Array.isArray(V)||W.length!==count||V.length!==K)fail();
        m.nodes.push({id,text,answer,h,W:W.map(a=>vector(a,h)),V:V.map(a=>vector(a,h)),gate:vector(gate,count)});
      }
      m._index();return m;
    }
  }
  return {ExperienceGraph,terms};
});
