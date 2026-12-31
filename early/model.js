// The learner has no access to the answer key or word groups.
// Each word is mapped to a vector of 24 learned weights. A phrase
// is their sum, so word order plays no role. A shared decoder maps
// the sum to 12 scores. Both layers are trained by gradient descent.
class Learner {
  constructor(replay=true, seed=42) {
    this.replay=replay;
    this.mem=[];
    this.vocab=new Map();
    this.h=24;
    this.n=12;
    this.rand=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296-.5)*.36;
    this.vector=()=>Float64Array.from({length:this.h},this.rand);
    this.W=Array.from({length:this.n},this.vector);
  }
  encode(words) {
    const z=new Float64Array(this.h);
    for(const word of words) {
      const e=this.vocab.get(word);
      if(!e) return null;
      for(let j=0;j<this.h;j++) z[j]+=e[j];
    }
    return z;
  }
  decode(z) {
    return this.W.map(row=>{
      let value=0;
      for(let j=0;j<this.h;j++) value+=row[j]*z[j];
      return value;
    });
  }
  predict(words) {
    const z=this.encode(words);
    if(!z) return null;
    const scores=this.decode(z);
    return [0,4,8].map(start=>{
      const head=scores.slice(start,start+4);
      return head.indexOf(Math.max(...head));
    });
  }
  teach(words,labels) {
    for(const word of words) if(!this.vocab.has(word)) this.vocab.set(word,this.vector());
    const target=Array.from({length:this.n},(_,i)=>+(labels[Math.floor(i/4)]===i%4));
    const example={words:words.slice(),target};
    this.mem.push(example);
    // Match update budgets. With replay off, train on this lesson only.
    const batch=this.replay?this.mem:[example];
    for(let step=0;step<120*this.mem.length;step++){
      const sample=batch[step%batch.length];
      this.update(sample.words,sample.target);
    }
  }
  update(words,target){
    const z=this.encode(words), y=this.decode(z), dz=new Float64Array(this.h);
    const lr=.045;
    for(let i=0;i<this.n;i++) {
      const error=y[i]-target[i], row=this.W[i];
      for(let j=0;j<this.h;j++) {
        dz[j]+=error*row[j];
        row[j]-=lr*error*z[j];
      }
    }
    for(const word of words) {
      const v=this.vocab.get(word);
      for(let j=0;j<this.h;j++) v[j]-=lr*dz[j];
    }
  }
}
