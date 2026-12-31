const fs=require('fs'),path=require('path'),assert=require('assert');
const root=path.resolve(process.argv[2]||'web'),{encodeSound,recognize}=require(root+'/recognize.js');
const clips=require(root+'/model/clips.json'),filter=require(root+'/model/filter.json'),meta=require('./split.json');
const read=(file,T)=>{const b=fs.readFileSync(file);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)};
const sample=fs.existsSync('data/keys')?null:require('./sample-control.json');
const X=sample?sample.keys.flat():read('data/keys',Float64Array);
const stage=fs.existsSync(root+'/model/Z.bin');
const get=k=>read(root+'/model/'+k+'.bin',Float32Array);
const model=stage?{keys:[0,1,2,3].map(i=>get('keys'+i)),Z:get('Z'),B:get('B'),C:get('C')}:null;
const preds=sample?sample.beliefs.flat():stage?read('data/beliefs2.bin',Float64Array):null;
const {attention,checkClaim}=require(root+'/reason.js'),heads=require(root+'/model/verifier.json'),t=require(root+'/model/attention.json');
const truth=sample?sample.claim.flat():read('data/claim.bin',Float64Array),tr=sample?sample.transformer.flat():read('data/transformer.bin',Float64Array);
let aErr=0,cErr=0,changes=0;
let max=0,err=0,ok=0;
for(const [i,c] of clips.entries()){
 const buf=fs.readFileSync(root+'/model/'+i+'.wav'),offset=buf.indexOf('data')+8;
 const x=encodeSound(new Int16Array(buf.buffer,buf.byteOffset+offset,buf.readUInt32LE(offset-4)/2),filter);
 const start=sample?i*208:(meta.train+meta.validation+c.row)*208;
 max=Math.max(max,...x.map((v,k)=>Math.abs(v-X[start+k])));
 if(stage){
  const p=recognize(x,model),at=sample?i*10:(meta.validation+c.row)*10;
  const a=attention(x,t);
  for(let j=0;j<10;j++){
    const claim=checkClaim(p,j,heads);
    cErr=Math.max(cErr,Math.abs(claim.decision-truth[(sample?i:c.row)*10+j]));
    aErr=Math.max(aErr,Math.abs(a[j]-tr[at+j]));
    changes+=Number((claim.decision>.5)!==(truth[(sample?i:c.row)*10+j]>.5));
  }
  const ref=Array.from(preds.slice(at,at+10));
  err=Math.max(err,...ref.map((v,k)=>Math.abs(v-p.scores[k])));
  assert.equal(p.best,ref.indexOf(Math.max(...ref)));
  ok+=p.best===c.digit;
 }
}
console.log({aErr,cErr,changes,samples:clips.length,maxFeatureError:max,stage,maxScoreError:err,correct:ok});
assert(aErr<1e-4&&cErr<1e-4&&!changes&&max<1e-5&&err<1e-4);
