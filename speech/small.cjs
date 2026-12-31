const Net=require('./network.js'),fs=require('fs');
const {train:n,validation:v,test:t}=require('./split.json');
const read=(path,T)=>{const b=fs.readFileSync('data/'+path);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)};
const raw=read('keys',Float64Array),tg=read('targets',Float64Array),y=read('y',Uint8Array);
const keys=Array.from({length:n+v+t},(_,id)=>raw.subarray(208*id,208*(id+1)));
const size=60;
console.log('Unique targets',new Set(y.subarray(0,size)).size);
const net=new Net(keys,true);
for(let pass=1;pass<=2;pass++){
 for(let i=0;i<size;i++)net.teach(i,Array.from(tg.subarray(10*i,10*i+10)));
 const p=new Float64Array((v+(pass===2?t:0))*10);
 let right=0;
 for(let i=n;i<n+p.length/10;i++){
  const pred=net.predict(keys[i]);p.set(pred,(i-n)*10);
  right+=pred.indexOf(Math.max(...pred))===y[i];
  if(i===n+v-1){console.log(pass,'validation',right,v);right=0}
 }
 if(pass===2)console.log(pass,'test',right,t);
 fs.writeFileSync('data/small'+pass+'.bin',p);
}
