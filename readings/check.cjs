const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('index.html','utf8');
const pack=JSON.parse(html.match(/application\/json">(.+?)<\/script>/s)[1]);
const compute=vm.runInNewContext(html.match(/<script id="compute">(.+?)<\/script>/s)[1]+';infer');
for(const o of pack.items){
 const {rank,truth,...input}=o;
 const rows=compute(pack,input);
 assert.equal(rows.findIndex(x=>x.id===truth)+1,rank);
}
console.log('Reproduced',pack.items.length,'held-out answer ranks without the answer key in the scorer.');
