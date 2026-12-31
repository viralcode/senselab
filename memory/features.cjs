const fs=require('fs'),describe=require('./features.js')
const crypto=require('crypto')
const hash=g=>crypto.createHash('sha256').update(JSON.stringify(g)).digest('hex')
const block=new Set()
for(let id of ['dev','arc','arc2'])for(let t of Object.values(JSON.parse(fs.readFileSync('original/data/'+id+'.json')))){
 for(let g of [...t.queries,...t.train.map(p=>p.input)])block.add(hash(g))
}
require('readline').createInterface({input:process.stdin}).on('line',s=>{
 const [id,rows]=JSON.parse(s)
 const data=new Float32Array(rows.flatMap(describe))
 fs.writeFileSync('cache/'+id+'.bin',Buffer.from(data.buffer))
 fs.writeFileSync('cache/'+id+'.json',JSON.stringify(rows.map(x=>{const h=hash(x.input);return block.has(h)?null:h})))
})
