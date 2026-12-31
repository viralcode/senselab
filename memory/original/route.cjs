// Across-task learning. Each development puzzle is one experience for the
// router. Its target compares the two solvers' errors on demonstration tasks'
// reserved queries. No evaluation answers are loaded.
const fs=require('fs'),Net=require('./growing.js')
const load=s=>JSON.parse(fs.readFileSync('data/'+s+'.json','utf8'))
const dev=load('dev'),labels=load('dev-targets'),dn=load('dev-nets'),dt=load('dev-trees')
function phi(task,model,tree){
 const {features,fit,coverage,memories}=model.details.neural;
 const all=task.train;
 const sizes=all.map(t=>t.input.length*t.input[0].length)
 const a=model.pred.neural.flat(2),b=tree.pred.relations.flat(2)
 const aa=task.queries.flat(1).flat()
 const mean=arr=>arr.reduce((p,v)=>p+v,0)/arr.length
 const freq=(a,b)=>mean(a.map((z,i)=>Number(b[i]===z)))
 const names=features.join(' ')
 const agree=freq(a,b),full=Number(coverage===1),exact=Number(fit===1)
 const vec=[1,full*2,(1-full)*2,exact,1-exact,fit,coverage,1-coverage,memories/96,features.length/7,agree,freq(a,aa),freq(b,aa),
   Math.min(all.length,6)/6,Math.log(1+mean(sizes))/7,new Set(aa).size/10,
   ...['adj','near','color','size','ray','border','odd','occupied','horizontal','vertical','tile','freq','sees','bridge'].map(t=>+names.includes(t)*.45)]
 const norm=Math.hypot(...vec)
 return vec.map(x=>x/norm)
}
function score(grids,truth){
 if(JSON.stringify(grids)===JSON.stringify(truth))return 1
 let correct=0,n=0
 for(const [j,g] of truth.entries())for(const [i,row] of g.entries())for(const [k,y] of row.entries()){n++;correct+=(grids[j][i]?.[k]===y)}
 return .5*correct/n
}
const keys=[],target=[],tasks=[]
const forbidden=new Set(load('excluded-dev'))
for(const k of Object.keys(dev)){
 if(forbidden.has(k)||!dt[k].pred.relations)continue
 const delta=score(dn[k].pred.neural,labels[k])-score(dt[k].pred.relations,labels[k])
 if(!delta)continue
 keys.push(phi(dev[k],dn[k],dt[k]))
 const p=Math.max(.03,Math.min(.97,.5+delta*.85))
 target.push([p,1-p]);tasks.push(k)
}
const router=new Net(keys);router.addLabel('neural');router.addLabel('relations')
for(let pass=0;pass<2;pass++){
 for(let j=0;j<keys.length;j++){let i=pass?keys.length-1-j:j;router.teach(i,target[i])}
}
console.log('Cross-task training experiences',keys.length)
for(const split of process.argv.slice(2)){
 const q=load(split),nn=load(split+'-nets'),t=load(split+'-trees'),result={}
 for(const k of Object.keys(q)){
  if(!t[k].pred.relations)continue
  const x=phi(q[k],nn[k],t[k])
  const links=router.links(x),p=router.pooled(links,x)
  if(!p.every(Number.isFinite))throw Error('invalid router')
  result[k]={networkScore:p[0],examples:links.map(e=>tasks[e.node.id])}
 }
 fs.writeFileSync('data/'+split+'-router.json',JSON.stringify(result))
}
