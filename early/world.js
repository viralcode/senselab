// This teacher generates synthetic lessons and grades predictions.
// Only the displayed lessons are ever passed to Learner.teach.
const colors=['blue','red','green','gold'], shapes=['circle','triangle','square','star'];
const names=[['kiv','dax','lum','pez'],['mip','tov','fen','ruk'],['sol','bin','tor','vek']];
const words=q=>q.map((v,i)=>names[i][v]);
const phrase=q=>words(q).join(' ');
const same=(a,b)=>!!a&&a.every((v,i)=>b[i]===v);
const world=Array.from({length:64},(_,i)=>[i%4,(i>>2)%4,i>>4]);
const lessons=[[0,0,0],[1,1,0],[1,0,0],[0,0,1],[2,1,0],[1,2,1],[2,0,2],[3,2,2],[2,3,1],[1,3,3]];
function train(model,q) {
  const [a,b,c]=words(q);
  model.teach([b,c,a],q);
}
function score(model,history) {
  const known=world.filter(q=>words(q).every(w=>model.vocab.has(w)));
  const unseen=known.filter(q=>!history.some(r=>same(q,r)));
  const hits=items=>items.filter(q=>same(model.predict(words(q)),q)).length;
  return {learned:hits(history),seen:history.length,correct:hits(unseen),newCount:unseen.length};
}
