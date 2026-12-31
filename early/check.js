for(let replay of [true,false]){
 let passes=0;
 for(let seed=1;seed<=100;seed++){
 let m=new Learner(replay,seed),h=[];
 for(let q of lessons){
   train(m,q); h.push(q);
   if(seed===42) console.log(replay,h.length,score(m,h),m.predict(['kiv','tov','sol']));
 }
 let s=score(m,h); if(s.correct===54&&s.learned===10)passes++;
 }
 console.log(passes);
}
