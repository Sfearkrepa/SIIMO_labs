const {solve,exact,n,cross,mutate,shuffle,generator,lengthOf,D}=require('./solver');
const assert=require('node:assert/strict'), fs=require('node:fs');
const opt=exact(), rand=generator(101), sorted=p=>p.slice().sort((a,b)=>a-b);
const ids=Array.from({length:n},(_,i)=>i);
assert(Math.abs(lengthOf(ids)-D.reduce((s,row,i)=>s+row[(i+1)%n],0))<1e-9);
const rows=['op,sel,N,pm,pc,seed,length,gap_percent,first_5pct,eval_5pct,optimal,route'];
const curves=['op,sel,N,pm,pc,generation,mean_f,max_f'];
console.log(opt);
for(const op of ['OX','CX','PMX']){
 for(let i=0;i<1000;i++){
   const p=cross(shuffle(rand),shuffle(rand),op,rand);
   assert.deepEqual(sorted(p),ids);
   mutate(p,rand);
   assert.deepEqual(sorted(p),ids);
 }
 const settings=[[80,.2,.9],[40,.2,.9],[160,.2,.9],[80,0,.9],[80,.05,.9],[80,.5,.9],[80,.2,.6],[80,.2,1]];
 if(op!=='OX') settings.splice(1);
 for(const [size,pm,pc] of settings) for(const sel of (size===80&&pm===.2&&pc===.9?['T','R']:['T'])){
   const key=[op,sel,size,pm,pc], avg=Array(151).fill(0), max=avg.slice();
   for(let seed=1;seed<=30;seed++){
     const h=solve({op,sel,size,pm,pc,seed});
     h.forEach(({mean,max:f,L},g)=>{
       assert(mean<=f+1e-9 && L>=opt-1e-9 && (!g||L<=h[g-1].L));
       avg[g]+=mean/30; max[g]+=f/30;
     });
     const {p,L}=h.at(-1), t=h.findIndex(x=>x.L<=opt*1.05);
     assert.deepEqual(sorted(p),ids);
     rows.push([...key,seed,L,100*(L/opt-1),t,t<0?-1:size+(size-1)*t,+ (Math.abs(L-opt)<1e-8),[...p,p[0]].map(x=>x+1).join('-')].join(','));
   }
   avg.forEach((v,g)=>curves.push([...key,g,v,max[g]].join(',')));
 }
}
fs.writeFileSync('runs.csv',rows.join('\n'));
fs.writeFileSync('curves.csv',curves.join('\n'));
console.log('OK',rows.length-1);
