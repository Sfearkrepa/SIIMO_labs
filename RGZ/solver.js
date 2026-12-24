'use strict';
const catalog=[["Новосибирск", 55.02259, 82.93175], ["Томск", 56.50049, 84.98216], ["Кемерово", 55.35417, 86.10435], ["Новокузнецк", 53.75752, 87.13599], ["Бийск", 52.53423, 85.19661], ["Барнаул", 53.36199, 83.72786], ["Рубцовск", 51.51473, 81.20613], ["Славгород", 52.99997, 78.64733], ["Камень-на-Оби", 53.78901, 81.33201], ["Куйбышев", 55.44783, 78.31907], ["Татарск", 55.2213, 75.98154], ["Омск", 54.99244, 73.36859], ["Юрга", 55.72306, 84.88611], ["Мариинск", 56.20978, 87.73165], ["Горно-Алтайск", 51.96056, 85.91892], ["Тогучин", 55.238, 84.40282], ["Ачинск", 56.26792, 90.50145], ["Красноярск", 56.03742, 92.93136], ["Бердск", 54.75352, 83.09624], ["Ленинск-Кузнецкий", 54.6567, 86.1737]];
let cities,n,D;
function distance([,lat,lon],[,a,b]){
  const rad=Math.PI/180;
  const h=Math.sin((lat-a)*rad/2)**2+
    Math.cos(lat*rad)*Math.cos(a*rad)*Math.sin((lon-b)*rad/2)**2;
  return 12742*Math.asin(Math.sqrt(Math.min(1,h)));
}
function setup(points){
  cities=points;
  n=points.length;
  D=cities.map(p=>cities.map(q=>distance(p,q)));
}
setup(catalog.slice(0,16));
function lengthOf(p){
  let sum = D[p[n-1]][p[0]];
  for(let i=1;i<n;i++) sum += D[p[i-1]][p[i]];
  return sum;
}
// Точный минимум для подмножеств городов 1..n-1, старт в городе 0.
function exact(){
  const full = (1<<(n-1))-1, memo = new Float64Array((full+1)*n);
  function visit(i,mask){
    if(!mask) return D[i][0];
    const key = mask*n+i;
    if(memo[key]) return memo[key];
    let best = Infinity;
    for(let bits=mask;bits;bits &= bits-1){
      const bit = bits & -bits, j = 32-Math.clz32(bit);
      best = Math.min(best,D[i][j]+visit(j,mask^bit));
    }
    return memo[key] = best;
  }
  return visit(0,full);
}
function generator(seed){
  return k=>{
    seed = (Math.imul(seed,1664525)+1013904223)>>>0;
    return Math.floor(seed/4294967296*k);
  };
}
function shuffle(rand){
  const p = Array.from({length:n},(_,i)=>i);
  for(let i=n-1;i>0;i--){
    const j=rand(i+1);
    [p[i],p[j]]=[p[j],p[i]];
  }
  return p;
}
function cuts(rand){
  const a=rand(n), b=(a+1+rand(n-1))%n;
  return [Math.min(a,b),Math.max(a,b)];
}
function cross(a,b,type,rand){
  const child = new Array(n);
  if(type==='CX'){
    let even=true;
    for(let i=0;i<n;i++){
      if(child[i]!==undefined) continue;
      let j=i;
      do {
        child[j]=even?a[j]:b[j];
        j=a.indexOf(b[j]);
      } while(j!==i);
      even=!even;
    }
    return child;
  }
  const [l,r]=cuts(rand);
  const pos=new Int16Array(n).fill(-1);
  for(let i=l;i<=r;i++){
    child[i]=a[i];
    pos[a[i]]=i;
  }
  if(type==='OX'){
    let k=r+1;
    for(let i=1;i<=n;i++){
      const v=b[(r+i)%n];
      if(pos[v]<0) child[k++%n]=v;
    }
  } else if(type==='PMX'){
    for(let i=0;i<n;i++){
      if(i>=l && i<=r) continue;
      let v=b[i];
      while(pos[v]>=0) v=b[pos[v]];
      child[i]=v;
    }
  } else throw Error(type);
  return child;
}
function mutate(p,rand){
  let [l,r]=cuts(rand);
  while(l<r){
    [p[l],p[r]]=[p[r],p[l]];
    l++; r--;
  }
}
function solve({op='OX',sel='T',size=80,pm=0.2,pc=0.9,seed=1,gens=150}={}){
  const rand=generator(seed);
  const score=p=>({p,f:10000/lengthOf(p)});
  let pop=Array.from({length:size},()=>score(shuffle(rand)));
  const history=[];
  function select(){
    if(sel==='R'){
      let ticket=rand(size*(size+1)/2);
      for(let i=0;i<size;i++) if((ticket-=size-i)<0) return pop[i].p;
    }
    return pop[Math.min(rand(size),rand(size),rand(size))].p;
  }
  for(let g=0;g<=gens;g++){
    pop.sort((a,b)=>b.f-a.f);
    const {p,f}=pop[0];
    history.push({g,p,max:f,mean:pop.reduce((s,x)=>s+x.f,0)/size,L:10000/f});
    if(g===gens) break;
    const next=[pop[0]];
    while(next.length<size){
      const a=select(), b=select();
      const c=rand(10000)<pc*10000?cross(a,b,op,rand):a.slice();
      if(rand(10000)<pm*10000) mutate(c,rand);
      next.push(score(c));
    }
    pop=next;
  }
  return history;
}
if(typeof module!=='undefined') module.exports={catalog,distance,solve,exact,cities,n,cross,mutate,shuffle,generator,lengthOf,D};
