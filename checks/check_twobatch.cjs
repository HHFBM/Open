"use strict";
// Unlimited total calls and one or two synchronous batches.
// Does not generate outcomes. Run with node check_twobatch.cjs.
function twoBatches() {
  const K=19,H=2*K;
  const scale=10n**32n,ERR=164n, D=30n*20n**BigInt(H);
  const must=(ok,msg)=>{if(!ok) throw new Error(msg)};

  function series(n,d){
    const a=n-d,b=n+d;
    let u=a,v=b,s=0n;
    for(let k=1n;k<81n;k+=2n){
      s+=2n*scale*u/(k*v);u*=a*a;v*=b*b;
    }
    return s;
  }
  must(18n*scale<8n*81n*3n**81n,"Taylor tail");
  const log2=series(2n,1n);
  function logLower(n,d){
    if(n===d)return 0n;
    if(n<d)return -logLower(d,n)-ERR;
    let s=0n;
    must(n<=9n*d,"ratio bound");
    while(n>=2n*d){s+=log2;d*=2n;}
    return s+series(n,d);
  }
  // The initial residual information is 0.8 log(9) < 1.8.
  // Conditional residual information is below 2.1 after any history:
  // log(80/log(81))-1+log(81)/80 < log(20)-1+5/80 < 2.1.
  // 4 < log(81) < 5, and exp(3)>20 by the partial sum through order 8.
  must(2n*logLower(9n,1n)>4n*scale&&2n*(logLower(9n,1n)+ERR)<5n*scale,"ln81");
  must(4n*(logLower(9n,1n)+ERR)<9n*scale,"ln9");
  let t=1n,e=1n;
  for(let j=1n;j<=8n;j++){t*=3n;e=e*j+t}
  must(e>20n*40320n,"exp3");
  // A candidate price >=0.09 for one batch or >=0.11 for two
  // batches therefore needs at most 19 calls in any single batch.
  const levels=Array.from({length:H+1},()=>[]), dictionary=new Map();
  const power=x=>Array.from({length:H+1},(_,i)=>x**BigInt(i));
  const p19=power(19n),p10=power(10n),p20=power(20n);
  const id=(a,b,c,d)=>((a*64+b)*64+c)*64+d;
  for(let h=H;h>=0;h--)for(let a=0;a<=h;a++)for(let b=0;b<=h-a;b++)for(let c=0;c<=h-a-b;c++){
    const d=h-a-b-c;
    const A=p19[b+c]+p10[a+b]*p19[d]+p19[a]*p10[c+d];
    const B=p19[a+d]+p19[b]*p10[c+d]+p10[a+b]*p19[c];
    const p=(9n*A+B)*p20[H-h],q=(A+9n*B)*p20[H-h];
    const n={p,end:p*logLower(p,q)};
    if(h<H){
      n.t=dictionary.get(id(a+1,b,c,d));n.f=dictionary.get(id(a,b+1,c,d));
      n.r=dictionary.get(id(a,b,c+1,d));n.s=dictionary.get(id(a,b,c,d+1));
      must(n.t.p+n.f.p===p&&n.r.p+n.s.p===p,"masses");
    }
    dictionary.set(id(a,b,c,d),n);levels[h].push(n);
  }
  const root=levels[0][0];must(root.p===D,"root mass");
  const flat=levels.flat(),lengths=levels.map(x=>x.length);
  for(let i=1;i<=H;i++)lengths[i]+=lengths[i-1];
  // Compute the unnormalized terminal reward after i preassigned T and
  // j preassigned R trials. Reuse outcome sums across fixed batch sizes.
  for(const n of flat){n.v=n.end;n.options=[n.end]}
  for(let j=0;j<=K;j++){
    if(j)for(let f=0;f<lengths[H-j];f++){
      const n=flat[f];n.v=n.r.v+n.s.v;
    }
    for(let f=0;f<lengths[H-j];f++)flat[f].w=flat[f].v;
    for(let i=0;i<=K-j;i++){
      if(i)for(let f=0;f<lengths[H-i-j];f++){
        const n=flat[f];n.w=n.t.w+n.f.w;
      }
      for(let f=0;f<lengths[K];f++){
        const n=flat[f],m=i+j;
        if(n.options[m]===undefined||n.options[m]<n.w)n.options[m]=n.w;
      }
    }
  }
  const choose=[[1n]];
  for(let i=1;i<=K;i++)choose.push(Array.from({length:i+1},(_,j)=>
    (choose[i-1][j]||0n)+(choose[i-1][j-1]||0n)));
  const first=[];
  for(let m=1;m<=K;m++)for(let i=0;i<=m;i++){
    const list=[];
    for(let a=0;a<=i;a++)for(let c=0;c<=m-i;c++){
      list.push([dictionary.get(id(a,i-a,c,m-i-c)),choose[i][a]*choose[m-i][c]]);
    }
    first.push([i,m-i,list]);
  }
  function solve(b){
    let x=(b===1?9n:11n)*(scale/100n),y=1n;
    let size,rounds=0;
    for(;;){
      must(++rounds<20,"ratio convergence");
      for(let f=1;f<lengths[K];f++){
        const n=flat[f];let m=0;
        if(b===2)for(let j=1;j<=K;j++)
          if((n.options[j]-n.options[m])*y>BigInt(j-m)*x*n.p)m=j;
        n.score=n.options[m];n.cost=n.p*BigInt(m);
      }
      let best=null;
      for(const [i,j,list] of first){
        let v=0n,w=BigInt(i+j)*D;
        for(const [n,l] of list){v+=n.score*l;w+=n.cost*l}
        const s=v*y-w*x;
        if(best===null||s>best.s)best={s,v,w,i,j};
      }
      must(best.s>=0n,"initial lower bound");
      x=best.v;y=best.w;size=[best.i,best.j];
      if(!best.s)break;
    }
    const den=scale*y;
    const lo=x*1000000000000n/den;
    must((x+ERR*y)*1000000000000n<(lo+1n)*den,"rounded interval");
    return {b,first:size,rounds,rateTimes1e12Floor:Number(lo),rate:Number(x)/Number(den)};
  }
  return [solve(1),solve(2)];
}
if(typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(twoBatches(),null,2));
