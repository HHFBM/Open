// Bounds for the last observation allowed to influence the choice of a revision time for BF03, extending check_fixedtime.cjs.
// Run node check_deadline.cjs. All stopping rights retained.
// Only integer signs constitute certificates. A nonnegative upper surplus is inconclusive.
"use strict";
function commitmentProfile(price,up,L){
  const H=54,S=10n**15n,err=10000n;
  // For t=(n-d)/(n+d) in [0,1/3], use 18 terms of log(n/d)=2 atanh(t).
  // Tail <= 2*(1/3)^37/(37*(1-1/9)) < 1/S. Fixed-point t loses
  // <1 unit, t^2 <3; each next power loses <=4 additional units.
  // Total abs error per series <=2 sum_{j=0..17}(2+4j)+1=1297 units.
  // At most three extra log(2) additions. Use err=10000 units.
  function series(n,d){
    const t=S*(n-d)/(n+d),b=t*t/S;
    let r=0n,a=t;
    for(let j=0n;j<18n;j++){r+=a/(2n*j+1n);a=a*b/S;}
    return 2n*r;
  }
  const log2=series(2n,1n);
  function logRatio(n,d){
    if(n<d)return -logRatio(d,n);
    if(n>9n*d)throw Error("likelihood ratio outside BF-03");
    let y=0n;
    while(n>=2n*d){y+=log2;d*=2n;}
    return y+series(n,d);
  }
  const log9=logRatio(9n,1n),denom=30n*20n**BigInt(H);
  const powers=[1n,10n,19n,20n].map(z=>Array.from({length:H+1},(_,i)=>z**BigInt(i)));
  const ids=new Map(),nodes=[],start=[];
  for(let h=0;h<=H;h++){
    start.push(nodes.length);
    for(let a=0;a<=h;a++)for(let b=0;b<=h-a;b++)for(let c=0;c<=h-a-b;c++){
      const d=h-a-b-c,key=64**3*a+64**2*b+64*c+d;
      let A=0n,B=0n;
      for(const [x,y] of [[0,2],[1,0],[2,1]]){
        A+=powers[x][a]*powers[2-x][b]*powers[y][c]*powers[2-y][d];
        B+=powers[y][a]*powers[2-y][b]*powers[x][c]*powers[2-x][d];
      }
      const scale=powers[3][H-h],P=(9n*A+B)*scale,Q=(A+9n*B)*scale;
      const z=logRatio(P,Q),lo=P*(z-err),hi=P*(z+err);
      const reveal=(9n*A-B)*scale*log9+P*err;
      ids.set(key,nodes.length);
      nodes.push({key,P,Q,lo,hi,reveal});
    }
  }
  start.push(nodes.length);
  for(let i=0;i<start[H];i++){
    const n=nodes[i];
    [n.t,n.tf,n.r,n.rf]=[64**3,64**2,64,1].map(j=>ids.get(n.key+j));
    for(const w of ["P","Q"]){
      if(nodes[n.t][w]+nodes[n.tf][w]!==n[w]||nodes[n.r][w]+nodes[n.rf][w]!==n[w])
        throw Error("invalid ordered history mass");
    }
  }
  ids.clear();
  const output=[];
  const cap=10, scores=new Array(start[cap+1]).fill(null);
  function evaluate(rateUnits,upper,jList,L){
    const gamma=BigInt(rateUnits)*S/100000n;
    const fee=nodes.map(n=>n.P*gamma);
    const val=nodes.map(n=>upper?n.reveal:n.lo);
    function sweep(h,action){
      for(let i=start[h];i<start[h+1];i++){
        const n=nodes[i];
        let take;
        if(action==="T")take=val[n.t]+val[n.tf];
        if(action==="R")take=val[n.r]+val[n.rf];
        if(action==="*"){
          const x=val[n.t]+val[n.tf],y=val[n.r]+val[n.rf];
          take=x>y?x:y;
        }
        take-=fee[i];
        const stop=upper?n.hi:n.lo;
        val[i]=h!==0&&stop>take?stop:take;
      }
    }
    // After j+L observations: grant free action selection for an upper
    // bound, or impose a fixed alternation for a feasible lower bound.
    for(let h=H-1;h>=0;h--)sweep(h,upper?"*":h%2?"R":"T");
    const tail=val.slice(0,start[Math.max(...jList)+L+1]);
    function allWords(begin,end,callback){
      let count=0;
      function walk(h,word){
        if(h<begin){callback(word);count++;return;}
        for(const a of ["T","R"]){
          sweep(h,a);
          walk(h-1,a+word);
        }
      }
      walk(end-1,"");
      if(count!==2**(end-begin))throw Error("incomplete enumeration");
      return count;
    }
    for(const j of jList){
      if(j+L>H)throw Error("horizon");
      for(let i=start[j+L];i<start[j+L+1];i++)val[i]=tail[i];
      // For the suffix, each observed history at j can choose a DIFFERENT
      // L-letter word, but the word is fixed across its own future histories.
      const first=start[j],size=start[j+1]-first;
      const choice=Array(size).fill(null);
      const suffixes=allWords(j,j+L,()=>{
        for(let k=0;k<size;k++){
          const v=val[first+k];
          if(choice[k]===null||v>choice[k])choice[k]=v;
        }
      });
      for(let k=0;k<size;k++)val[first+k]=choice[k];
      for (let k=start[j];k<start[j+1];k++)scores[k]=val[k];
    }
    // In an upper relaxation omit all constraints at cap. In a feasible
    // lower tree commit there and subsequently follow the chosen fixed word.
    if(upper)for(let i=start[cap];i<start[cap+1];i++)scores[i]=tail[i];
    const best=Array(cap+1).fill(null),witness=Array(cap+1);
    for(let m=0;m<2**cap;m++){
      const w=m.toString(2).padStart(cap,"0").replace(/0/g,"T").replace(/1/g,"R");
      const lock=scores.slice();
      // With w held fixed, every date j gives values at all d<=j.
      // Date j and date j' must not mix while backing up their values.
      for(let j=1;j<=cap;j++){
        for(let i=start[j];i<start[j+1];i++)val[i]=scores[i];
        for(let d=j-1;d>=0;d--){
          sweep(d,w[d]);
          for(let i=start[d];i<start[d+1];i++)if(val[i]>lock[i])lock[i]=val[i];
        }
      }
      for(let d=0;d<=cap;d++){
        // Lock a future time now using the present history. It is still
        // legal to stop before the date. Earlier revisions remain possible.
        for(let i=start[d];i<start[d+1];i++)val[i]=lock[i];
        for(let k=d-1;k>=0;k--){
          sweep(k,w[k]);
          for(let i=start[k];i<start[k+1];i++)if(scores[i]>val[i])val[i]=scores[i];
        }
        if(best[d]===null||val[0]>best[d]){best[d]=val[0];witness[d]=w;}
      }
    }
    for(let d=0;d<=cap;d++){
      if(d>0 && best[d]<best[d-1])throw Error("nonmonotone");
      const z=best[d];output.push({d,price:rateUnits/100000,upper,passed:upper?z<0n:z>0n,
        word:witness[d],surplus:Number(z)/Number(denom*S)});
    }
  }
  evaluate(price,up,Array.from({length:cap+1},(_,i)=>i),L);
  return output;
}
// The tested interval was selected during exploratory mathematical analysis.
const upper=commitmentProfile(13194,true,16);
const lower=commitmentProfile(13197,false,16);
if(!upper[4].passed || !lower[5].passed)throw Error("separation not certified");
console.log(JSON.stringify({H:54,K:10,L:16,certifiedDeadline:5,upper,lower},null,2));
