"use strict";
// Restricted plans and myopic revision rules on the matched joint family.
// This is exact finite-tree arithmetic; no trajectories are sampled.
const {joint}=require("./check_joint.cjs");
const assert=require("node:assert/strict");
const tags=["open","one","greedy","look2","look3","disagree"];
function audit({H,upper,lower,order,root,plus,better,maximize,free,stopReport}){
  const out={upper,lower},f=maximize(free);
  out.free=stopReport(f);
  // The full-information optimizer's next arm is a deterministic clock.
  // A recommendation to stop or a tie does not require rewriting the plan.
  for(const n of order){
    if(!n.next)continue;
    const ab=n.next.map(([l,r])=>plus(l.best,r.best,n.p));
    const margin=(ab[0][0]-ab[1][0])*f[1]-(ab[0][1]-ab[1][1])*f[0];
    n.disagree=n.best.length===4&&margin!==0n?Number(margin<0n):-1;
  }
  // A look-ahead score uses a forced d-step experiment with no stopping
  // and with adaptive continuation. The triggering state uses no future data.
  for(const n of order)n.val=n.lo;
  for(let j=0;j<3;j++){
    for(const n of order){
      if(!n.next){n.tmp=n.val;continue}
      const [a,b]=n.next.map(([l,r])=>l.val+r.val), tol=328n*n.p;
      n[tags[2+j]]=a>b+tol?0:b>a+tol?1:-1;
      n.tmp=a>b?a:b;
    }
    for(const n of order)n.val=n.tmp;
  }
  for(const k of [...new Set([1,2,H-1])]){
    // A plan may change arms at most k times within each committed word.
    // A revision resets this limit, irrespective of how many switches were used.
    const words=[[{a:-1,count:0,bits:""}]];
    for(let i=1;i<=H;i++){
      let layer=[];
      for(let a=0;a<2;a++)for(const [tail,w] of words[i-1].entries()){
        const count=w.count+Number(w.a>=0&&w.a!==a);
        if(count<=k)layer.push({a,count,tail,bits:String(a)+w.bits});
      }
      words.push(layer);
    }
    const name=k===H-1?"all":"k"+k;
    const res=out[name]={size:words[H].length};
    for(const tag of tags){
      const changed=tag!=="open";
      const best=maximize(price=>{
        for(const n of order){
          let post=n.h?[n.lo,0n,n]:null;
          if(!n.next){n.post=n.pre=[post];continue}
          const plans=words[H-n.h],stop=post;
          n.post=[];n.pre=[];
          for(const {a,tail} of plans){
            const [l,r]=n.next[a];
            const z=better(stop,plus(l.post[tail],r.post[tail],n.p),price);
            n.post.push(z);post=better(post,z,price);
          }
          if(!n.h&&tag==="open")return post;
          if(!changed)continue;
          for(const {a,tail} of plans){
            const [l,r]=n.next[a];
            const update=n.h&&n[tag]===1-a;
            let z=update?post:better(stop,plus(l.pre[tail],r.pre[tail],n.p),price);
            if(n.h&&tag==="one")z=better(z,post,price);
            n.pre.push(z);
          }
        }
        return root.pre.reduce((x,y)=>better(x,y,price));
      });
      res[tag]=stopReport(best);
    }
    for(const tag of tags){
      assert(BigInt(res[tag].certHi)<=BigInt(res.one.certHi));
      assert(BigInt(res.one.certHi)<=BigInt(out.free.certHi));
    }
  }
  return out;
}
const poolBound=(pool,get,universal=true)=>{
  const argL=pool.reduce((a,b)=>BigInt(get(a).certLo)>BigInt(get(b).certLo)?a:b);
  const argU=pool.reduce((a,b)=>BigInt(get(a).certHi)<BigInt(get(b).certHi)?a:b);
  const lo=get(argL).certLo,hi=get(argU).certHi;
  if(universal)assert(BigInt(lo)<=BigInt(hi));
  return {lo32:lo,at:[argL.upper,argL.lower],...(universal?{hi32:hi,upperAt:[argU.upper,argU.lower]}:{})};
};
function compare(){
  let out=[];
  for(let H=3;H<=10;H++){
    const pool=[];
    for(let x of [-1,0,1])for(let y of [-1,0,1])pool.push(joint(H,x,y,audit));
    const row={H,free:poolBound(pool,t=>t.free)};
    for(const k of ["k1","k2","all"]){
      if(!(k in pool[0]))continue;
      row[k]={size:pool[0][k].size};
      for(const tag of tags){
        // The trigger itself depends on the selected pair. Its best
        // feasible rate is only a lower bound, never a minimax upper bound.
        const v=poolBound(pool,t=>t[k][tag],tag==="open"||tag==="one");
        assert(BigInt(v.lo32)>0n&&BigInt(v.lo32)<=BigInt(row.free.hi32));
        row[k][tag]=v;
      }
    }
    for(const k of ["k1","k2","all"])if(k in row){
      for(const tag of tags){
        const v=row[k][tag],up=BigInt(row.all.one.hi32);
        assert(BigInt(v.lo32)<=up);
        v.maxSavingVsOne=Number(up-BigInt(v.lo32))/Number(up);
      }
    }
    out.push(row);
  }
  return out;
}
if(require.main===module)console.log(JSON.stringify(compare(),null,2));
