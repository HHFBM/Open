"use strict";
// Rate versus revision budgets and paid synchronous batches.
// Does not generate outcomes. Run with node check_frontier.cjs.
function frontier(H,mid=10) {
  const scale=10n**32n,ERR=164n, D=30n*20n**BigInt(H);
  const must=(ok,msg)=>{if(!ok) throw new Error(msg)};
  must(H<=14&&H>=3,"horizon");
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
  const nodes=new Map(),order=[];
  function get(a,b,c,d){
    const id=[a,b,c,d].join("/");
    if(nodes.has(id)) return nodes.get(id);
    const h=a+b+c+d;
    const m=BigInt(mid);
    const path=(x,y)=>x**BigInt(a)*(20n-x)**BigInt(b)*y**BigInt(c)*(20n-y)**BigInt(d);
    const A=path(1n,19n)+path(m,1n)+path(19n,m);
    const B=path(19n,1n)+path(1n,m)+path(m,19n);
    const p=(9n*A+B)*20n**BigInt(H-h),q=(A+9n*B)*20n**BigInt(H-h);
    const n={p,q,h,id,lo:p*logLower(p,q)};
    nodes.set(id,n);
    if(h<H){
      n.next=[[get(a,b+1,c,d),get(a+1,b,c,d)],[get(a,b,c,d+1),get(a,b,c+1,d)]];
      for(const [x,y] of n.next)must(x.p+y.p===p&&x.q+y.q===q,"mass");
    }
    order.push(n);
    return n;
  }
  const root=get(0,0,0,0);
  // Fixed-point leaf values give a lower surrogate for every tree.
  // The root loss is at most ERR/scale per trial, since N >= 1.
  const plus=(l,r,p)=>[l[0]+r[0],l[1]+r[1]+p];
  const better=(x,y,price)=>!x?y:!y?x:
    (x[0]-y[0])*price[1]>=(x[1]-y[1])*price[0]?x:y;
  const val=z=>Number(z[0])/Number(z[1]*scale);
  const maximize=(oracle)=>{
    let price=[0n,1n];
    for(let i=0;i<32;i++){
      const t=oracle(price);
      const s=t[0]*price[1]-t[1]*price[0];
      must(t[1]>=D&&t[1]<=D*BigInt(H)&&s>=0n,"invalid cost or update");
      if(!s)return t;
      price=t;
    }
    throw Error("iteration bound");
  };
  const free=price=>{
    for(const n of order){
      let z=n.h?[n.lo,0n]:null;
      if(n.next)for(const [l,r] of n.next)z=better(z,plus(l.best,r.best,n.p),price);
      n.best=z;
    }
    return root.best;
  };
  const revisions=(b,price)=>{
    for(const n of order){
      let z=n.h?[n.lo,0n]:null;
      n.a=[];
      for(let j=0;j<=b;j++){
        const base=z,arr=[],half=(1<<(H-n.h))>>1;
        if(!n.next){n.a.push([z]);continue}
        for(const [l,r] of n.next)for(let w=0;w<half;w++){
          const v=better(base,plus(l.a[j][w],r.a[j][w],n.p),price);
          arr.push(v);z=better(z,v,price);
        }
        n.a.push(arr);
      }
      n.opt=z;
    }
    return root.opt;
  };
  // A batch requests i copies of T and j of R before seeing responses.
  // The counts of outcomes are sufficient. No cancellation credit.
  const bin=[[1n]];
  for(let i=1;i<=H;i++)bin.push(Array.from({length:i+1},(_,j)=>
     (bin[i-1][j]||0n)+(bin[i-1][j-1]||0n)));
  for(const n of order){
    const [a,b,c,d]=n.id.split("/").map(Number);
    n.by=[[]];
    for(let m=1;m<=H-n.h;m++){
      const actions=[];
      for(let i=0;i<=m;i++){
        const j=m-i, kids=[];let pp=0n,qq=0n;
        for(let x=0;x<=i;x++)for(let y=0;y<=j;y++){
          const k=get(a+x,b+i-x,c+y,d+j-y),mult=bin[i][x]*bin[j][y];
          pp+=mult*k.p;qq+=mult*k.q;kids.push([k,mult]);
        }
        must(pp===n.p&&qq===n.q,"batch mass");
        actions.push({kids,fee:BigInt(m)*n.p});
      }
      n.by.push(actions);
    }
    n.end=n.h?[n.lo,0n]:null;
  }
  function go(n,m,price,best,b){
    for(const {kids,fee} of n.by[m]){
      let t=0n,u=fee;
      for(const [k,w] of kids){
        const v=b===null?k.cal:k.round[b];
        t+=w*v[0];u+=w*v[1];
      }
      best=better(best,[t,u],price);
    }
    return best;
  }
  function batch(B,price){
    for(const n of order){
      n.round=[n.end];
      for(let b=1;b<=B;b++){
        let v=n.end;
        if(b>=H-n.h){
          if(n.next)for(const [l,r] of n.next)v=better(v,plus(l.round[b-1],r.round[b-1],n.p),price);
        }else for(let m=1;m<=H-n.h;m++)v=go(n,m,price,v,b-1);
        n.round.push(v);
      }
    }
    return root.round[B];
  }
  // A subset of trial counts is fixed before the instance. At a date
  // either stop or optimize any arm allocation for the next interval.
  // All compositions of lengths <= H are competitors. Enumerate backwards.
  const layers=Array.from({length:H+1},(_,d)=>order.filter(n=>n.h===d));
  function calendar(B,price){
    let best=null;
    const branch=(d,b)=>{
      if(b===0){best=better(best,go(root,d,price,null,null),price);return}
      for(let j=b;j<d;j++){
        for(const n of layers[j])n.cal=go(n,d-j,price,n.end,null);
        branch(j,b-1);
      }
    };
    for(let d=B;d<=H;d++){
      for(const n of layers[d])n.cal=n.end;
      branch(d,B-1);
    }
    return best;
  }
  const target=maximize(free);
  const losses=[1,10,20,50]; // parts per thousand of full rate
  function cmp(x,y){return x[0]*y[1]-y[0]*x[1]}
  function rate(x) {
    must(cmp(x,target)<=0n,"exceeds free");
    const lo=x[0]*target[1],ref=target[0]*x[1];
    const flags=losses.map(z=>{
      const d=1000n*lo-BigInt(1000-z)*ref;
      const margin=1000n*ERR*target[1]*x[1];
      must(d>margin||d< -margin,"tolerance unresolved");
      return d>0n;
    });
    return {rate:val(x),loss:Number(ref-lo)/Number(ref),flags};
  }
  function summarize(rows,offset){
    const budgets=losses.map((z,j)=>{
      const k=rows.findIndex(v=>v.flags[j]);
      must(k!==-1,"budget impossible");return k+offset;
    });
    return {budgets,curve:rows.map(({rate,loss})=>[rate,loss])};
  }
  // Exact ties for the original real logarithms are checked separately
  // in check_compile.cjs. This file certifies only positive tolerances.
  let a=[],c=[],rev=[],fixed=null,priorA=null,priorC=null,priorR=null;
  for(let j=0;j<H;j++){
    const r=maximize(p=>revisions(j,p));
    must(!priorR||cmp(r,priorR)>=0n,"revision monotonicity");
    if(j===0)fixed=r;
    rev.push(rate(r));priorR=r;
    if(!cmp(r,target))break;
  }
  for(let b=1;b<=H;b++){
    const x=maximize(p=>batch(b,p)),y=maximize(p=>calendar(b,p));
    must(cmp(y,x)<=0n,"calendar versus adaptive");
    if(b===1||b===H)must(!cmp(x,y),"endpoints");
    if(b===H)must(!cmp(x,target),"full");
    if(b===1)must(cmp(fixed,x)>=0n,"single batch versus fixed word");
    must(!priorA||cmp(x,priorA)>=0n,"batch monotonicity");
    must(!priorC||cmp(y,priorC)>=0n,"calendar monotonicity");
    priorA=x;priorC=y;
    a.push(rate(x));c.push(rate(y));
  }
  return {mid,H,full:val(target),revisions:summarize(rev,0),
          adaptive:summarize(a,1),calendar:summarize(c,1)};
}
function checks(){
  const rows=[];
  for(const m of [8,10,12])for(let h=3;h<=10;h++)rows.push(frontier(h,m));
  for(let h=3;h<=10;h++){
    const [x,y,z]=rows.filter(n=>n.H===h);
    for(const key of ["revisions","adaptive","calendar"]){
      const a=x[key],b=z[key];
      mustEqual(a.budgets,b.budgets);
      for(let i=0;i<Math.max(a.curve.length,b.curve.length);i++){
        if(Math.abs((a.curve[i]||[x.full])[0]-(b.curve[i]||[z.full])[0])>1e-14)
          throw Error("reflection");
      }
    }
    if(h===8)mustEqual(y.revisions.budgets,[2,2,1,1]);
  }
  return {tolerance:[0.001,0.01,0.02,0.05],rows};
}
function mustEqual(x,y){
  if(JSON.stringify(x)!==JSON.stringify(y))throw Error("budget mismatch");
}
if(typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(checks(),null,2));
