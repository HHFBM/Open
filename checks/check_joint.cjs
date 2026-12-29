"use strict";
// Composite 3x3 family with identical distributions for every one-arm run and every two-call experiment.
// Does not generate outcomes. Run with node check_joint.cjs.
function joint(H,upper,lower,audit=null) {
  const scale=10n**32n,ERR=328n, D=3600n*20n**BigInt(H);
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
    must(n<=128n*d,"ratio bound");
    while(n>=2n*d){s+=log2;d*=2n;}
    return s+series(n,d);
  }
  const X=[1n,10n,19n],d=[1,-2,1],s=[1,0,-1];
  // Parameters: 10t and the perturbations in units of 1/720.
  const high=[[9,1],[9,-1],[10,1],[10,-1]],low=[[1,1],[1,-1],[0,1],[0,-1]];
  function grid(t,b,a=0){
    const out=[];
    const cy=(i,j)=>Number((j+1)%3===i);
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      const m=40+108*(t*cy(i,j)+(10-t)*cy(j,i))+5*(a*(d[i]*s[j]+s[i]*d[j])+b*d[i]*d[j]);
      out.push(BigInt(m));must(m>0,"support");
    }
    must(out.reduce((x,y)=>x+y)===3600n,"total");
    return out;
  }
  for(const [t,b] of [...high,...low]){
    const g=grid(t,b,1),mirror=grid(t,b,-1),rev=grid(10-t,b,1);
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      must(g[3*i+j]===mirror[3*(2-j)+2-i],"swap and complement");
      must(g[3*i+j]===rev[3*j+i],"reverse direction");
    }
    must((t>=9&&g[2]>=1007n)||(t<=1&&g[2]<=153n),"prevalence");
  }
  const corners=[...high,...low].flatMap(z=>[-1,1].map(a=>grid(...z,a)));
  const linear=g=>g.reduce((z,w,i)=>z+w*X[Math.floor(i/3)]*X[i%3],0n);
  for(const g of corners){
    for(let i=0;i<3;i++)must(g[3*i]+g[3*i+1]+g[3*i+2]===1200n &&
      g[i]+g[i+3]+g[i+6]===1200n,"one-arm");
    must(linear(g)===linear(corners[0]),"two-arm");
  }
  const dirs=[grid(9,upper),grid(1,lower),...high.map(z=>grid(...z)),...low.map(z=>grid(...z))];
  const nodes=new Map(),order=[];
  function get(a,b,c,e){
    const id=[a,b,c,e].join("/");
    if(nodes.has(id))return nodes.get(id);
    const h=a+b+c+e;
    const likelihood=[];
    for(const x of X)for(const y of X)likelihood.push(
      x**BigInt(a)*(20n-x)**BigInt(b)*y**BigInt(c)*(20n-y)**BigInt(e)*20n**BigInt(H-h));
    const mass=dirs.map(g=>g.reduce((z,w,i)=>z+w*likelihood[i],0n));
    const [p,q]=mass,log=logLower(p,q);
    const n={p,q,h,id,lo:p*log,mass,log};
    nodes.set(id,n);
    if(h<H){
      n.next=[[get(a,b+1,c,e),get(a+1,b,c,e)],[get(a,b,c,e+1),get(a,b,c+1,e)]];
      for(const [x,y] of n.next)must(x.p+y.p===p&&x.q+y.q===q,"mass");
    }
    order.push(n);return n;
  }
  const root=get(0,0,0,0);
  // Fixed-point leaf values give a lower surrogate for every tree.
  // The root loss is at most ERR/scale per trial, since N >= 1.
  const plus=(l,r,p)=>[l[0]+r[0],l[1]+r[1]+p,l,r];
  const better=(x,y,price)=>!x?y:!y?x:
    (x[0]-y[0])*price[1]>=(x[1]-y[1])*price[0]?x:y;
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
      let z=n.h?[n.lo,0n,n]:null;
      if(n.next)for(const [l,r] of n.next)z=better(z,plus(l.best,r.best,n.p),price);
      n.best=z;
    }
    return root.best;
  };
  const revisions=(b,price)=>{
    for(const n of order){
      let z=n.h?[n.lo,0n,n]:null;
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
  // Preset dates remain adaptive in the choice of suffix. The simple
  // trigger class uses any subset of {T0,T1,R0,R1} and commits after its
  // first hit. All stopping rules and the replacement word are optimized.
  const dateOrHit=(price,hit)=>{
    let best=revisions(0,price);
    for(let key=1;key<(hit?15:H);key++){
      const j=hit?H:key;
      for(const n of order){
        if(n.h>j)continue;
        if(n.h===j){n.tmp=[n.opt];continue}
        const half=1<<(j-n.h-1),arr=[];
        for(const [i,pair] of n.next.entries()){
          const [l,r]=pair;
          const aa=hit&&(key&(1<<(2*i))),bb=hit&&(key&(1<<(2*i+1)));
          for(let w=0;w<half;w++){
            const v=better(n.h?[n.lo,0n,n]:null,plus(aa?l.opt:l.tmp[w],bb?r.opt:r.tmp[w],n.p),price);
            arr.push(v);if(!n.h)best=better(best,v,price);
          }
        }
        n.tmp=arr;
      }
    }
    return best;
  };
  function stopReport(t){
    const cost=high.map(()=>0n),gain=high.map(()=>0n),nullE=low.map(()=>0n);
    function read(z){
      if(z.length===4){read(z[2]);read(z[3]);return}
      const n=z[2];
      for(let i=0;i<4;i++){
        cost[i]+=BigInt(n.h)*n.mass[2+i];
        gain[i]+=n.log*n.mass[2+i];
        nullE[i]+=(n.mass[6+i]*n.p*scale+n.q-1n)/n.q;
      }
    }
    read(t);
    const Z=nullE.reduce((a,b)=>a>b?a:b);
    // log Z <= Z-1 in normalized units. A mixture with the reflected
    // test cancels the odd coordinate at every t and even displacement.
    const lows=gain.map((x,i)=>(x-Z+D*scale)/cost[i]);
    const lo=lows.reduce((a,b)=>a<b?a:b),hi=(t[0]+t[1]-1n)/t[1]+ERR;
    return {lo:Number(lo)/Number(scale),hi:Number(hi)/Number(scale),
      certLo:(lo-1n).toString(),certHi:hi.toString()};
  }
  if(audit)return audit({H,upper,lower,order,root,plus,better,maximize,free,stopReport});
  const out={H,upper,lower,free:stopReport(maximize(free))};
  for(let i=0;i<=2;i++)out["b"+i]=stopReport(maximize(p=>revisions(i,p)));
  out.preset=stopReport(maximize(p=>dateOrHit(p,false)));
  out.hit=stopReport(maximize(p=>dateOrHit(p,true)));
  return out;
}
function check(){
  const out=[];
  for(let h=3;h<=10;h++){
    let pool=[];
    for(let i of [-1,0,1])for(let j of [-1,0,1])pool.push(joint(h,i,j));
    let row={H:h};
    for(const name of ['b0','preset','hit','b1','b2','free']){
      let best=pool.reduce((a,b)=>BigInt(a[name].certLo)>BigInt(b[name].certLo)?a:b);
      let worst=pool.reduce((a,b)=>BigInt(a[name].certHi)<BigInt(b[name].certHi)?a:b);
      let lo=BigInt(best[name].certLo),hi=BigInt(worst[name].certHi);
      if(lo>hi||lo<=0n)throw Error("incorrect bounds");
      row[name]={lo32:String(lo),hi32:String(hi),interval:[Number(lo)/1e32,Number(hi)/1e32],
                feasibleAt:[best.upper,best.lower],upperAt:[worst.upper,worst.lower]};
    }
    // The free method includes every comparison class. Clamp the
    // displayed lower saving to zero when the numerical bands overlap.
    const L=BigInt(row.free.lo32),U=BigInt(row.free.hi32);
    for(const name of ["b0","preset","hit","b1","b2"]){
      const x=row[name];x.savingFraction=[
        Math.max(0,Number(L-BigInt(x.hi32))/Number(L)),Number(U-BigInt(x.lo32))/Number(U)
      ];
    }
    if(h===10){
      if(100n*BigInt(row.b0.hi32)>=95n*L)throw Error("open-loop comparison");
      if(100n*BigInt(row.b1.lo32)<=99n*U)throw Error("one revision comparison");
      if(100n*BigInt(row.preset.lo32)<=97n*U)throw Error("preset comparison");
      if(100n*BigInt(row.hit.lo32)<=96n*U)throw Error("trigger comparison");
    }
    out.push(row);
  }
  return out;
}
if(typeof module!=="undefined"){
  module.exports={joint};
  if(require.main===module)console.log(JSON.stringify(check(),null,2));
}
