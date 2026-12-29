"use strict";
// Exact robust-rate phase boundaries. No rollouts or input data.
// Draw a latent transformed pair (u,v) or (v,u) with equal weights.
// A tree earns K ones in N trials. All comparisons are integer comparisons.
function phase(H,lo=62,hi=99,full=true){
  const L=BigInt(lo),R=BigInt(hi),D=100n;
  const ok=(b,m)=>{if(!b)throw Error(m)};
  ok(0<lo&&lo<=hi&&hi<100&&H>=2&&H<=10,"parameters");
  const nodes=new Map(),order=[];
  function get(a,b,c,d){
    const id=[a,b,c,d].join(",");
    if(nodes.has(id))return nodes.get(id);
    const h=a+b+c+d;
    const path=(x,y)=>x**BigInt(a)*(D-x)**BigInt(b)*y**BigInt(c)*(D-y)**BigInt(d);
    const mass=(path(L,R)+path(R,L))*D**BigInt(H-h);
    const node={h,id,stop:[BigInt(a+c)*mass,BigInt(h)*mass],mass};
    nodes.set(id,node);
    if(h<H){
      node.next=[[get(a,b+1,c,d),get(a+1,b,c,d)],[get(a,b,c,d+1),get(a,b,c+1,d)]];
      for(const [x,y] of node.next)ok(x.mass+y.mass===mass,"path mass");
    }
    order.push(node);return node;
  }
  const root=get(0,0,0,0);
  const plus=(a,b)=>[a[0]+b[0],a[1]+b[1]];
  const gcd=(a,b)=>b===0n?a:gcd(b,a%b);
  const frac=([x,y])=>{const d=gcd(x,y);return [x/d,y/d]};
  const fmt=z=>({exact:z.join("/"),decimal:Number(z[0])/Number(z[1])});
  function optimum(oracle) {
    let p=[0n,1n];
    for(let step=0;step<30;step++){
      const score=x=>x[0]*p[1]-x[1]*p[0];
      const better=(a,b)=>!a?b:!b?a:score(a)>=score(b)?a:b;
      const z=oracle(better);
      ok(z[1]>0n&&score(z)>=0n,"nonmonotone ratio");
      if(score(z)===0n)return frac(z);
      p=frac(z);
    }
    throw Error("ratio not resolved");
  }
  // State of the pending word w at budget b. A replacement can be
  // immediate, otherwise the two children inherit the identical suffix.
  function price(budget,better) {
    for(const n of order){
      const count=1<<(H-n.h);
      n.table=[];let best=null;
      for(let b=0;b<=budget;b++){
        const base=better(best,n.h?n.stop:null);
        const arr=[];
        for(let w=0;w<count;w++){
          let z=base;
          if(n.next){
            const tail=w%(count>>1),[l,r]=n.next[+(w>=(count>>1))];
            z=better(z,plus(l.table[b][tail],r.table[b][tail]));
          }
          arr.push(z); best=better(best,z);
        }
        n.table.push(arr);
      }
      n.best=best;
    }
    return root.best;
  }
  function free(better){
    for(const n of order){
      n.val=n.h?n.stop:null;
      if(n.next)for(const [l,r] of n.next)n.val=better(n.val,plus(l.val,r.val));
    }
    return root.val;
  }
  // A different decomposition. Commit to one revision date by k,
  // but choose the actual suffix only when that date is reached.
  function deadline(k,better){
    for(const n of order){
      const count=1<<(H-n.h),left=H-n.h;
      n.f=[];n.value=[];n.dates=[];n.top=null;
      for(let w=0;w<count;w++){
        let val=n.h?n.stop:null;
        if(n.next){
          const tail=w%(count>>1),[l,r]=n.next[+(w>=(count>>1))];
          val=better(val,plus(l.f[tail],r.f[tail]));
        }
        n.f.push(val);n.top=better(n.top,val);
      }
      for(let w=0;w<count;w++){
        const dates=[n.top];let val=n.top;
        if(n.next){
          const tail=w%(count>>1),[l,r]=n.next[+(w>=(count>>1))];
          if(n.h<k)val=better(val,plus(l.value[tail],r.value[tail]));
          else for(let j=1;j<=left;j++){
            const v=better(n.h?n.stop:null,plus(l.dates[tail][j-1],r.dates[tail][j-1]));
            dates.push(v);val=better(val,v);
          }
        }
        n.dates.push(dates);n.value.push(val);
      }
    }
    return root.value.reduce(better);
  }
  const unrestricted=optimum(free);
  const counts=Array.from({length:H},(_,b)=>optimum(better=>price(b,better)));
  const dates=Array.from({length:H-1},(_,k)=>optimum(better=>deadline(k,better)));
  const cmp=(x,y)=>x[0]*y[1]-x[1]*y[0];
  for(const v of [counts,dates])for(let i=1;i<v.length;i++)ok(cmp(v[i],v[i-1])>=0n,"nesting");
  ok(cmp(counts.at(-1),unrestricted)===0n&&cmp(dates.at(-1),counts[1])===0n,"limits");
  ok(cmp(counts[0],dates[0])<=0n,"fixed-word baseline");
  let trees=0;
  if(full&&H<=4) {
    // Independent exhaustive pass through labeled trees including stops.
    // For each tree compute the exact costs for every inherited word.
    function* enumTrees(n){
      const count=1<<(H-n.h);
      if(n.h)yield {pair:n.stop,cost:new Array(count).fill(0)};
      if(!n.next)return;
      for(let a=0;a<2;a++){
        const [l,r]=n.next[a],ls=[...enumTrees(l)],rs=[...enumTrees(r)];
        for(const x of ls)for(const y of rs) {
          const raw=x.cost.map((v,j)=>Math.max(v,y.cost[j]));
          const min=Math.min(...raw);
          if(!n.h){
            const pair=plus(x.pair,y.pair);
            if(!brute[min]||cmp(pair,brute[min])>0n)brute[min]=pair;
            trees++; continue;
          }
          const cost=new Array(count).fill(min+1);
          for(let j=0;j<count/2;j++)cost[a*count/2+j]=Math.min(min+1,raw[j]);
          yield {pair:plus(x.pair,y.pair),cost};
        }
      }
    }
    const brute=[];for(const unused of enumTrees(root))throw Error("root");
    let best=null;
    for(let i=0;i<H;i++){
      if(brute[i]&&(!best||cmp(best,brute[i])<0n))best=brute[i];
      ok(cmp(best,counts[i])===0n,"independent enumeration");
    }
    ok(trees===({2:18,3:722,4:1045458})[H],"tree count");
  }
  return {H,lo,hi,trees,counts:counts.map(fmt),dates:dates.map(fmt),free:fmt(unrestricted)};
}
function checks(){
  const rows=[];
  for (const [l,r] of [[62,99],[67,96],[75,90],[81,81]]) {
    for(let h=2;h<=8;h++){
      const out=phase(h,l,r,l===62||h<=3);
      if(l===r&&![...out.dates,...out.counts].every(v=>v.exact==="81/100"))
        throw Error("equal-arm control");
      if(h===4&&l===62){
        const phases=[out.counts[0],...out.dates].map(z=>z.exact);
        if(phases.join(",")!=="27397789/31486820,17354771/19815700,689536439/781669100,704605229/797256400")
          throw Error("four-trial boundary");
      }
      if(h===6&&l===62&&(out.counts[1].exact===out.free.exact||out.counts[2].exact!==out.free.exact))
        throw Error("second revision");
      rows.push(out);
    }
  }
  return {rows,trees:rows.reduce((s,r)=>s+r.trees,0)};
}
if(typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(checks(),null,2));
