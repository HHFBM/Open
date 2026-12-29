"use strict";
// BF03, P to Q. Deterministic finite enumeration. Run: node check_transfer.cjs
// Integer comparisons throughout. Number conversion only for display.
// Score unit = 1/(D*S). At every node the downward error of its
// best surplus is <= p*ERR because child masses sum to p.
function checkTransfer() {
  function demand(p,msg){if(!p) throw Error(msg);}
  const S=10n**32n,G=10n**17n,unit=S/G,K=40n,ERR=4n*(K+1n);
  demand(18n*S < 8n*(2n*K+1n)*3n**(2n*K+1n),"Taylor tail");
  function series(n,d){
    const x=n-d,y=n+d;
    let r=0n,u=x,v=y;
    for(let i=0n;i<K;i++) {
      r+=2n*S*u/((2n*i+1n)*v);
      u*=x*x;v*=y*y;
    }
    return r;
  }
  const L2=series(2n,1n);
  function lower(n,d) {
    if(n===d)return 0n;
    if(n<d)return -lower(d,n)-ERR;
    demand(n<=9n*d,"likelihood range");
    let offset=0n;
    while(n>=2n*d){offset+=L2;d*=2n;}
    return offset+series(n,d);
  }
  const fmt=g=>"0."+String(g).padStart(17,"0");
  const word=(w,h)=>w.toString(2).padStart(h,"0").replace(/0/g,"T").replace(/1/g,"R");
  const max=(a,b)=>a>b?a:b;
  function study(H,middle,trained) {
    const D=30n*20n**BigInt(H), byKey=new Map(), order=[];
    function get(a,b,f,g) {
      // a,b = successes,fails on T ; f,g = successes,fails on R
      const key=[a,b,f,g].join(",");
      if(byKey.has(key))return byKey.get(key);
      const d=a+b+f+g;
      const like=(x,y)=>x**BigInt(a)*(20n-x)**BigInt(b)*y**BigInt(f)*(20n-y)**BigInt(g);
      const A=like(1n,19n)+like(middle,1n)+like(19n,middle);
      const B=like(19n,1n)+like(1n,middle)+like(middle,19n);
      const p=(9n*A+B)*20n**BigInt(H-d),q=(A+9n*B)*20n**BigInt(H-d);
      const n={a,b,f,g,d,p,q,stop:p*lower(p,q),v:[],id:byKey.size};
      byKey.set(key,n);
      if(d<H) {
        n.ch=[[get(a,b+1,f,g),get(a+1,b,f,g)],[get(a,b,f,g+1),get(a,b,f+1,g)]];
        for(const [l,r] of n.ch) demand(l.p+r.p===p && l.q+r.q===q,"child masses");
      }
      // At this state enumerate all complete remaining words, ignoring
      // any past prefix. Each entry shares both histories' suffix labels.
      for(let w=0;w<1<<(H-d);w++) {
        const z={n,w,j:[]};
        if(d<H) {
          const h=H-d-1, b=w>>h, tail=w&((1<<h)-1);
          const [l,r]=n.ch[b]; z.l=l.v[tail];z.r=r.v[tail];
        }
        n.v.push(z);
      }
      order.push(n);return n;
    }
    const root=get(0,0,0,0);
    demand(root.p===D,"root");
    // At exact price c in units 1/S: F = no remaining change,
    // B = revise now, V = time one change freely, j[] = force a date.
    function fill(c,needDates=true){
      for(const n of order){
        const d=n.d;
        n.fee=c*n.p; n.B=null;
        for(const z of n.v){
          let f=n.stop;
          if(d<H){
            const t=z.l.F+z.r.F-n.fee;
            f=d?max(n.stop,t):t;
          }
          z.F=f;
          if(n.B===null||f>n.B){n.B=f;n.bw=z;}
        }
        for(const z of n.v){
          z.V=d===H?n.stop:max(n.B,z.l.V+z.r.V-n.fee);
          if(!needDates)continue;
          z.j[d]=n.B;
          for(let j=d+1;j<=H;j++) {
            const t=z.l.j[j]+z.r.j[j]-n.fee;
            z.j[j]=d?max(t,n.stop):t;
          }
        }
      }
    }
    // Short exact decisions on one optimal word for each horizon.
    const examples={
      4:["TRTT", n=>n.d===1?(n.a?2:3):null],
      5:["TRTTT",n=>n.d===2?(n.a+n.f===2?2:4):null],
      6:["TTRTTT",n=>{
        if(n.d===3 && n.a+n.f===3)return 3;
        if(n.d===4)return (n.a+n.f)%2===1?4:5;
        return null;
      }],
      7:["TTRRRRT",n=>{
        if(n.d===3 && n.a===1 && n.f===1)return 3;
        if(n.d===4 && n.a<=1 && n.f===0)return 4;
        if(n.d===5)return n.a+n.f===5?6:5;
        return null;
      }],
      8:["TTRRRTRT",n=>{
        if(n.d===3 && n.a===1 && n.f===1)return 3;
        if(n.d===4 && n.a<=1 && n.f===0)return 4;
        if(n.d===5){
          if(n.a===2 && n.f===0)return null;
          return n.a>=1 && n.f===2?7:5;
        }
        if(n.d===6)return n.a===2?6:7;
        return null;
      }]
    };
    const [w,rule]=examples[H];
    const start=root.v.find(z=>word(z.w,H)===w);
    function restrict(z,date=null){
      const n=z.n;
      if(date===null) date=rule(n);
      if(date===n.d)return n.B;
      demand(n.d<H && (date===null||date>n.d),"bad date");
      const go=restrict(z.l,date)+restrict(z.r,date)-n.fee;
      return n.d?max(n.stop,go):go;
    }
    // Frozen action trees contain no likelihood or scoring functions.
    // The token "." stops, otherwise the two children mean failure/success.
    function replay(tree,n=root) {
      if(tree===".")return {info:n.stop,fee:0n,p:n.p,q:n.q,leaves:1};
      demand(tree[0]==="T"||tree[0]==="R","action");
      const [l,r]=n.ch[tree[0]==="T"?0:1];
      const a=replay(tree[1],l),b=replay(tree[2],r);
      return {info:a.info+b.info,fee:n.p+a.fee+b.fee,p:a.p+b.p,q:a.q+b.q,
        leaves:a.leaves+b.leaves};
    }
    const frozen=trained?replay(trained):null;
    if(frozen)demand(frozen.p===D&&frozen.q===D&&frozen.fee>=D,"tree mass");
    function optimize(method,c){
      if(method==="frozen")return frozen.info-c*frozen.fee;
      fill(c,method==="preset");
      if(method==="partial")return restrict(start);
      if(method==="word")return start.V;
      if(method==="timed")return root.v.map(z=>z.V).reduce(max);
      demand(method==="preset","method");
      return root.v.map(z=>z.j.reduce(max)).reduce(max);
    }
    function locate(method){
      let a=0n,b=G/5n;
      while(b-a>1n) {
        const m=(a+b)/2n;
        if(optimize(method,m*unit)>0n)a=m;else b=m;
      }
      demand(optimize(method,a*unit)>0n && optimize(method,b*unit)+D*ERR<0n,
        "unresolved bracket "+[H,middle,method]);
      return {lo:a,hi:b};
    }
    const methods=trained?["frozen","partial","word","timed","preset"]:["partial","timed"];
    const boxes=Object.fromEntries(methods.map(s=>[s,locate(s)]));
    function gcd(x,y){while(y){const z=x%y;x=y;y=z;}return x;}
    function bump(v,key,w){
      const s=(v.get(key)||0n)+w;
      if(s)v.set(key,s);else v.delete(key);
    }
    function factors(v,x,w){
      for(let k=2n;k*k<=x;k+=(k===2n?1n:2n)) {
        while(x%k===0n){bump(v,k,w);x/=k;}
      }
      if(x>1n)bump(v,x,w);
    }
    function terminal(n){
      const v=new Map(),g=gcd(n.p,n.q);
      factors(v,n.p/g,n.p);factors(v,n.q/g,-n.p);
      return {s:n.stop,fee:0n,v};
    }
    function symbolic(lo){
      const price=lo*unit;
      const combine=(x,y,n)=>{
        const v=new Map(x.v);
        for(const [p,c] of y.v)bump(v,p,c);
        return {s:x.s+y.s-price*n.p,fee:x.fee+y.fee+n.p,v};
      };
      // Independent exact checks for ties and for the source action tree.
      let ties=0;
      function compare(x,y,n){
        if(x===y)return 0;
        // Every slope at this node has magnitude <= p*H in the
        // unnormalised scale. Each downward log error is <= p*ERR.
        const e=n.p*(ERR+BigInt(H)*unit),d=x.s-y.s;
        if(d>e)return 1;
        if(d< -e)return -1;
        demand(x.fee===y.fee && x.v.size===y.v.size &&
          [...x.v].every(([p,k])=>y.v.get(p)===k),"ambiguous switch H="+H+" state="+n.id);
        ties++;return 0;
      }
      const rawAction=z=>(z.w>>(H-z.n.d-1))?"R":"T";
      for(const n of order){
        n.end={...terminal(n),tree:"."};n.commit=null;
        for(const z of n.v){
          let pick=n.end;
          if(n.d<H){
            const play=combine(z.l.plan,z.r.plan,n);
            if(n.d===0||compare(play,n.end,n)>0) {
              pick={...play,tree:[rawAction(z),z.l.plan.tree,z.r.plan.tree]};
            }
          }
          z.plan=pick;
          if(n.commit===null||compare(pick,n.commit,n)>0)n.commit=pick;
        }
      }
      for(const n of order) for(const z of n.v){
        const choose=(x,y)=>compare(x,y,n)>=0?x:y;
        const cont=(a,b)=>combine(a,b,n);
        z.best=n.d===H?n.end:choose(n.commit,cont(z.l.best,z.r.best));
        z.calendar=[...Array(H+1)];
        z.calendar[n.d]=n.commit;
        for(let j=n.d+1;j<=H;j++) {
          const a=cont(z.l.calendar[j],z.r.calendar[j]);
          z.calendar[j]=n.d?choose(n.end,a):a;
        }
      }
      function freeze(z,date=null){
        const n=z.n;
        if(date===null)date=rule(n);
        if(date===n.d)return n.commit;
        demand(n.d<H && (date===null||date>n.d),"freeze date");
        const a=freeze(z.l,date),b=freeze(z.r,date),go=combine(a,b,n);
        if(n.d>0 && compare(n.end,go,n)>=0)return n.end;
        return {...go,tree:[rawAction(z),a.tree,b.tree]};
      }
      const select=(a,b)=>compare(a,b,root)>=0?a:b;
      function apply(tree,n=root){
        if(tree===".")return n.end;
        const [l,r]=n.ch[tree[0]==="T"?0:1];
        return combine(apply(tree[1],l),apply(tree[2],r),n);
      }
      const solutions={partial:freeze(start),word:start.best,
        timed:root.v.map(z=>z.best).reduce(select),
        preset:root.v.map(z=>z.calendar.reduce(select)).reduce(select)};
      if(trained)solutions.frozen=apply(trained);
      const matching=methods.filter(k=>boxes[k].lo===lo);
      for(const k of matching) demand(compare(solutions[k],solutions[matching[0]],root)===0,
        "equal grid but different optima");
      return {solutions,ties,matching};
    }
    function inspectFive(){
      const price=boxes.word.lo*unit;
      fill(price,false);
      const info=(s,n)=>Number(s)/Number(n.p*S);
      const branch=(z,name)=>{
        const loss=z.V-restrict(z);
        const safe=(n,x)=>x>n.p*(ERR+unit*BigInt(H));
        const n=z.n;
        if(name==="10"&&middle===8n || name==="01"&&middle===12n)
          demand(safe(n,loss),"inconclusive loss");
        if(name==="01"||name==="10")
          demand(n.p===n.q && 400n*n.p===127n*D,"discordance probability changed");
        return {name,mass:Number(n.p)/Number(D),
          partial:info(restrict(z)-n.stop,n),word:info(z.V-n.stop,n),
          weightedLoss:info(loss,root)};
      };
      const paths=[branch(start.l.l,"00"),branch(start.l.r,"01"),
        branch(start.r.l,"10"),branch(start.r.r,"11")];
      for(const z of [start,start.l,start.r]){
        const err=z.n.p*(ERR+unit*BigInt(H));
        demand(z.V-z.n.B>err && (z===start || restrict(z)-z.n.stop>err),
          "first two calls not forced for decomposition");
      }
      return {atWordRate:fmt(boxes.word.lo),paths,totalLoss:info(start.V-restrict(start),root)};
    }
    if(trained){
      const same=[];
      for(const lo of new Set(methods.map(k=>boxes[k].lo))){
        if(methods.filter(k=>boxes[k].lo===lo).length>1)same.push(symbolic(lo).matching);
      }
      const B=boxes.timed;
      demand(boxes.frozen.lo<=boxes.partial.lo && boxes.partial.lo<=boxes.word.lo &&
        boxes.word.lo<=B.lo && boxes.preset.lo<=B.lo,"nesting");
      const display={};
      for(const [k,b] of Object.entries(boxes)){
        const rate=Number(b.lo)/Number(G);
        const above=100n*B.lo>101n*b.hi,below=100n*B.hi<101n*b.lo;
        demand(above||below,"ambiguous one percent threshold");
        display[k]={rate:[fmt(b.lo),fmt(b.hi)],cost:1/rate,
          excessPct:100*(Number(B.lo)/Number(b.lo)-1),aboveOnePct:above,
          certifiedStrictGap:B.lo>b.hi};
      }
      return {H,m:Number(middle)/20,w,display,leaves:frozen.leaves,same,
        history:H===5?inspectFive():undefined,
        frozenExpectedCalls:Number(frozen.fee)/Number(D)};
    }
    const price=boxes.partial.lo*unit;
    const result=symbolic(boxes.partial.lo),ties=result.ties,source=result.solutions.partial;
    const evalTree=replay(source.tree);
    demand(evalTree.p===D && evalTree.q===D &&
      evalTree.info-price*evalTree.fee===source.s && evalTree.fee===source.fee,
      "source tree does not reproduce the optimized score");
    demand(source.s>0n && source.s-unit*source.fee+D*ERR<0n &&
      boxes.partial.lo===boxes.timed.lo,"source rate");
    return {tree:source.tree,H,w,sourceRate:fmt(boxes.partial.lo),ties,
      sourceLeaves:evalTree.leaves,sourceCalls:Number(source.fee)/Number(D)};
  }
  return [4,5,6,7,8].map(H=>{
    const {tree,...source}=study(H,10n,null);
    const targets=[8n,12n].map(m=>study(H,m,tree));
    for(const k of ["preset","timed"]) demand(
      targets[0].display[k].rate[0]===targets[1].display[k].rate[0],"reflection");
    return {source,targets};
  });
}
if(typeof module!=="undefined" && require.main===module)
  console.log(JSON.stringify(checkTransfer(),null,2));
