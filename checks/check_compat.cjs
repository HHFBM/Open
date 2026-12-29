"use strict";
// Independent, deterministic BF03 certificate. Run node check_compat.cjs.
// No data, training, simulation, input files or output files. H <= 4.
// Keep all ordered action/outcome histories and all complete words.
// Each score has an exact representation (sum m_p log(p) - k*c)/D
// over primes p, with integer coefficients, plus certified interval bounds.

function checkCompatibility() {
  const assert = (ok, why) => { if (!ok) throw Error(why); };
  const SCALE = 10n ** 32n, GRID = 10n ** 16n, STEP = SCALE / GRID;
  const K = 40n;
  // 2*atanh(t), 0 <= t <= 1/3. Each term is rounded down separately.
  // Tail <= 2*(1/3)^(2K+1)/((2K+1)*(1-1/9)) < 1/SCALE.
  assert(18n*SCALE < 8n*(2n*K+1n)*3n**(2n*K+1n), "series tail");
  function smallLog(n,d) {
    assert(d<=n && n<=2n*d,"log interval reduction");
    if (n===d) return [0n,0n];
    const u=n-d,v=n+d;
    let x=u,y=v,l=0n;
    for (let i=0n;i<K;i++) {
      l+=2n*SCALE*x/((2n*i+1n)*y);
      x*=u*u; y*=v*v;
    }
    return [l,l+K+1n];
  }
  const log2=smallLog(2n,1n), logs=new Map(), factors=new Map();
  function primeLog(p) {
    if (!logs.has(p)) {
      let d=1n,m=0n;
      while (2n*d<=p) { d*=2n; m++; }
      logs.set(p,smallLog(p,d).map((v,i)=>v+m*log2[i]));
    }
    return logs.get(p);
  }
  function factor(n) {
    if (!factors.has(n)) {
      const out=new Map();
      let x=n;
      for(let p=2n;p*p<=x;p++) while(x%p===0n) {
        out.set(p,1n+(out.get(p)||0n)); x/=p;
      }
      if(x>1n) out.set(x,1n);
      factors.set(n,out);
    }
    return factors.get(n);
  }
  function merge(f,g,scale=1n) {
    const a=new Map(f);
    for(const [p,k] of g) {
      const m=(a.get(p)||0n)+scale*k;
      if(m) a.set(p,m); else a.delete(p);
    }
    return a;
  }
  // lo and hi are bounds for the information part in units 1/(D*SCALE).
  function leaf(p,q) {
    let lo=0n,hi=0n;
    const vec=merge(factor(p),factor(q),-1n);
    for(const [r,k] of vec) {
      const z=p*k, box=primeLog(r);
      vec.set(r,z);
      lo+=z*box[z>0n?0:1]; hi+=z*box[z>0n?1:0];
    }
    return {vec,lo,hi,fee:0n};
  }
  function plus(x,y,fee) {
    return {vec:merge(x.vec,y.vec),lo:x.lo+y.lo,hi:x.hi+y.hi,fee:x.fee+y.fee+fee};
  }
  const words=[[""]];
  for(let i=1;i<=4;i++) words.push(["T","R"].flatMap(a=>words[i-1].map(w=>a+w)));
  function problem(H) {
    const D=30n*20n**BigInt(H), byPath=new Map(), order=[];
    const types=[[1n,19n],[10n,1n],[19n,10n],[19n,1n],[1n,10n],[10n,19n]];
    function make(path,mass) {
      const d=path.length/2, s=20n**BigInt(H-d);
      const A=mass[0]+mass[1]+mass[2], B=mass[3]+mass[4]+mass[5];
      const p=(9n*A+B)*s, q=(A+9n*B)*s;
      const n={path,d,p,q,stop:leaf(p,q),F:new Map(),V:new Map()};
      byPath.set(path,n);
      if(d<H) for(const a of ["T","R"]) {
        n[a]=[0,1].map(bit=>make(path+a+bit,mass.map((m,k)=>{
          const z=types[k][a==="T"?0:1];
          return m*(bit?z:20n-z);
        })));
        for(const k of ["p","q"]) assert(n[a][0][k]+n[a][1][k]===n[k],"mass");
      }
      order.push(n);
      return n;
    }
    const root=make("",Array(6).fill(1n));
    assert(root.p===D && root.q===D && order.length===(4**(H+1)-1)/3,"ordered histories");
    const at=(path)=>byPath.get(path);
    let low,high,checks=0,exactTies=0;
    const range=x=>[x.lo-x.fee*high,x.hi-x.fee*low];
    function cmp(x,y) {
      checks++;
      if(x===y) return 0;
      // Bound the difference with the SAME cost parameter in both scores.
      const k=x.fee-y.fee;
      const lo=x.lo-y.hi-k*(k>0n?high:low);
      const hi=x.hi-y.lo-k*(k>0n?low:high);
      if(lo>0n) return 1;
      if(hi<0n) return -1;
      if((k===0n || high===0n) && merge(x.vec,y.vec,-1n).size===0) {
        exactTies++; return 0;
      }
      throw Error("unresolved comparison at price grid ["+[low/STEP,high/STEP]+"]");
    }
    const best=list=>list.reduce((x,y)=>cmp(x,y)>=0?x:y);
    const maxima=(ws,f,value)=>ws.filter(w=>cmp(f(w),value)===0);
    const bits=m=>Array.from({length:H+1},(_,j)=>j).filter(j=>m&(1<<j));
    // Also compute every forced calendar directly; this is independent
    // of propagation of the sets J through intersections/unions.
    function solve(gridLo,gridHi=gridLo,verify=false) {
      low=gridLo*STEP; high=gridHi*STEP;
      let crossChecks=0;
      for(const n of order) {
        const d=n.d, ws=words[H-d], stop=d>0?[n.stop]:[];
        for(const w of ws) {
          if(d===H) {n.F.set(w,n.stop);continue;}
          const [a,b]=n[w[0]], s=w.slice(1);
          n.F.set(w,best([...stop,plus(a.F.get(s),b.F.get(s),n.p)]));
        }
        n.B=best(ws.map(w=>n.F.get(w)));
        if(verify) n.optSuffix=maxima(ws,w=>n.F.get(w),n.B);
        for(const w of ws) {
          const fixed=verify?{[d]:n.B}:null;
          let val=n.B,J=1<<d,go=null;
          if(d<H) {
            const [a,b]=n[w[0]], s=w.slice(1);
            const l=a.V.get(s),r=b.V.get(s);
            go=plus(l.val,r.val,n.p);
            val=best([...stop,n.B,go]);
            J=0;
            if(d>0 && cmp(val,n.stop)===0) J=(1<<(H+1))-(1<<d);
            if(cmp(val,n.B)===0) J|=1<<d;
            if(cmp(val,go)===0) J|=l.J&r.J;
            if(verify) for(let j=d+1;j<=H;j++)
              fixed[j]=best([...stop,plus(l.fixed[j],r.fixed[j],n.p)]);
          }
          n.V.set(w,{val,J,go,fixed});
          if(verify) for(let j=d;j<=H;j++) {
            const k=cmp(fixed[j],val); crossChecks++;
            assert(k<=0 && ((k===0)===Boolean(J&(1<<j))),"J mismatch "+n.path+" "+w+" "+j);
          }
        }
      }
      const ws=words[H], opt=best(ws.map(w=>root.V.get(w).val));
      const optWords=maxima(ws,w=>root.V.get(w).val,opt);
      const J=optWords.reduce((m,w)=>m|root.V.get(w).J,0);
      const fixed=verify?Array.from({length:H+1},(_,j)=>
        best(ws.map(w=>root.V.get(w).fixed[j]))):[];
      if(verify) for(let j=0;j<=H;j++) assert((cmp(fixed[j],opt)===0)===Boolean(J&(1<<j)),"root");
      return {opt,optWords,J,fixed,crossChecks};
    }
    function bracket(key) {
      // Search by exact integer bisection on [0,.2], then verify both
      // endpoints and all node comparisons over the entire final box.
      function sign(x) {
        const z=solve(x,x,key!=="adaptive");
        const score=key==="adaptive"?z.opt:key==="fixed"?best(z.fixed):z.fixed[key];
        const [l,u]=range(score);
        assert(l>0n||u<0n,"unresolved root sign");
        return l>0n?1:-1;
      }
      let a=0n,b=GRID/5n;
      while(b-a>1n) {
        const m=(a+b)/2n;
        if(sign(m)>0) a=m; else b=m;
      }
      assert(sign(a)===1 && sign(b)===-1,"root bracket "+key);
      return [a,b];
    }
    const decimal=x=>"0."+x.toString().padStart(16,"0");
    function show(x,n=root) {
      return range(x).map(z=>Number(z)/Number(n.p*SCALE)); // display only
    }
    function nodeInfo(path,w) {
      const n=at(path), v=n.V.get(w), inc=x=>x?show({...x,lo:x.lo-n.stop.hi,hi:x.hi-n.stop.lo},n):null;
      return {path,w,P:Number(n.p)/Number(D),J:bits(v.J),bestSuffix:n.optSuffix,
        immediate:inc(n.B),defer:inc(v.go),value:inc(v.val)};
    }
    if(H<=2) {
      const z=solve(0n,0n,true);
      assert(order.every(n=>n.p===n.q),"early indistinguishability");
      return {H,rate:0,J:bits(z.J),crossChecks:z.crossChecks};
    }
    if(H===3) {
      const box=bracket("adaptive"),z=solve(...box,true);
      assert(z.J===(1<<1),"H3 common calendar");
      // For any c >= 0, after the first outcome an optimal final action
      // can be chosen without seeing the SECOND outcome. Compare the
      // mandatory last samples directly. Costs cancel on each history.
      const finalActions=[];
      for(const a of ["T","R"]) for(const y of [0,1]) for(const b of ["T","R"]) {
        const dirs=[0,1].map(bit=>{
          const n=at(a+y+b+bit);
          const play=k=>plus(n[k][0].stop,n[k][1].stop,n.p);
          return cmp(play("T"),play("R"));
        });
        assert(!dirs.includes(1)||!dirs.includes(-1),"no shared final action");
        finalActions.push({first:a+y,second:b,TvsR:dirs,choose:dirs.includes(-1)?"R":"T"});
      }
      return {H,rate:box.map(decimal),J:bits(z.J),crossChecks:z.crossChecks,finalActions};
    }
    const ca=bracket("adaptive"),cf=bracket("fixed");
    assert(ca[0]>cf[1],"no strict rate gap");
    const preset=solve(...cf,true);
    assert(preset.fixed.every((v,j)=>j===2||cmp(v,preset.fixed[2])<0),"best j");
    const feeFixed=preset.fixed[2].fee;
    const z=solve(...ca,true),expected=words[H].filter(w=>w[0]!==w[1]);
    assert(z.optWords.join()===expected.join() && z.J===0,"optimal initial words");
    assert(z.fixed.every(x=>range(x)[1]<0n),"strict separation at adaptive rate");
    const conflicts=z.optWords.map(w=>{
      const a=w[0],b=w[1],tail=w.slice(2);
      const child=[0,1].map(i=>bits(at(a+i).V.get(w.slice(1)).J));
      const pairs=["00","01","10","11"].map(t=>bits(at(a+t[0]+b+t[1]).V.get(tail).J));
      const mix=w[2]===w[3]?[2,3]:[2,3,4];
      const expect=w[2]==="T"?[[3],mix,mix,[2]]:[[2],mix,mix,[3]];
      assert(JSON.stringify(pairs)===JSON.stringify(expect),"two-step conflict "+w);
      assert(child[0].join()===expect[0].join() && child[1].join()===expect[3].join(),"first split");
      return {w,child,pairs};
    });
    const trace=[["","TRTT"],["T0","RTT"],["T1","RTT"]];
    for(const i of [0,1]) for(const j of [0,1]) {
      const path="T"+i+"R"+j;
      trace.push([path,"TT"]);
      for(const k of [0,1]) trace.push([path+"T"+k,"T"]);
    }
    // A concrete adaptive tree. After 00 take T and let that
    // outcome decide T/R. After 11 take RR (and stop if optimal).
    // For 01 and 10 use TR. Check score AND charge of this witness.
    const choose=(path,w)=>at(path).F.get(w);
    const carry=path=>plus(choose(path+"T0","T"),choose(path+"T1","R"),at(path).p);
    const join=(path,x,y)=>plus(x,y,at(path).p);
    const witness=join("",join("T0",carry("T0R0"),choose("T0R1","TR")),
      join("T1",choose("T1R0","TR"),choose("T1R1","RR")));
    const scheduled=join("",join("T0",choose("T0R0","TT"),choose("T0R1","TR")),
      join("T1",choose("T1R0","TR"),choose("T1R1","RR")));
    assert(cmp(witness,z.opt)===0 && cmp(scheduled,z.fixed[2])===0,"witness");
    assert(feeFixed===scheduled.fee && witness.fee*10000n===39182n*D
      && scheduled.fee*10000n===38364n*D,"expected charges");
    const pathCheck=[
      ["T0R0T0","T",1],["T0R0T1","R",1],["T0R0T1","T",0],
      ["T1R1R0","R",0],["T1R1R1","R",1],
      ...["T0R1","T1R0"].flatMap(s=>[0,1].map(i=>[s+"T"+i,"R",1]))
    ];
    for(const [h,w,k] of pathCheck) assert(choose(h,w).fee===BigInt(k)*at(h).p,"stop "+h);
    return {H,adaptiveRate:ca.map(decimal),fixedRate:cf.map(decimal),bestCalendar:2,J:bits(z.J),
      expectedCalls:{adaptive:Number(witness.fee)/Number(D),fixed:Number(feeFixed)/Number(D)},
      fixedScoresAtAdaptiveRate:z.fixed.map(x=>show(x)),conflicts,
      trace:trace.map(([h,w])=>nodeInfo(h,w)), crossChecks:z.crossChecks,checks,exactTies};
  }
  return [1,2,3,4].map(problem);
}
if(typeof module!=="undefined" && require.main===module)
  console.log(JSON.stringify(checkCompatibility(),null,2));
