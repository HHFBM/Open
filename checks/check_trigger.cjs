"use strict";
// BF03, P to Q. Deterministic finite enumeration. Run: node check_trigger.cjs
// Integer comparisons throughout. Number conversion only for display.
// Score unit = 1/(D*S). At every node the downward error of its
// best surplus is <= p*ERR because child masses sum to p.
function checkTrigger() {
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
  const pop=m=>m.toString(2).split("1").length-1;
  const word=(w,h)=>w.toString(2).padStart(h,"0").replace(/0/g,"T").replace(/1/g,"R");
  const max=(a,b)=>a>b?a:b;
  function study(H) {
    const D=30n*20n**BigInt(H), byKey=new Map(), order=[];
    function get(a,b,f,g) {
      // a,b = successes,fails on T ; f,g = successes,fails on R
      const key=[a,b,f,g].join(",");
      if(byKey.has(key))return byKey.get(key);
      const d=a+b+f+g;
      const like=(x,y)=>x**BigInt(a)*(20n-x)**BigInt(b)*y**BigInt(f)*(20n-y)**BigInt(g);
      const A=like(1n,19n)+like(10n,1n)+like(19n,10n);
      const B=like(19n,1n)+like(1n,10n)+like(10n,19n);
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
    // Single count test at m, schedule high date if successes >= t.
    // Dates may both exceed m. Stop remains optimal before and after m.
    function branch(z,m,t,no,yes) {
      const n=z.n;
      if(n.d===m)return z.j[n.a+n.f>=t?yes:no];
      const a=branch(z.l,m,t,no,yes)+branch(z.r,m,t,no,yes)-n.fee;
      return n.d?max(a,n.stop):a;
    }
    // Arbitrary predicate at the first of two available dates.
    function pair(z,j,k) {
      const n=z.n;
      if(n.d===j)return max(z.j[j],z.j[k]);
      const a=pair(z.l,j,k)+pair(z.r,j,k)-n.fee;
      return n.d?max(a,n.stop):a;
    }
    function optimize(method,c) {
      fill(c,method!=="timed");
      let best=null,winner=null;
      function update(s,z,m=0,t=0,no=0,yes=0){
        if(best===null||s>best){
          best=s;winner={w:word(z.w,H),m,t,no,yes};
        }
      }
      if(method==="timed"){
        for(const z of root.v)update(z.V,z);
      }else if(method==="preset"){
        for(let j=1;j<H;j++)for(let w=0;w<(1<<j);w++){
          const z=root.v[w<<(H-j)];update(z.j[j],z,0,0,j,j);
        }
      }else{
        // Only the first k letters of the initial plan can matter.
        // Date 0 is absorbed in the plan. H is dominated by H-1:
        // at H-1 the last letter can be kept, or improved if useful.
        for(let k=2;k<H;k++)for(let j=1;j<k;j++)for(let w=0;w<(1<<k);w++){
          const z=root.v[w<<(H-k)];
          if(method==="two"){
            update(pair(z,j,k),z,j,0,j,k);
          }else{
            const depth=method==="first"?1:j;
            for(let m=1;m<=depth;m++)for(let t=1;t<=m;t++){
              update(branch(z,m,t,j,k),z,m,t,j,k);
              update(branch(z,m,t,k,j),z,m,t,k,j);
            }
          }
        }
        // For a nontrivial first/count gate, date H need not be used.
        // Also admit constant dates, to nest preset even for H=2.
        for(let j=1;j<H;j++)for(const z of root.v)update(z.j[j],z,0,0,j,j);
      }
      return {score:best,winner};
    }
    function locate(method){
      let a=0n,b=G/5n;
      while(b-a>1n){
        const m=(a+b)/2n,z=optimize(method,m*unit);
        if(z.score>0n)a=m; else b=m;
      }
      const left=optimize(method,a*unit),right=optimize(method,b*unit);
      demand(left.score>0n && right.score+D*ERR<0n,"unresolved sign "+H+" "+method);
      const take=w=>w.m===0?{w:w.w,date:w.no}:w.t===0?
        {w:w.w,dates:[w.no,w.yes]}:w;
      return {lo:a,hi:b,plan:method==="timed"?{w:left.winner.w}:take(left.winner)};
    }
    const methods=["preset","first","count","two","timed"];
    const boxes=Object.fromEntries(methods.map(s=>[s,locate(s)]));
    for(let i=1;i<methods.length;i++)
      demand(boxes[methods[i-1]].lo<=boxes[methods[i]].lo,"nesting");
    // Verify exact equality at the timed optimal root independently of
    // interval overlap. Affine scores carry exact prime-log coefficients.
    const price=boxes.timed.lo*unit;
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
    function combine(x,y,n){
      const v=new Map(x.v);
      for(const [p,c] of y.v)bump(v,p,c);
      return {s:x.s+y.s-price*n.p,fee:x.fee+y.fee+n.p,v};
    }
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
    const better=(x,y,n)=>compare(x,y,n)>0?x:y;
    for(const n of order){
      const stop=terminal(n);let B=null;
      for(const z of n.v){
        let u=stop;
        if(n.d<H){
          const go=combine(z.l.static,z.r.static,n);
          u=n.d?better(stop,go,n):go;
        }
        z.static=u;
        B=B?better(B,u,n):u;
      }
      for(const z of n.v){
        const go=n.d<H?combine(z.l.timed,z.r.timed,n):null;
        const value=go?better(B,go,n):stop;
        z.timed=value;
        z.stopOK=n.d>0 && compare(stop,value,n)===0;
        z.commitOK=compare(B,value,n)===0;
        z.waitOK=go!==null && compare(go,value,n)===0;
      }
    }
    const value=root.v.map(z=>z.timed).reduce((x,y)=>better(x,y,root));
    const initial=root.v.filter(z=>compare(z.timed,value,root)===0);
    // Any unused opportunity is allowed. Date 0 can be put into the
    // initial word, and H changes nothing. Empty menu means no change.
    function allowed(z,menu){
      if(z.stopOK || (z.commitOK && menu&(1<<z.n.d)))return true;
      return z.waitOK && allowed(z.l,menu) && allowed(z.r,menu);
    }
    const pass=[];
    for(let mask=0;mask<(1<<(H-1));mask++){
      if(initial.some(z=>allowed(z,mask<<1)))pass.push(mask);
    }
    const minDates=Math.min(...pass.map(pop));
    const menus=pass.filter(m=>pop(m)===minDates).map(m=>
      Array.from({length:H-1},(_,k)=>k+1).filter(j=>(m&(1<<(j-1)))));
    const common=pass.reduce((x,y)=>x&y);
    demand(pop(common)===minDates && pass.includes(common) &&
           pass.length===(1<<(H-1-minDates)),"menu family is not principal");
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
    function witness(z,date=null){
      if(z.stopOK)return true;
      if(date===null)date=rule(z.n);
      if(date===z.n.d)return z.commitOK;
      demand(date===null||date>z.n.d,"retroactive change");
      return z.waitOK && witness(z.l,date) && witness(z.r,date);
    }
    demand(initial.some(z=>word(z.w,H)===w && witness(z)),"short rule H="+H);
    const display={};
    for(const k of methods){
      const b=boxes[k],x=Number(b.lo)/Number(G);
      display[k]={rate:[fmt(b.lo),fmt(b.hi)],cost:1/x,
        pctSavedByTiming:100*(1-x/(Number(boxes.timed.lo)/Number(G))),plan:b.plan};
    }
    return {H,display,states:order.length,exactTies:ties,shortRule:w,minDates,menus,passingMenus:pass.length,
            allOptimalWords:initial.map(z=>word(z.w,H))};
  }
  return [4,5,6,7,8].map(study);
}
if(typeof module!=="undefined" && require.main===module)
  console.log(JSON.stringify(checkTrigger(),null,2));
