"use strict";
// BF03, P to Q. Deterministic finite enumeration. Run: node check_complement.cjs
// Integer comparisons throughout. Number conversion only for display.
// Score unit = 1/(D*S). At every node the downward error of its
// best surplus is <= p*ERR because child masses sum to p.
function checkComplement() {
  function demand(p,msg){if(!p) throw Error(msg);}
  const S=10n**32n,K=40n,ERR=4n*(K+1n);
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
  function study(H,cents,w,allowStop) {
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
        const z={n,w};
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
    const price=BigInt(cents)*(S/100n);
    const plan=(n,s)=>n.v.find(z=>word(z.w,H-n.d)===s);
    const initial=plan(root,w);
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
      // Each downward log error is <= p*ERR. Price is exact.
      const e=n.p*(ERR),d=x.s-y.s;
      if(d>e)return 1;
      if(d< -e)return -1;
      demand(x.fee===y.fee && x.v.size===y.v.size &&
        [...x.v].every(([p,k])=>y.v.get(p)===k),"ambiguous switch H="+H+" state="+n.id);
      ties++;return 0;
    }
    const better=(x,y,n)=>compare(x,y,n)>=0?x:y;

    // Fixed remaining words, then the best single rewrite with no
    // further rights. Even the two children share the same suffix.
    function stopOr(n,x){
      return allowStop&&n.d>0 ? better(n.end,x,n):x;
    }
    for(const n of order){
      n.end=terminal(n); n.B=null;
      for(const z of n.v){
        z.fixed=n.d===H?n.end:stopOr(n,combine(z.l.fixed,z.r.fixed,n));
        if(!n.B||compare(z.fixed,n.B,n)>0)n.B=z.fixed;
      }
    }
    const dates=m=>Array.from({length:H-1},(_,i)=>i+1).filter(d=>m&(1<<d));
    const val=x=>Number(x.s)/Number(S*D);
    const excess=(n,x)=>Number(x.s-n.end.s)/Number(S*n.p);
    const menus=new Map();
    function menu(mask){
      if(menus.has(mask))return menus.get(mask);
      for(const n of order)for(const z of n.v){
        if(n.d===H)z.val=n.end;
        else{
          z.wait=combine(z.l.val,z.r.val,n);
          z.val=stopOr(n,z.wait);
          if(mask&(1<<n.d))z.val=better(z.val,n.B,n);
        }
      }
      const top=root.v.map(z=>z.val).reduce((x,y)=>better(x,y,root));
      const out={fixed:initial.val,optimized:top};
      const branch=(z)=>{
        const n=z.n;
        return {p:Number(n.p)/Number(D),now:excess(n,n.B),wait:excess(n,z.wait),
          best:excess(n,z.val)};
      };
      const display={S:dates(mask),fixed:val(out.fixed),optimized:val(top),
        maximizers:root.v.filter(z=>compare(z.val,top,root)===0).length,
        first0:branch(initial.l),first1:branch(initial.r),
        second:[initial.l.l,initial.l.r,initial.r.l,initial.r.r].map(branch)};
      if(H===5&&allowStop){
        demand(compare(initial.val,top,root)===0,"shared optimizer");
        demand(compare(initial.l.wait,initial.l.n.end,initial.l.n)<0,"T0 wait");
        const both=Boolean((mask&16)&&(mask&12));
        if(!(mask&2)){
          demand(compare(initial.r.wait,initial.r.n.end,initial.r.n)===(both?1:-1),"T1 wait");
        }
        if(mask===20){
          // T1R0: commit to TRT now. T1R1: defer, stop on third R0,
          // after R1 observe one more R and then pick T or R at date 4.
          const u=initial.r.l,v=initial.r.r,s=plan(u.n,"TRT");
          demand(compare(s.fixed,u.n.B,u.n)===0 && compare(u.n.B,u.wait,u.n)>0,"T1R0");
          demand(compare(v.wait,v.n.B,v.n)>0,"T1R1");
          demand(compare(v.l.wait,v.l.n.end,v.l.n)<0 && compare(v.r.wait,v.r.n.end,v.r.n)>0,
            "third R");
          demand(compare(v.r.l.n.B,plan(v.r.l.n,"T").fixed,v.r.l.n)===0 &&
            compare(v.r.r.n.B,plan(v.r.r.n,"R").fixed,v.r.r.n)===0, "last T/R");
          demand(compare(s.l.fixed,s.l.n.end,s.l.n)===0 &&
            compare(s.r.fixed,s.r.n.end,s.r.n)>0 &&
            compare(s.r.l.fixed,s.r.l.n.end,s.r.l.n)>0 &&
            compare(s.r.r.fixed,s.r.r.n.end,s.r.r.n)===0,"TRT stops");
        }
      }
      menus.set(mask,{...out,display});return menus.get(mask);
    }
    function cross(S0,i,j,signs,lower,upper){
      const masks=[S0,S0|(1<<i),S0|(1<<j),S0|(1<<i)|(1<<j)];
      const records=masks.map(menu);
      const data={};
      for(const [i,key] of ["fixed","optimized"].entries()){
        const [a,b,c,d]=records.map(r=>r[key].s);
        const gap=d-b-c+a,error=2n*D*ERR;
        // Each true score minus its integer score is in [0,D*ERR].
        demand(signs[i]===1?gap>error:gap< -error,"wrong cross sign");
        if(lower!==null) {
          demand((gap-error)*10000000000n>BigInt(lower)*D*S &&
            (gap+error)*10000000000n<BigInt(upper)*D*S,"outside declared interval");
        }
        if(H===7) demand([a,b,c,d].every(x=>x>0n),"positive surplus control");
        data[key]={values:[a,b,c,d].map(s=>Number(s)/Number(S*D)),cross:Number(gap)/Number(S*D)};
      }
      return {S:dates(S0),i,j,...data};
    }
    const cases=[];
    if(H===5){
      if(allowStop){
        cases.push(cross(0,2,4,[1,1],9406638,9406639));
        // Exact two-level table across all 16 menus, including ties.
        for(let m=0;m<32;m+=2) {
          const z=menu(m),ref=menu((m&16)&&(m&12)?20:0);
          for(const k of ["fixed","optimized"])
            demand(compare(z[k],ref[k],root)===0,"menu mismatch");
        }
        const one=combine(initial.l.n.end,initial.r.n.end,root);
        demand(compare(menu(0).fixed,one,root)===0&&one.s===-price*D,"one sample");
      }else cases.push(cross(0,2,4,[-1,-1],null,null));
    } else {
      if(allowStop) {
        cases.push(cross(2,2,6,[1,1],146406860,146406861));
        for(const m of [2,6,66,70]){
          const rec=menu(m); demand(compare(rec.fixed,rec.optimized,root)===0,"same w");
        }
        cases.push(cross(0,2,6,[-1,1],null,null));
      } else cases.push(cross(2,2,6,[1,-1],null,null));
    }
    const selected=H===5?[0,4,16,20]:[2,6,66,70];
    return {H,c:cents/100,w,allowStop,cases,menusChecked:menus.size,ties,
            trace:allowStop?selected.map(m=>menu(m).display):undefined};
  }
  return [study(5,12,"TRRRT",true),study(7,6,"TTRRRRT",true),
          study(5,12,"TRRRT",false),study(7,6,"TTRRRRT",false)];
}
if(typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(checkComplement(),null,2));
