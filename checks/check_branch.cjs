// BF-03 strengthens the baseline to ONE adaptively timed replanning decision.
// Deterministic certificate. Run with "node check_branch.cjs".
// All signs and all decisions use integer arithmetic, no rollouts or random draws.
// Uses the BF-03 likelihood and log enclosure; independent action-set recursion.
"use strict";
function certifyBranches(){
  const H=42,K=10,L=10,S=10n**15n,err=10000n;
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
  function bound(mode,upper,rate10k,at=-1){
    const rate=BigInt(rate10k)*S/10000n;
    const val=nodes.map(n=>upper?n.reveal:n.lo);
    const replan=new Array(start[K+1]).fill(null);
    const fee=nodes.map(n=>rate*n.P);
    // stage h action: T or R fixed for every history; * = unrestricted.
    // Optional stop always available after the first sample.
    function layer(h,action,permitReplan=false){
      for(let i=start[h];i<start[h+1];i++){
        const n=nodes[i];
        const t=val[n.t]+val[n.tf],r=val[n.r]+val[n.rf];
        const take=(action==="T"?t:action==="R"?r:t>r?t:r)-fee[i];
        const stop=upper?n.hi:n.lo;
        let best=(h&&stop>take)?stop:take;
        if(permitReplan){
          if(replan[i]===null)throw Error("missing commitment value");
          if(replan[i]>best)best=replan[i];
        }
        val[i]=best;
      }
    }
    const tailAlternates=mode==="once"&&!upper;
    for(let h=H-1;h>=0;h--)layer(h,tailAlternates?(h%2?"R":"T"):"*");
    let root=val[0],firstWord="",suffixes=0,prefixes=0;
    if(mode!=="full"){
      const continuation=val.slice(0,start[K+L+1]);
      // Each history at exactly h0 is allowed its own entire suffix word.
      // For each word the maximum over its stop policy is taken by layer().
      function commit(h0){
        for(let i=start[h0+L];i<start[h0+L+1];i++)val[i]=continuation[i];
        function visit(h){
          if(h<h0){
            suffixes++;
            for(let i=start[h0];i<start[h0+1];i++){
              if(replan[i]===null||val[i]>replan[i])replan[i]=val[i];
            }
            return;
          }
          for(const a of ["T","R"]){layer(h,a);visit(h-1);}
        }
        visit(h0+L-1);
      }
      if(mode==="after"){
        // First at observations: FREE actions and early stops. Then commit.
        commit(at);
        for(let i=start[at];i<start[at+1];i++)val[i]=replan[i];
        for(let h=at-1;h>=0;h--)layer(h,"*");
        root=val[0];
      }else if(mode==="once"){
        // Upper: after K steps without a replan, free control. Lower: must
        // commit by K, then L chosen actions followed by a fixed alternation.
        for(let h=0;h<(upper?K:K+1);h++)commit(h);
        for(let i=start[K];i<start[K+1];i++)val[i]=upper?continuation[i]:replan[i];
        root=null;
        function visit(h,word){
          if(h<0){
            prefixes++;
            if(root===null||val[0]>root){root=val[0];firstWord=word;}
            return;
          }
          for(const a of ["T","R"]){layer(h,a,true);visit(h-1,a+word);}
        }
        visit(K-1,"");
        if(prefixes!==2**K)throw Error("prefix count");
      }else throw Error("unknown class");
      const expected=(mode==="after"?1:upper?K:K+1)*2**L;
      if(suffixes!==expected)throw Error("suffix count");
    }
    if(upper?root>=0n:root<=0n)throw Error("candidate sign did not pass");
    // Floating-point conversion affects display only.
    return {mode,upper,at,rate10k,score:Number(root)/Number(denom*S),firstWord,prefixes,suffixes};
  }
  return {H,K,L,states:nodes.length,checks:[
    bound("full",false,1343),bound("full",true,1344),
    bound("once",false,1319),bound("once",true,1334),
    bound("after",true,1293,2),bound("after",true,1303,3),bound("after",true,1310,4)
  ]};
}
console.log(JSON.stringify(certifyBranches(),null,2));
