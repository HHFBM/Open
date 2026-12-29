"use strict";
// Free-evidence-optimal plans with the fewest worst-path order revisions.
// Does not generate outcomes. Run with node check_compile.cjs.
function study(H,mid=10) {
  const scale=10n**32n,ERR=164n, D=30n*20n**BigInt(H);
  const must=(ok,msg)=>{if(!ok) throw new Error(msg)};
  must(H<=60&&H>=3,"horizon");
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
  const gcd=(a,b)=>b?gcd(b,a%b):a;
  function vector(z){
    if(z.vec)return z.vec;
    const v=new Map();
    if(z.stop){
      let {p,q}=z.stop;
      if(p!==q){
        let s=p;if(p<q){[p,q]=[q,p];s=-s;}
        const g=gcd(p,q);v.set(String(p/g)+"/"+String(q/g),s);
      }
    } else if(z.kids){
      for(const kid of z.kids)for(const [x,y] of vector(kid))v.set(x,(v.get(x)||0n)+y);
    }
    return z.vec=v;
  }
  let ties=0;
  const zero={lo:0n,N:0n,mass:0n};
  let price={lo:0n,N:1n,mass:0n};
  function compare(x,y){
    // Each lower log enclosure loses at most ERR per unit of path mass.
    const a=price.N,b=y.N-x.N;
    const diff=a*(x.lo-y.lo)+b*price.lo;
    const err=ERR*(a*(x.mass+y.mass)+(b<0n?-b:b)*price.mass);
    if(diff>err)return 1;
    if(diff< -err)return -1;
    const v=new Map();
    for(const [z,k] of [[x,a],[y,-a],[price,b]]){
      if(k===0n)continue;
      for(const [t,y0] of vector(z))v.set(t,(v.get(t)||0n)+k*y0);
    }
    must([...v.values()].every(t=>t===0n),"ambiguous sign, increase precision");
    ties++;
    return 0;
  }
  let iterations=0;
  while(true){
    must(++iterations<=25,"iteration limit");
    for(const n of order){
      const opts=n.h?[{N:0n,lo:n.lo,mass:n.p,stop:n,action:-1}]:[];
      if(n.next)for(let a=0;a<2;a++){
        const [x,y]=n.next[a].map(v=>v.best);
        opts.push({N:x.N+y.N+n.p,lo:x.lo+y.lo,mass:n.p,kids:[x,y],action:a});
      }
      n.best=opts.reduce((x,y)=>compare(x,y)<0?y:x);
      n.choices=opts.filter(z=>z===n.best||compare(z,n.best)===0).map(z=>z.action);
    }
    const sign=compare(root.best,zero);
    if(!sign)break;
    must(sign>0,"negative update");
    price=root.best;
  }
  // Ordered reduced binary decision diagrams. 0 rejects and 1 accepts.
  const graph=[{d:H},{d:H}],unique=new Map(),memo=new Map();
  function make(d,t,r){
    if(t===r)return t;
    const key=d+","+t+","+r;
    if(unique.has(key))return unique.get(key);
    const i=graph.length;unique.set(key,i);graph.push({d,kids:[t,r]});return i;
  }
  function edge(i,d,a){
    const v=graph[i];must(v.d>=d,"ordering");
    return v.d===d?v.kids[a]:i;
  }
  function both(i,j){
    if(i===0||j===0)return 0;
    if(i===j||j===1)return i;
    if(i===1)return j;
    if(i>j)[i,j]=[j,i];
    const key=i+","+j;
    if(memo.has(key))return memo.get(key);
    const d=Math.min(graph[i].d,graph[j].d);
    const value=make(d,...[0,1].map(a=>both(edge(i,d,a),edge(j,d,a))));
    memo.set(key,value);return value;
  }
  const accept=(node,word,d)=>{
    while(node>=2){
      const j=graph[node].d;
      must(j>=d,"bad order");
      node=graph[node].kids[(word>>(H-1-j))&1];
    }
    return node===1;
  };
  const first=i=>{
    let s="";
    for(let d=0;d<H;d++){
      const a=edge(i,d,0)===0?1:0;
      s+="TR"[a];i=edge(i,d,a);
    }
    must(i===1,"witness");return s;
  };
  const decisions=(n,policy)=>policy===0?n.choices:[policy===1?n.choices[0]:n.choices.at(-1)];
  let checked=0;
  function compile(policy){
    let promotions=0;
    for(const n of order){
      const acts=decisions(n,policy);
      if(acts.includes(-1)){n.k=0;n.set=1;}
      else{
        const floor=Math.min(...acts.map(a=>Math.max(...n.next[a].map(x=>x.k))));
        function compatible(b){
          const result=[0,0];
          for(const a of acts){
            const [i,j]=n.next[a].map(x=>x.k>b?0:x.k<b?1:x.set);
            result[a]=both(i,j);
          }
          return make(n.h,...result);
        }
        n.k=floor;
        n.set=compatible(n.k);
        if(!n.set){n.set=compatible(++n.k);promotions++;}
        must(n.set!==0,"no feasible suffix");
      }
      if(H<=10&&policy===0){
        // Independent exhaustive check: for each inherited word compare
        // following it and discarding it once before choosing any new word.
        const nr=1<<(H-n.h),half=nr>>>1;
        const follow=Array.from({length:nr},(_,z)=>{
          if(acts.includes(-1))return 0;
          const a=z>=half?1:0;
          if(!acts.includes(a))return H+1;
          const tail=z%half;
          return Math.max(...n.next[a].map(x=>x.costs[tail]));
        });
        const minimum=Math.min(...follow);
        must(minimum===n.k,"minimum mismatch");
        n.costs=follow.map((v,z)=>{
          checked++;
          must(accept(n.set,z,n.h)===(v===minimum),"language mismatch");
          return Math.min(v,minimum+1);
        });
      }
    }
    return {edits:root.k,initial:first(root.set),promotions};
  }
  const flexible=compile(0),diagramSize=graph.length-2;
  // Replay the chosen plan over every positive probability outcome.
  // Equal states with identical pending plans and budgets share the check.
  const seen=new Map();
  function select(i,d){
    let s="";
    for(;d<H;d++){
      const a=edge(i,d,0)===0?1:0;
      s+="TR"[a];i=edge(i,d,a);
    }
    must(i===1,"suffix construction");return s;
  }
  function replay(n,plan,b){
    const key=n.id+"/"+plan+"/"+b;
    if(seen.has(key))return seen.get(key);
    must(n.k<=b,"budget");
    if(n.choices.includes(-1))return 0;
    // When slack exists, spend a revision at this node. At tight nodes
    // the inherited suffix belongs to the optimal language.
    let paid=0;
    if(n.k<b){const alt=select(n.set,n.h);paid=Number(alt!==plan);plan=alt;b=n.k;}
    const a="TR".indexOf(plan[0]);
    must(n.choices.includes(a),"not a free optimum");
    const cost=paid+Math.max(...n.next[a].map(y=>replay(y,plan.slice(1),b)));
    seen.set(key,cost);return cost;
  }
  must(replay(root,flexible.initial,flexible.edits)===flexible.edits,"replay");
  const firstTie=compile(1).edits,lastTie=compile(2).edits;
  must(flexible.edits<=Math.min(firstTie,lastTie),"tie order");
  return {H,mid,rate:Number(price.lo)/Number(price.N*scale),states:nodes.size,
    diagramSize,replayStates:seen.size,checked,iterations,ties,flexible,firstTie,lastTie};
}
function checks(){
  const results=[];
  for(const m of [8,10,12])for(const h of [3,4,5,6,7,8,9,10,12,16,20]){
    const row=study(h,m);
    if(m===10&&h===6 && (row.flexible.edits!==2 || row.firstTie!==3 || row.lastTie!==3))
      throw Error("six-trial regression");
    results.push(row);
  }
  for(const h of [3,4,5,6,7,8,9,10,12,16,20]){
    const [x,y,z]=results.filter(a=>a.H===h);
    if(x.flexible.edits!==z.flexible.edits || x.firstTie!==z.lastTie ||
       x.lastTie!==z.firstTie)throw Error("reflection");
  }
  const nominal=results.filter(x=>x.mid===10);
  return {results,exhaustiveChecks:results.reduce((n,v)=>n+v.checked,0),
          nominalWorstRevisions:nominal.map(x=>x.flexible.edits)};
}
if(typeof module!=="undefined"&&require.main===module)
  console.log(JSON.stringify(process.argv[2]?study(Number(process.argv[2])):checks(),null,2));
