"""Frozen acquisitions with stopping optimized by a rounded endpoint score on a quantized likelihood menu.
No training, random samples, or simulator. All branches may change action at each bit.
Bound endpoint errors separately from the uniform high and low class upper bounds.
"""

from functools import lru_cache
import numpy as np
from check_fusion import Family
H=10
K=2**30
F=Family(H)
G=128
g=np.arange(G+1,dtype=np.int64)
h=G-g
D=F.D
W=2**25
assert (W+2**H)*K*G<2**63
ids={};todo=[]
def build(idx,t=0):
    p,q,n,stage,kids,*_=F.nodes[idx]
    key=p,q,n,t,tuple((build_cached(l,t+(j==0)),build_cached(r,t+(j==0))) for j,(l,r) in enumerate(kids))
    if key not in ids:
        ids[key]=len(todo);todo.append(key)
    return ids[key]
build_cached=lru_cache(None)(build)
root=build_cached(F.start)
assert root==len(todo)-1
def up(x):return (W*x+D-1)//D
def down(x):return W*x//D
params=[]
for p,q,n,t,ch in todo:
    x=p*g;y=q*h
    near=(G*x+(x+y)//2)//(x+y)
    a=(9*p-q)//8;c=(9*q-p)//8
    assert 8*a==9*p-q and 8*c==9*q-p
    z=x.astype(float)/(x+y)
    entropy=-(x*np.log2(np.maximum(z,1e-300))+y*np.log2(np.maximum(1-z,1e-300)))/(D*G)
    params.append((near,np.array([up(p),up(q),up(a),up(c),down(p),down(q)],dtype=np.int64)[:,None],entropy))
def selector(kind):
    # Conditional entropy times prefix mass. At horizon k use optimal
    # information acquisition for the remaining k-1 probes before replanning.
    decisions=[];prev=[x[2] for x in params]
    for k in range(1,4 if kind=='ig3' else 2):
        cur=[];choose=[]
        for i,(p,q,n,t,ch) in enumerate(todo):
            if not ch:
                cur.append(prev[i]);choose.append(None);continue
            val=[prev[l]+prev[r] for l,r in ch]
            if kind=='var':
                # maximize predictive Bernoulli variance, equivalently minimize
                # absolute difference in child probabilities
                val=[np.abs((todo[l][0]-todo[r][0])*g+(todo[l][1]-todo[r][1])*h).astype(float) for l,r in ch]
            tie=2*t<=n # less visited, then T
            tol=np.maximum(abs(val[0]),abs(val[1]))*1.e-12 if kind!='var' else 0
            use=np.where(abs(val[0]-val[1])<=tol,tie,val[0]<val[1])
            cur.append(np.where(use,val[0],val[1]));choose.append(use)
        prev=cur;decisions.append(choose)
    return decisions
def sweep(kind):
    # entry rows: P,Q upper, high,low uniform upper, P,Q lower
    ds=selector(kind)
    start=np.vstack(((g<=h)*K,(g>h)*K)).astype(np.int64)
    future=[start[[0,1,0,1,0,1]]]
    for B in range(1,65):
        L=min(H,B)
        table=[]
        for i,(_,_,n,_,ch) in enumerate(todo):
            if n>L:
                table.append(None)
                continue
            if n:
                idx,sc,_=params[i]
                v=future[B-n][:,idx]
                # P,Q for the endpoint score, then P,Q,A,C for the class
                # envelope with the same continuation, then P,Q rounded down.
                stop=v[[0,1,2,3,2,3,4,5]]*sc[[0,1,0,1,2,3,4,5]]
            if n<L:
                first,second=[table[l]+table[r] for l,r in ch]
                depth=min(3,L-n) if kind=='ig3' else 1
                act=np.where(ds[depth-1][i],first,second)
                if n:
                    leave=(stop[0]-act[0])*g+(stop[1]-act[1])*h<=0
                    act=np.where(leave,stop,act)
            else:
                act=stop
            table.append(act)
        a=table[root]
        b=np.empty((6,G+1),dtype=np.int64)
        b[:2]=(a[:2]+W-1)//W
        b[2:4]=(np.maximum(a[2:4],a[4:6])+W-1)//W
        b[4:]=a[6:]//W
        guess=(b[0]-start[0])*g+(b[1]-start[1])*h>=0
        b[:,guess]=future[0][:,guess]
        b=np.minimum(b,K)
        assert (b[4:]<=b[:2]).all() and (b[:2]<=b[2:4]).all()
        future.append(b)
        v=b[:,G//2]
        yield B,int(v[4]+v[5]),int(v[0]+v[1]),int(v[2]+v[3])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    print('budget, endpoint lower, endpoint upper, class upper, denominator',2*K)
    for rule in ('var','ig1','ig3'):
        rows=list(sweep(rule))
        for row in rows:
            if 41<=row[0]<=45:print(rule,*row)
        print(rule,'first certified',min(b for b,l,u,a in rows if 20*a<=2*K))
