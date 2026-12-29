"""Directed finite-tree comparison for shared-type reference groups.

Requires NumPy. No sampled histories. All decisions at group boundaries
use completed instances. The auxiliary type is shared within one group.
"""
from check_paid import F, trees, model
from collections import Counter, defaultdict
from math import lcm
from functools import lru_cache
import json

S=10**9
B=10**6
PRICE=1398170  # lower than the main-only optimum, in units of 1/S
BASE=F(51,50)
N=620

@lru_cache(None)
def hbounds(r):
    # At q=1/2 the terminal evidence is log(2/(1+r)).
    # Normalize the ratio exactly, then evaluate an outward-rounded
    # lower sum by atanh with a certified tail for 1 <= x <= 2.
    v=2/(1+F(r))
    n=0
    while v<1:
        v*=2
        n-=1
    while v>=2:
        v/=2
        n+=1
    def small(v):
        z=(v-1)/(v+1)
        assert 0<=z<=F(1,3)
        L=10**18
        a=(z*L)//1
        h=a
        r=0
        for k in range(1,41,2):
            r+=2*(h//k)
            h=(h*a*a)//(L*L)
        # Power error below 2k/L by induction and h/L <= z**k.
        # Each term loses under 6/L. The omitted tail is under 1/L.
        assert 2*L*F(1,3)**41/(41*(1-F(1,9)))<1
        return F(r,L),F(r+121,L)
    p,q=small(v)
    a,b=small(F(2))
    if n<0:
        a,b=b,a
    return ((p+n*a)*S)//1, -((-(q+n*b)*S)//1)

def unique():
    p=model(F(1,40),F(1,20))
    ratios=sorted({z[1]/z[0] for z in p.values()})
    controls={}
    for code,leaves,c,fixed in trees:
        d=Counter()
        for h in leaves:
            x,y=p[h][:2]
            d[y/x]+=x
        d[F(1)]+=1-sum(d.values())
        sig=tuple(d[v] for v in ratios)
        assert min(sig)>=0 and sum(sig)==sum(a*b for a,b in zip(sig,ratios))==1
        if sig not in controls or controls[sig][0]>c:
            controls[sig]=(c,code)
    return ratios,controls

def all_lengths(rs,actions):
    import numpy as np
    # Value = maximum expected terminal h minus price times the number
    # of calls. It is convex and decreasing in the current Q/P ratio r.
    # Fixed number of remaining instances. Tree can change after each one.
    length=2*N+1
    max_len=496
    assert hbounds(0)[1] < PRICE*max_len
    den=lcm(*(x.denominator for row in actions for x in row),
            *(c.denominator for c,_ in actions.values()))
    mat=np.array([[int(den*p) for p in row] for row in actions],dtype=np.int64)
    cost=np.array([int(c*den)*PRICE for c,w in actions.values()],dtype=np.int64)
    assert (mat.sum(axis=1)==den).all()
    # bound the extra KL per scene by log(max P/Q) < 0.4
    assert min(rs)>F(7,10) and 1+F(2,5)+F(2,5)**2/2>F(10,7)
    inds=[]
    parts=[]
    for r in rs:
        j=0
        while BASE**j>r:
            j-=1
        while BASE**(j+1)<=r:
            j+=1
        w=(r/BASE**j-1)/(BASE-1)
        assert 0<=w<1
        inds.append(np.arange(length,dtype=np.int64)+j)
        parts.append((w*B)//1)
    idx=np.array(inds)
    rem=np.array(parts,dtype=np.int64)[:,None]
    x=np.minimum(np.maximum(idx,0),length-2)
    valid_lo=idx<0
    valid_hi=idx>=length-1
    V=np.array([hbounds(BASE**j)[1] for j in range(-N,N+1)],dtype=np.int64)
    cap=hbounds(0)[1]
    right=int(V[-1])
    assert max(500*S*B, 500*S*den)<2**62
    results=[]
    for n in range(1,max_len):
        assert int(abs(V).max())<220*S
        # Floor interpolation weight keeps an upper bound because the
        # true value decreases. The sampled upper array need not decrease.
        U=((B-rem)*V[x]+rem*V[x+1]+B-1)//B
        U[valid_lo]=cap-(n-1)*PRICE
        U[valid_hi]=right+(n-1)*(S*2//5)
        assert int(abs(U).max())<220*S
        V=((mat @ U)-cost[:,None]+den-1).max(axis=0)//den
        results.append(int(V[N]))
    assert max(results)<0
    return dict(tree_laws=len(actions),den=den,all_m_through=max_len-1,
                max_net_upper=max(results)/S,
                argmax=results.index(max(results))+1,
                price=PRICE/S,tail_upper_at_496=(cap-PRICE*max_len)/S)

def short_witness(rs,actions):
    # Optimize at a price strictly above the main bottleneck.
    price=1399000
    @lru_cache(None)
    def best(r,n):
        stop=F(hbounds(r)[0])
        if not n:
            return stop
        u=[best(r*w,n-1) for w in rs]
        return max(stop,max(sum(x*y for x,y in zip(row,u))-c*price
                            for row,(c,_) in actions.items()))
    val=best(F(1),2)
    assert val>0
    return {"price":price/S,"net_lower":float(val/S)}

def rule(m):
    # TT and only if discordant one R. Discard the group when P/Q>1
    # or when m instances have been used. Ties remain in the group.
    u=F(1,2)-F(3,4)*F(729,4600)
    v=F(1,2)+F(1,4)*F(729,4600)
    mass={(0,0):F(1)}
    p=F(23,100)
    days=F(0)
    score=F(0)
    tot=F(0)
    for i in range(m+1):
        nxt=defaultdict(F)
        for (a,b),w in mass.items():
            r=(v/u)**a*((1-v)/(1-u))**b
            if r<1 or i==m:
                score+=w*hbounds(r)[0]
                tot+=w
                continue
            days+=w
            nxt[a,b]+=w*(1-p)
            nxt[a+1,b]+=w*p*u
            nxt[a,b+1]+=w*p*(1-u)
        mass=nxt
    assert tot==1
    calls=days*(2+p)
    k=score/(calls*S)
    # Feasible primary tree TT_R__RR__R__ at its pair rounded down;
    # upper bound for main alone rounded up. See check_paid.py.
    I,J,upper=F(5772237,S),F(1398171,S),F(1398172,S)
    r=I*k/(I-J+k)
    return dict(m=m,call_mean=float(calls),kl_lower=float(k),joint_lower=float(r),
                saving_lower=float(max(0,1-upper/r)))

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    ratios,acts=unique()
    out={"fixed":all_lengths(ratios,acts),"two":short_witness(ratios,acts),
         "simple":[rule(n) for n in (1,2,4,5,8,16,32,64,100)]}
    assert out["simple"][-2]["saving_lower"]>.21
    print(json.dumps(out,indent=2))
