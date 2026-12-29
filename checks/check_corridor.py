"""Controlled corridor diagnostic. Exact tree and directed interval checks.

Independent instances, at most three trials on each, one trial per call.
No searches, trajectory samples or learned models are used. The reference
source is guaranteed good by construction. Its sign is not inferred.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from check_paid import best, term, S as TS, ERR
from check_regroup import hbounds, S

P=(F(3,4),F(9,10))
W=(F(13,20),F(7,20))
ZERO=F(0)
N=1024

def leaf(world,k,i):
    p=P[world%2]
    a=W[world//2]
    def val(s):
        return s**i*(1-s)**(k-i)
    return a*val(p)+(1-a)*val(p-F(1,2))

def main_rows(world):
    def rec(k,i):
        x=leaf(world,k,i)
        a,b=(F(term(x,leaf(world^j,k,i)),TS) for j in (2,3))
        if k:
            yield a,b,ZERO,"_"
        if k<3:
            for t,u in product(rec(k+1,i),rec(k+1,i+1)):
                yield t[0]+u[0],t[1]+u[1],x+t[2]+u[2],"R"+t[3]+u[3]
    out=[(max(ZERO,i/c),max(ZERO,j/c),n) for i,j,c,n in rec(0,0)]
    assert len(out)==25
    return out

@lru_cache(None)
def bounds(t,k,i):
    # type A is .75 vs .90, B reverses that ratio.
    r=F((2**k)*(3**i),5**k)
    return hbounds(1/r if t else r)

def fixed(t):
    # m declared maps per group. Each map permits one to three R calls,
    # optimized after observing the complete prior history of that group.
    p=P[t]
    n,d=p.numerator,p.denominator
    lim=40
    h=[[bounds(t,k,i) for i in range(k+1)] for k in range(3*lim+1)]
    def score(price,up):
        # prices and values scaled by S. Up uses ceil, down floor.
        v=[[s[up] for s in row] for row in h]
        def go(x,pre):
            out=[]
            for k in range(len(x)-1):
                row=x[k+1]
                a=[((d-n)*row[j]+n*row[j+1]+up*(d-1))//d-price
                   for j in range(k+1)]
                if pre is not None:
                    a=[max(y,z) for y,z in zip(a,pre[k])]
                out.append(a)
            return out
        scores=[]
        for _ in range(lim):
            v=go(go(go(v,v),v),None)
            scores.append(v[0][0])
        return max(scores),scores.index(max(scores))+1
    lo,hi=0,S
    while hi-lo>20:
        price=(lo+hi)//2
        if score(price,False)[0]>=0:
            lo=price
        elif score(price,True)[0]<0:
            hi=price
        else:
            # Allow the sum of at most 120 per-step rounding losses.
            lo,hi=price-150,price+150
            break
    lb,m=score(lo,False)
    ub,_=score(hi,True)
    assert lb>=0 and ub<0 and (lim+1)*lo>hbounds(0)[1]
    return F(lo,S),F(hi,S),m

def simple(t):
    # Keep querying while Q/P > 1 and stop after at most N calls.
    # A new map may be used for each call since p is constant in a group.
    a,b=P[t].numerator,P[t].denominator
    total=days=low=high=0
    w=[1]
    for k in range(1,N+1):
        w=[(b-a)*x+a*y for x,y in zip(w+[0],[0]+w)]
        total*=b
        days*=b
        low*=b
        high*=b
        cut=5**k
        num=2**k
        for i,mass in enumerate(w):
            if mass and (k==N or (num>=cut if t else num<=cut)):
                l,u=bounds(t,k,i)
                low+=mass*l
                high+=mass*u
                total+=mass
                days+=k*mass
                w[i]=0
            num*=3
    assert total==b**N and days>=total
    # log(1+r)<=sqrt(r), E_P sqrt(Q/P) per query below .98.
    assert F(8216,10000)**2>F(27,40) and F(1582,10000)**2>F(1,40)
    assert F(8216+1582,10000)<F(98,100)
    return F(low,days*S),F(high,days*S)+F(98,100)**N,F(days,total),F(low,total*S)

def joined(main,ref):
    return best(main+[(ZERO,ref,"source")])[0]

def interval(main,low,high):
    return [float(joined(main,low)),float(joined(main,high)+ERR)]

def run():
    for k in range(1,3):
        assert all(leaf(0,k,i)==leaf(3,k,i) for i in range(k+1))
    assert leaf(0,3,3)==F(2796875,10**7) and leaf(3,3,3)==F(29675,10**5)
    data=[]
    for t in range(2):
        world=3*t
        m=main_rows(world)
        u=best(m)[0]
        assert max(r[1] for r in m)==u
        flo,fhi,width=fixed(t)
        rlo,rhi,c,h=simple(t)
        assert rlo>fhi
        first=F(term(P[t],sum(P)/2)+term(1-P[t],1-sum(P)/2),TS)
        # Auxiliary setup budget, expressed in complete test-call units:
        # any positive gain requires g < log(2)/u - 1. The displayed
        # capped rule is sufficient for g < h/u - c.
        gain_first=first/(u+ERR)-1
        gain_thr=h/(u+ERR)-c
        no_gain=F(hbounds(0)[1],S)/u-1
        plain=interval(m,ZERO,ZERO)
        once=interval(m,first,first+ERR)
        opt=interval(m,rlo,rhi)
        block=interval(m,flo,fhi)
        data.append(dict(world=["A+","B-"][t],main=plain,once=once,
                         fixed_map_bound=block,witness_width=width,
                         threshold=opt,simple_call_mean=float(c),
                         threshold_over_fixed_min=1-block[1]/opt[0],
                         setup_one_sufficient_below=float(gain_first),
                         setup_rule_sufficient_below=float(gain_thr),
                         setup_impossible_above=float(no_gain)))
    for w in [1,2]:
        m=main_rows(w)
        assert best(m)[0]==max(z[0] for z in m)
    return data

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    print(json.dumps(run(),indent=2))
