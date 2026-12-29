"""Exact three-call tests for an unobserved task type. Python standard library."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

x = [F(i,20) for i in (1,10,19)]
d, s = (1,-2,1), (1,0,-1)
B = 10**20

def table(k, sign):
    return tuple(F(1,9) + sign*F((-d[i]*s[j],s[i]*d[j])[k],20)
                 for i,j in product(range(3),repeat=2))

A, a, C, c = [table(k,q) for k in (0,1) for q in (1,-1)]
avg = lambda p,q: tuple((u+v)/2 for u,v in zip(p,q))
P,Q = avg(A,C),avg(a,c)
for g in [A,a,C,c]:
    assert sum(g)==1 and min(g)>0
    assert all(sum(g[3*i:3*i+3])==sum(g[i::3])==F(1,3) for i in range(3))
    assert sum(g[3*i+j]*x[i]*x[j] for i,j in product(range(3),repeat=2))==F(1,4)
assert A[2]==C[2]==F(29,180) and a[2]==c[2]==F(11,180)
assert all(A[3*i+j]==C[3*(2-j)+2-i] and a[3*i+j]==c[3*(2-j)+2-i]
           for i,j in product(range(3),repeat=2))

@lru_cache(None)
def mass(g,h):
    z=0
    for i,j in product(range(3),repeat=2):
        w=g[3*i+j]
        for arm,y in h:
            p=x[(i,j)[arm]]
            w*=p if y else 1-p
        z+=w
    return z

@lru_cache(None)
def loglo(t):
    z=(t-1)/(t+1)
    assert abs(z)<=F(1,2) and B*2*F(1,2)**81/(81*F(3,4))<1
    v=2*sum(z**k/k for k in range(1,81,2))
    return F((v*B)//1-1,B)

def solve(pairs,fee,upper):
    # All prefixes until the third observation have identical laws.
    def rec(h):
        w=mass(A,h)
        assert all(mass(g,h)==w for g in (a,C,c))
        vals=[] if not h else [F(0)]
        for arm in (0,1):
            v=-fee*w
            for y in (0,1):
                u=h+((arm,y),)
                if len(u)<3:
                    v+=rec(u)
                else:
                    for p,q in pairs:
                        r=mass(p,u)
                        v+=r*(loglo(r/mass(q,u))+F(3*upper,B))/len(pairs)
            vals.append(v)
        return max(vals)
    return rec(())

def cert(pairs,number):
    r=F(number)
    error=F(1,10**14)
    assert solve(pairs,r-error,0)>0
    assert solve(pairs,r+error,1)<0
    return r

known=cert([(A,a)],'0.02146202717266853')
assert cert([(C,c)],str(known))==known
late=cert([(A,a),(C,c)],'0.01092996454951215')
safe=cert([(P,Q)],'0.00522478438168719')
def kl(p,q):
    return p*loglo(p/q)+(1-p)*loglo((1-p)/(1-q))
def mixed(r):
    delta=r*F(729,4600)
    return kl(F(1,2)+delta,F(1,2)-delta)
hi=kl(F(3029,10000),F(1571,10000))
assert abs(known-F(23,223)*mixed(1))<F(1,10**14)
assert abs(late-(23*mixed(1)+100*hi)/1046)<F(1,10**14)
assert abs(safe-F(23,223)*mixed(F(1,2)))<F(1,10**14)
print('Rates',*(float(t) for t in [known,late,safe]))
print('Relative losses',*(float(1-t/known) for t in [late,safe]))
# KL per paid call from known-sign labeled probes (A vs B).
bound=F(12,1000)
for p,q in ((A,C),(a,c),(C,A),(c,a)):
    assert solve([(p,q)],bound,1)<0
# 0.9 log(19) > .9 * 2.94 by log(19)=4 log(2)+log(19/16).
assert 4*loglo(F(2))+loglo(F(19,16))>F(294,100)
assert F(9,10)*F(294,100)/bound>220
assert 2*240*(F(729,9200)**2)>3
print('Calibration: >220 expected calls necessary at 5%, 240 discordances sufficient.')
