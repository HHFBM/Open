"""Exact sanity checks for the truncation and calendar bounds. No trials."""
from fractions import Fraction as F
from pathlib import Path
from json import loads, dumps

ROOT = Path(__file__).resolve().parent


def logbox(x, terms=90):
    """For rational x >= 1, bound log(x) by the atanh series."""
    assert x >= 1
    t = (x-1)/(x+1)
    lo = 2*sum((t**(2*i+1)/(2*i+1) for i in range(terms)), F(0))
    hi = lo + 2*t**(2*terms+1)/(2*terms+1)/(1-t*t)
    return lo,hi


def check_cap():
    # b = log(81), using 4 log(3), u=b*81/80, B=u-1-log u.
    a,z = logbox(F(3))
    ulo,uhi = 4*a*81/80,4*z*81/80
    # Enclose u without raising very large rational powers.
    assert F(4449,1000) < ulo < uhi < F(4450,1000)
    a2,z2 = logbox(F(4449,1000))[0],logbox(F(4450,1000))[1]
    assert F(1956,1000) < ulo-1-z2 and uhi-1-a2 < F(1957,1000)
    assert uhi - 1 - a2 < 2
    return F(2)


def sharp(m, p):
    # In the clock-dependent erasure example all policies before reveal
    # reduce to deterministic stopping dates, plus mixtures of those dates.
    q = 1-p
    def cost(t):
        return sum((q**i for i in range(t)), F(0))
    for n in range(1,m+1):
        assert (1-q**n)/cost(n)==p
    unbounded=1/cost(m+1)
    assert unbounded==p/(1-q**(m+1))
    for n in range(m+1):
        assert 1==p*cost(n)+q**n
        assert cost(n+1)==q*cost(n)+1
    return unbounded


def main():
    cap=check_cap()
    cert=loads((ROOT/'deadline_certificate.json').read_text(encoding='utf-8-sig'))
    claim=cert['lower'][5]
    assert cert['H']==54 and claim['passed'] and claim['d']==5
    assert claim['upper'] is False and F(str(claim['price']))==F(13197,100000)
    # This file uses the positive witness. It does not verify the tree again.
    c=F(str(claim['price']))
    q=1-c/cap
    results=[]
    for div in (20,50,100,1000,10000):
        eps=F(1,div)
        n=0
        while q**(n+1)>eps:
            n+=1
        assert q**(n+1)<=eps<q**n
        # The witness is feasible for truncation at n>=54 or deadline k>=5.
        results.append(dict(relative_loss=float(eps),sufficient_horizon=max(54,n),
                            sufficient_lock_deadline=max(5,n-2),
                            geometric_term=float(q**(n+1))))
    count=0
    for m in range(1,24):
        for p in (F(1,99),F(1,3),F(1,2),F(3,4),F(99,100)):
            sharp(m,p)
            count+=1
    assert sharp(3,F(1,3))==F(27,65)
    # Delayed revelation at m+1. r_m=0, r=B/(m+1).
    for m in range(1,24):
        assert F(1,m+1)*sum((F(1) for i in range(m+1)),F(0))==1
    print(dumps(dict(method='exact rational arithmetic',uses_witness='deadline_certificate.json',
                     b_cap=int(cap),witness_rate=float(c),bounds=results,
                     sharp_erasure_instances=count,zero_rate_limit_checks=23,
                     caution='sufficient bounds, no new empirical measurements'),indent=2))


if __name__=='__main__':
    main()
