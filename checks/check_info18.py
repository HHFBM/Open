"""Deterministic information inequalities. No samples or policy runs."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from math import comb

getcontext().prec = 65
ONE = D(1)
F1, G1 = {0: 3, 1: 4, 8: 2}, {2: 8, 4: 1}
F2, G2 = {0: 45, 1: 64, 8: 40, 16: 1}, {2: 128, 4: 20, 32: 2}


def dec(x):
    return D(x.numerator) / D(x.denominator)


def phi(a, b):
    if a == b:
        return D(0)
    return a * (a / b).ln() - a + b


def kl(a, b):
    return phi(a, b) + phi(1-a, 1-b)


def pattern(K, B, law):
    return [sum((F(w * comb(K-B, k-h), comb(K, k) * sum(law.values()))
                 for k, w in law.items() if h <= k <= K-B+h), F(0))
            for h in range(B+1)]


def info(K, B, left, right, u, v):
    f, g = pattern(K, B, left), pattern(K, B, right)
    assert sum(comb(B,h)*x for h,x in enumerate(f)) == 1
    assert sum(comb(B,h)*x for h,x in enumerate(g)) == 1
    p, q = [[(1-z)*x + z*y for x,y in zip(f,g)] for z in (u,v)]
    assert 0 < min(p[0],q[0])
    c = D(2)/3 * (1 + 1/dec(min(p[0],q[0])))
    weighted = sum(comb(B-1,h-1) * phi(dec(p[h]),dec(q[h]))
                   for h in range(1,B+1))
    ratios = [dec(a/b) for a,b in zip(p,q) if b]
    r = (max(ratios)/min(ratios)).sqrt()
    return c * weighted / dec(p[0]), (r-1)/(r+1)


def main():
    risk = kl(D('.95'),D('.05'))
    print('d K B u v anchor_coeff TV | cost .10 .05 .02 | winner')
    for d,left,right,grid in [
            (1,F1,G1,{8:(1,2,4,8),16:(2,4,8,16)}),
            (2,F2,G2,{32:(2,3,4,6,8,12,16,24,32),64:(3,4,8,16,32,64),
                      128:(3,4,8,16,32,64,128)})]:
        for j in (-1,*range(d+1)):
            def moment(law):
                return sum(F(w)*F(k)**j for k,w in law.items()
                           if k or j >= 0)/sum(law.values())
            assert moment(left) == moment(right)
        for K, widths in grid.items():
            for B in widths:
                for u in [F(1,4), F(3,4), F(3,10)]:
                    v = 1-u
                    gap = abs(v-u) * F(left[0],sum(left.values()))
                    assert gap > F(1,10)
                    anchor,tv = info(K,B,left,right,u,v)
                    assert (anchor == tv == 0) == (B <= d)
                    if not anchor:
                        print(d,K,B,u,v,'impossible')
                        continue
                    costs, winner = [], ''
                    for gamma in map(D, ('.10','.05','.02')):
                        lo,hi = D('.6')-gamma, D('.6')+gamma
                        jump = 2*gamma*tv
                        chain = max(kl(lo,lo+jump),kl(hi,hi-jump))
                        noise = kl(lo,hi)*anchor
                        costs.append(round(risk / min(chain, noise), 2))
                        winner += 'A' if noise <= chain else 'C'
                    print(d,K,B,u,v,round(anchor,9),round(tv,6),'|',
                          *costs,'|',winner)


if __name__ == '__main__':
    main()
