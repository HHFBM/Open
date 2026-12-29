"""Information per distinct query on matched noisy-policy benchmark populations.

The calculation gives an easier oracle every true queried label. The oracle
may stop adaptively. No sampled data, learner outputs, or simulated trials.
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from math import comb, prod

getcontext().prec = 60
K = 32
LEFT = {0: 45, 1: 64, 8: 40, 16: 1}
RIGHT = {2: 128, 4: 20, 32: 2}


def dec(x):
    return D(x.numerator)/D(x.denominator)


def divergence(p, q):
    assert (p == 0) == (q == 0) and (p == 1) == (q == 1)
    if p == q:
        return D(0)
    return sum(dec(a)*dec(a/b).ln() for a, b in [(p, q), (1-p, 1-q)])


def prefix_law(mix):
    # Probability of each specific ordered sequence, not the histogram mass.
    weights = {k: ((1-mix)*LEFT.get(k, 0)+mix*RIGHT.get(k, 0))/150
               for k in set(LEFT) | set(RIGHT)}
    ans = {}
    for t in range(K+1):
        for h in range(t+1):
            ans[t, h] = sum(w*comb(K-t, k-h)/comb(K, k)
                            for k, w in weights.items() if h <= k <= K-t+h)
        assert sum(comb(t, h)*ans[t, h] for h in range(t+1)) == 1
    return ans


def table(p, q):
    rows = []
    for t in range(K):
        row = []
        for h in range(t+1):
            if not p[t, h]:
                assert not q[t, h]
                row.append((D(0), D(0)))
                continue
            pi = p[t+1, h+1]/p[t, h]
            qi = q[t+1, h+1]/q[t, h]
            assert p[t+1, h]+p[t+1, h+1] == p[t, h]
            row.append((dec(pi), divergence(pi, qi)))
        rows.append(row)
    return rows


def rate(rows, width):
    def surplus(price):
        vals = [D(0)]*(width+1)
        for t in reversed(range(width)):
            vals = [max(D(0), gain-price+vals[h]+pi*(vals[h+1]-vals[h]))
                    for h, (pi, gain) in enumerate(rows[t])]
        return vals[0]
    lo, hi = D(0), D(1)
    if surplus(lo) == 0:
        return lo
    while surplus(hi) > 0:
        hi *= 2
    for _ in range(112):
        mid = (lo+hi)/2
        if surplus(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


def equal_coverage_control():
    # A separate test changes the inverse multiplicity, keeping the first
    # two factorial moments and coverage fixed.
    support = (1, 8, 16, 32)
    w = {k: F(1, prod(k-j for j in support if k != j)) for k in support}
    mass = sum(x for x in w.values() if x > 0)
    for i in range(3):
        assert sum(x*k**i for k, x in w.items()) == 0
    a, b = [sum(abs(x)*K/k for k, x in w.items() if s*x > 0)/mass
            for s in (1, -1)]
    assert a != b
    print("equal coverage, different inverse multiplicities", a, b)


def main():
    for law in (LEFT, RIGHT):
        assert sum(law.values()) == 150
        assert sum(k*w for k, w in law.items()) == 400
        assert sum(k*(k-1)*w for k, w in law.items()) == 2480
        assert sum(F(K*w, k) for k, w in law.items() if k) == 2210
    equal_coverage_control()
    p, q = prefix_law(F(1, 4)), prefix_law(F(3, 4))
    assert all(p[t, h] == q[t, h] for t in range(3) for h in range(t+1))
    assert p[3, 3] != q[3, 3]
    print("cap  forward rate  reverse rate  necessary distinct queries (forward)")
    left, right = table(p, q), table(q, p)
    risk = divergence(F(19, 20), F(1, 20))
    prev = D(0)
    for width in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        u, v = rate(left, width), rate(right, width)
        assert u >= prev and (u == 0) == (width <= 2)
        print(width, round(u, 9), round(v, 9), round(risk/u, 4) if u else "impossible")
        prev = u
    print("Decimal approximations are diagnostics, not directed rounding certificates.")


if __name__ == "__main__":
    main()
