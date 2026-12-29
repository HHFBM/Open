"""Certify equal optimal directed information per label at three small sizes.

The observation is an exact binary label from a previously unread position.
The laws are known but their identity is not. There are no simulated trials.
Run with assertions enabled. All decisions use outward rational bounds.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

SCALE = 10**27


@lru_cache(None)
def log_bounds(x):
    """Enclose ln(x) for the likelihood ratios used here."""
    assert x > 0
    if x < 1:
        lo, hi = log_bounds(1/x)
        return -hi, -lo
    z = (x-1)/(x+1)
    assert 0 <= z <= F(1, 2)
    # Sum 64 terms of 2*atanh(z). Round each term down by < 1/SCALE.
    u, v = z.numerator, z.denominator
    a, b = u, v
    total = 0
    for j in range(1, 128, 2):
        total += (2*SCALE*a)//(j*b)
        a, b = a*u*u, b*v*v
    tail = 2*z**129/(129*(1-z*z))
    assert tail*SCALE < 1
    return F(total, SCALE), F(total+65, SCALE)


def law_pair(K):
    L = K.bit_length()-1
    assert K == 2**L
    a, b = [F(0)]*(K+1), [F(0)]*(K+1)
    for i in range(1, L+1):
        k = K >> i
        a[k] = F(1, 2 << i)
        b[k] = a[k]+F(3, 20*L)
    a[0], b[0] = 1-sum(a), 1-sum(b)
    assert a[0]-b[0] == F(3, 20) and b[0] > 0
    return a, b


def masses(w):
    """Mass of a particular ordered prefix of length n with h positives."""
    K = len(w)-1
    m = [None]*(K+1)
    m[K] = [x/comb(K, h) for h, x in enumerate(w)]
    for n in reversed(range(K)):
        m[n] = [x+y for x, y in zip(m[n+1], m[n+1][1:])]
    assert m[0][0] == 1
    return m


def certify(a, b, cap):
    K = len(a)-1
    p, q = masses(a), masses(b)
    jlo, jhi = [], []
    for row, alt in zip(p, q):
        assert all(bool(x) == bool(y) for x, y in zip(row, alt))
        js = []
        for x, y in zip(row, alt):
            lo, hi = log_bounds(x/y) if x else (0, 0)
            js.append((x*lo, x*hi))
        jlo.append([l for l, _ in js])
        jhi.append([u for _, u in js])

    def first_rate(t):
        # First hit at any step <= t, or t misses. These are all leaves.
        cost = sum(p[n][0] for n in range(t))
        return tuple((j[t][0]+sum(j[n][1] for n in range(1, t+1)))/cost
                     for j in (jlo, jhi))

    low, high = first_rate(cap)
    assert low > 0 and high-low < F(1, 10**22)
    vlo, vhi = [F(0)]*(K+1), [F(0)]*(K+1)
    margins, later = [], []
    # Pay the true first_rate(cap). Bound the unrestricted Bellman surplus
    # for every nonroot state, using unnormalized values per prefix.
    for n in range(K-1, 0, -1):
        nxtlo, nxthi = [], []
        for h, m in enumerate(p[n]):
            lo = (jlo[n+1][h]+jlo[n+1][h+1]-jhi[n][h]-high*m
                  +vlo[h]+vlo[h+1])
            hi = (jhi[n+1][h]+jhi[n+1][h+1]-jlo[n][h]-low*m
                  +vhi[h]+vhi[h+1])
            assert lo <= hi
            if h == 0 and n < cap:
                assert lo > 0
                margins.append(lo/m)
            if (h == 0 and n == cap) or (h == 1 and n <= cap):
                assert hi < 0
                margins.append(-hi/m)
            if h == 1 and n > cap:
                assert hi < 0 or lo > 0
                if lo > 0:
                    later.append(n)
            nxtlo.append(max(0, lo))
            nxthi.append(max(0, hi))
        vlo, vhi = nxtlo, nxthi
    # The optimal decisions after a forced initial read coincide with the
    # candidate on every reachable path. At the root its surplus is exactly
    # zero by definition of the price. This is an equality, not a tolerance.
    return low, high, min(margins), sorted(later), first_rate


def display(x):
    """Floor a nonnegative rational for display only."""
    assert x >= 0
    return "0." + str((10**12*x)//1).zfill(12)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    for K, forward, reverse in [(8, 7, 8), (16, 8, 11), (32, 8, 12)]:
        a, b = law_pair(K)
        fwd = certify(a, b, forward)
        rev = certify(b, a, reverse)
        for name, t, result in [("P/Q", forward, fwd), ("Q/P", reverse, rev)]:
            lo, hi, margin, active, _ = result
            assert display(lo) == display(hi)
            print(K, name, "cap", t, "rate", display(lo),
                  "gap >=", display(margin), "late continuation", active)
        back = rev[-1](forward)
        assert back[0] > fwd[1]
        assert display(back[0]) == display(back[1])
        print(K, "Q/P with P/Q cap", display(back[0]))
