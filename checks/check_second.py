"""Integer interval certificate for two known multiplicity laws.

An exact-label benchmark. Every position queried is a distinct candidate.
One policy pays a batch in full and can request another only after all misses.
A stronger oracle pays up to the first hit and gets the rest of that batch
free. The competing sequential policy makes at most two hits in each row.
No trials are drawn. Python standard library only.
"""
from fractions import Fraction as F
from math import comb, lcm

S = 10**18
ERR = 1024


def log_approx(x, y):
    # |z| <= 1/8. Use 8 terms of the atanh series. Its omitted tail is
    # at most 2*(1/8)^17/(17*(1-1/64)) < 54/S.
    # Each fixed-point power has error < 2/S by induction, since the
    # multiplier error is < 1/S and the exact multiplier is <= 1/8.
    # Each of eight floored summands adds < 1/S in addition to input error.
    assert x > 0 and y > 0 and 8*abs(x-y) <= x+y
    if x == y:
        return 0
    t = S*abs(x-y)//(x+y)
    u, total = t, 0
    for j in range(1, 16, 2):
        total += 2*u//j
        u = (u*t//S)*t//S
    return total if x > y else -total


def log_interval(x, y):
    # Exact, slower series with a rational remainder for the risk thresholds.
    t = F(x-y, x+y)
    assert 0 <= t < 1
    low = sum(2*t**k/k for k in range(1, 512, 2))
    return low, low+2*t**513/(513*(1-t*t))


def certify(K, rate1, relaxed, rate2):
    # All pattern masses share a fixed denominator and need no floating point.
    L = K.bit_length()-1
    assert K == 2**L
    masses, alt = {}, {}
    for i in range(1, L+1):
        k = K >> i
        masses[k] = F(1, 2 << i)
        alt[k] = masses[k]+F(3, 8*K*L)
    masses[0] = 1-sum(masses.values())
    alt[0] = 1-sum(alt.values())
    assert masses[0]-alt[0] == F(3, 8*K)
    a = {k: x/comb(K, k) for k, x in masses.items()}
    b = {k: x/comb(K, k) for k, x in alt.items()}
    den = lcm(*(x.denominator for x in [*a.values(), *b.values()]))
    p = [int(den*a.get(k, 0)) for k in range(K+1)]
    q = [int(den*b.get(k, 0)) for k in range(K+1)]
    prefix, zeros, next_j, future = [0]*(K+1), {}, (), (0, 0, 0)
    # Save weighted log-likelihoods at every width. Compute the two-hit
    # Bellman lower value backward, retaining only states h=0 and h=1.
    for n in range(K, -1, -1):
        assert all(bool(x) == bool(y) for x, y in zip(p, q))
        j = [x*log_approx(x, y) if x else 0 for x, y in zip(p, q)]
        prefix[n], zeros[n] = j, p[0]
        if n < K:
            new = [0, 0, 0]
            for h in range(min(2, n+1)):
                gain = next_j[h]+next_j[h+1]-j[h]-(rate2+2*ERR)*p[h]
                new[h] = max(0, gain+future[h]+future[h+1])
            future = new
        next_j = j
        p = [x+y for x, y in zip(p, p[1:])]
        q = [x+y for x, y in zip(q, q[1:])]
    assert zeros[0] == den and future[0] > 0

    # Batch information weighted by probability of reaching the all-zero state.
    # The relaxed cost is sum_{t=j}^{n-1} p(t,0) rather than (n-j)*p(j,0).
    price = [0]*(K+1)
    loose = [0]*(K+1)
    choose = [[comb(i, h) for h in range(i+1)] for i in range(K+1)]
    for j in range(K-1, -1, -1):
        truncated = 0
        for n in range(j+1, K+1):
            truncated += zeros[n-1]
            info = sum(x*y for x, y in zip(choose[n-j], prefix[n]))
            info += 2*ERR*zeros[j]-prefix[j][0]
            price[j] = max(price[j], info-rate1*(n-j)*zeros[j]+price[n])
            loose[j] = max(loose[j], info-relaxed*truncated+loose[n])
    assert price[0] == loose[0] == 0

    kl = F(9, 10)*log_interval(19, 1)[0]
    lr = masses[0]/alt[0]
    upper = (log_interval(20, 1)[1]+log_interval(lr.numerator, lr.denominator)[1])*S/rate2
    lower = kl*S/rate1
    lower_relaxed = kl*S/relaxed
    assert lower > upper
    if K >= 256:
        assert lower_relaxed > upper
    print(K, "first batch lower >", int(lower),
          "relaxed lower >", int(lower_relaxed), "two-hit upper <", int(upper)+1,
          "ratio lower (per mille)", int(1000*lower/upper),
          "relaxed", int(1000*lower_relaxed/upper))


if __name__ == "__main__":
    # Directed prices in units of 1/S. Only the inequalities matter.
    certify(64, 4208*10**9, 4917*10**9, 4905*10**9)
    certify(128, 7890*10**8, 9344*10**8, 10099*10**8)
    certify(256, 15273*10**7, 18237*10**7, 21495*10**7)
    certify(512, 30351*10**6, 36416*10**6, 46908*10**6)
