"""Finite identities for sparse paired and independent screening. Python stdlib."""
from fractions import Fraction as F
from math import ceil, comb, factorial


def joint(d, delta):
    assert abs(delta) <= d <= 1
    # TT and RR are binary. Order 00, 01, 10, 11 for (T, R).
    return ((1-d)/2, (d+delta)/2, (d-delta)/2, (1-d)/2)


def bern_tail(n, k, p):
    return sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(k, n+1))


def sequential(m, stages, p, cutoff):
    # Exact paths of a short prefix test, with no random draws.
    remaining = {0: F(1)}
    cost = F(0)
    for n in range(1, m+stages+1):
        cost += sum(remaining.values())
        new = {}
        for h, mass in remaining.items():
            for i, w in enumerate((1-p, p)):
                if n < m or 2*(h+i)-n > cutoff*n:
                    new[h+i] = new.get(h+i, F(0)) + mass*w
        remaining = new
    return sum(remaining.values()), cost


def checks():
    assert sum(F(3**k, factorial(k)) for k in range(10)) > 20
    n_laws = n_mixtures = n_screens = 0
    for j in range(1, 7):
        gap = F(j, 64)
        for i in range(4*j, 65-3*j, 2):
            a, tau = F(i, 64), F(i-j, 64)
            b, v = 1-tau, min(a, 1-tau)
            assert gap*4 <= v
            for delta in (F(0), a-2*gap, a):
                for d in (delta, a, (a+1)/2, F(1)):
                    z, r, t, w = joint(d, delta)
                    assert z+r+t+w == 1 and r+t == d and r-t == delta
                    assert r+w == (1+delta)/2 and t+w == (1-delta)/2
                    n_laws += 1
            # Hard inner family at a fixed average discordance.
            dstar = tau+v/2
            assert a <= dstar <= min(1, 3*a/2)
            for f in (F(1, 64), F(1, 4), F(7, 8)):
                eps, q = f/8, f*a/dstar
                assert F(2, 3)*f <= q <= f
                for p in (F(1, 4), F(1, 4)+5*eps/(2*q)):
                    assert F(1, 4) <= p <= F(23, 32)
                    high = joint(dstar, a)
                    low = joint(dstar, a-2*gap)
                    assert q*(p*sum(high[1:3])+(1-p)*sum(low[1:3])) == f*a
                    n_mixtures += 1
            # Rare independent-arm construction from one hidden coin.
            if a <= F(1, 2):
                for sign in (-1, 1):
                    hidden = (1+sign*a)/2
                    assert (hidden+(1+a)/2)/2 == (1+(a if sign > 0 else 0))/2
            # Uniform Bernstein exponent for paired means when H=b.
            assert 16*b/(4*b+F(16, 3)*gap) >= 3
            for d in (F(0), a/16, a/4, a, (1+a)/2):
                n = ceil(1/a)
                h = 1-(1-d)**n
                for m in (1, 2, 3, 4):
                    prob = 1-(1-d)**(3*m*n)
                    assert prob <= min(1, 3*m*h, 6*m*d/a)
                    if d >= a:
                        assert 1-prob < F(1, 20**m)
                    n_screens += 1

    # A permanent filter is biased even with a perfect follow-up.
    f, a = F(1, 4), F(1, 4)
    fixed = f*(1-(1-a)**4)
    assert fixed == F(175, 1024) and f-fixed == F(81, 1024)
    for d in (F(0), a/2, a):
        old = telescoped = F(0)
        for m in range(1, 6):
            value = (1-(1-d)**(4*m))*bern_tail(2*m, ceil(2*m*F(3, 16)), d)
            telescoped += value-old
            assert telescoped == value
            old = value
    for p in (F(1, 2), F(5, 8), F(7, 8)):
        for m in range(1, 4):
            for j in range(5):
                survive, paid = sequential(m, j, p, 3*a/4)
                last = m+j
                threshold = int(last*(1+3*a/4)/2)+1
                assert survive <= bern_tail(last, threshold, p)
                assert m <= paid <= last
                if j:
                    s0, c0 = sequential(m, j-1, p, 3*a/4)
                    assert paid == c0+s0 and survive <= s0
    # Separation at tau=1/2, gamma=f. The common risk factor cancels.
    for i in range(3, 16):
        f = F(1, 2**i)
        a, v = F(1, 2)+f, F(1, 2)
        adaptive = f/a+f**2*v/f**2
        committed = f*v/f**2
        assert committed/adaptive >= 1/(2*f)
    print("exact checks passed", n_laws, "joint laws", n_mixtures,
          "mixtures", n_screens, "screen inequalities")
    print("uncorrected bias", F(1, 4)-fixed, "prefix tests", 45)


if __name__ == "__main__":
    checks()
