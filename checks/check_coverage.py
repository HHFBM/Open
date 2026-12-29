"""Rational checks for coverage under noisy, repeated evaluations.

Finite lifetime laws below are algebraic fixtures, not sampled trajectories.
Uses only the Python standard library.
"""
from fractions import Fraction as F
from math import comb, prod


def matched_populations(d):
    # A signed divided difference, followed by a dilation that cancels
    # the reciprocal moment while keeping the zero atom nonzero.
    xs = [0, 1] + [4*i*i for i in range(1, d+1)]
    K = 8*d*d
    weights = {}
    for x in xs:
        w = F(prod(-v for v in xs[1:]), prod(x-y for y in xs if y != x))
        weights[x] = weights.get(x, 0) - w
        weights[2*x] = weights.get(2*x, 0) + 2*w
    assert weights[0] == 1
    n = sum(w for w in weights.values() if w > 0)
    assert n <= 6
    for t in range(d+1):
        assert sum(w*k**t for k, w in weights.items()) == 0
        # Every particular bit pattern with h ones on t distinct candidates.
        for h in range(t+1):
            def falling(x, j):
                return prod(x-i for i in range(j))
            assert sum(w*falling(k, h)*falling(K-k, t-h)
                       for k, w in weights.items()) == 0
    assert sum(w*K/k for k, w in weights.items() if k) == 0
    return K, 1/n


def geom_moments(q):
    # Raw moments through order four of the first success index.
    moments = [F(1)]
    for p in range(1, 5):
        moments.append((1+(1-q)*sum(comb(p, h)*moments[h]
                                    for h in range(1, p)))/q)
    return moments


def exact(q, r, last, offset):
    # L=infinity has probability q. Otherwise L is a capped geometric
    # lifetime, at most last. All candidates have independent lifetimes.
    law = [(l, (1-q)*(1-r)*r**(l-1)) for l in range(1, last)]
    law += [(last, (1-q)*r**(last-1)), (None, q)]
    assert sum(w for _, w in law) == 1
    # Integrate the shared anchor extension H exactly, collapsing its tail.
    def b(l, t, h):
        return 0 if l is None or l > t+h else 2**max(0, l-t)

    hs = [(h, F(1, 2**(h+1))) for h in range(last)]+[(last, F(1, 2**last))]
    bs = {}
    for j in range(1, last):
        for p in range(1, 5):
            bs[j, p] = sum(w*v*b(l, j, h)**p for l, w in law for h, v in hs)
        assert bs[j, 1] == 1-q
    # Exact recursion conditional on the anchor, X_j = a_j + B_j X_{j+1}.
    out = [F(0)]*5
    for l, w in law:
        if not w:
            continue
        for h, v in hs:
            z = geom_moments(q) if l is None else [F(1)]+[F(0)]*4
            for j in range(last-1, 0, -1):
                a = 1-b(l, j+offset, h)
                z = [a**p+sum(comb(p, i)*a**(p-i)*bs[j, i]*z[i]
                               for i in range(1, p+1)) for p in range(5)]
            out = [old+w*v*x for old, x in zip(out, z)]
    assert out[0] == 1 and out[1] == int(q > 0)
    if q:
        ideal = geom_moments(q)
        assert out[2] >= q*ideal[2] and out[4] >= q*ideal[4]
        assert out[2]*q < 3 and out[4]*q**3 < 26
    else:
        assert out[2] <= 10*r**(offset+1) and out[4] <= 100*r**(offset+1)
    # For growing thresholds, all finite lifetimes are rejected by level last.
    # Evaluate the means through that level, summing the infinite tail exactly.
    means = []
    for m in range(last+1):
        reach, total = F(1), F(0)
        for j in range(1, last):
            entry = sum(w for l, w in law if l is None or l > m+offset+j)
            rejected = sum(w for l, w in law if l is not None and l <= m+j)
            total += reach*entry
            reach *= rejected
        means.append(total+reach*int(q > 0))
    assert means[-1] == int(q > 0)
    if not q and offset == 0:
        assert means[0] > 0
    return out[2], means[0]


def main():
    for d in (1, 2, 3, 4, 8, 12, 16):
        k, gap = matched_populations(d)
        print("matched order", d, "library", k, "coverage gap", gap)
    count = 0
    for q in (F(0), F(1, 128), F(1, 8), F(1, 2), F(1)):
        for offset in (0, 1, 3):
            second, coarse = exact(q, F(1, 1024), 5, offset)
            if not q:
                print("null offset", offset, "second moment", float(second),
                      "uncorrected mean", float(coarse))
            count += 1
    print("exact moment and truncation cases", count)


if __name__ == "__main__":
    main()
