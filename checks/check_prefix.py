"""Two algebraic controls. No policy outcomes or external files are used."""
from fractions import Fraction as F


def cells(delta, d):
    # Order (T,R) = 00, 01, 10, 11.
    assert abs(delta) <= d <= 1
    return ((1-d)/2, (d+delta)/2, (d-delta)/2, (1-d)/2)


def checks():
    laws = reversals = 0
    # Prefix-invariant single long search versus two iid short restarts.
    for i in range(65):
        p = F(i, 64)
        for j in range(i, 65):
            q = F(j, 64)
            r = 1-(1-p)**2
            # The long search and first short search share their prefix.
            rt = p+(q-p)*p
            r_only = (1-q)*p
            t_only = (q-p)*(1-p)
            neither = (1-q)*(1-p)
            assert rt+r_only == r and rt+t_only == q
            assert rt+r_only+t_only+neither == 1
            assert r-q <= p*(1-p) <= F(1, 4)
            assert r_only-t_only == r-q
            laws += 1
    assert 1-(1-F(1, 2))**2-F(1, 2) == F(1, 4)
    # Same arm marginals. An increased discordance can reveal a new cell.
    for i in range(1, 49):
        a = F(i, 64)
        for j in range(2, 10):
            gap = a/2**j
            negative = a-2*gap
            high = cells(a, a)
            old = cells(negative, negative)
            new = cells(negative, a)
            assert new[1]+new[3] == old[1]+old[3]
            assert new[2]+new[3] == old[2]+old[3]
            assert old[2] == high[2] == 0 and new[2] == gap
            # Upper bound on the old negative-to-positive one-pair KL.
            chi2 = sum((x-y)**2/y for x, y in zip(old, high) if y)
            assert chi2 == 4*gap**2/(a*(1-a))
            reversals += 1
    print("prefix laws", laws, "max possible gain", F(1, 4))
    print("fixed-marginal support switches", reversals)


if __name__ == "__main__":
    checks()
