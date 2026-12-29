"""Finite laws only. Check matched one-revision clocks with rational arithmetic."""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product

# A type (last, first, high_quote) is alive at dates j <= last on the
# no-revision path. first is the first proposal date or 0 for none.
# Rejection exhausts the gate. high_quote is a bit revealed at date 1.
dates = (1, 2, 3)


def alive(x, j):
    return int(j <= x[0])


def proposed(x, j):
    return int(j == x[1])


def date_fee(x, j):
    return 2 * j - 1


def quote(x, j):
    # Hypothetical quote, available at that date, not a realized cost.
    return date_fee(x, j) + 2 * int(j == 1 and x[2])


def mean(values):
    vs = list(values)
    return F(sum(vs), len(vs))


def rates(law):
    s = [mean(alive(x, j) for x in law) for j in dates]
    m = [mean(proposed(x, j) for x in law) for j in dates]
    q = [b / a if a else F(0) for a, b in zip(s, m)]
    attenuation = 1 / max(F(1), sum(q))
    assert sum(attenuation * v for v in q) <= 1
    assert all(attenuation * u * v == attenuation * b
               for u, v, b in zip(s, q, m))
    return s, m, q, attenuation


def pair(law, gain, fee=date_fee, block_quote=False):
    n = len(law)
    total = F(0)
    spend = F(0)
    for j in dates:
        # Compare direct paired differences with the covariance identity.
        contrast = paid = 0
        for x, y in product(law, repeat=2):
            eligible = alive(x, j) * alive(y, j)
            if block_quote and fee(x, j) != fee(y, j):
                eligible = 0
            a, b = eligible * proposed(x, j), eligible * proposed(y, j)
            own = (a, b)
            swap = (eligible * proposed(y, j), eligible * proposed(x, j))
            assert sum(own) == sum(swap)
            contrast += sum((p - q) * gain(z, j)
                            for p, q, z in zip(own, swap, (x, y)))
            paid += sum((p - q) * fee(z, j)
                        for p, q, z in zip(own, swap, (x, y)))
        groups = {}
        for x in law:
            if alive(x, j):
                groups.setdefault(fee(x, j) if block_quote else 0, []).append(x)
        expected = F(0)
        for xs in groups.values():
            ea = mean(proposed(x, j) for x in xs)
            ed = mean(gain(x, j) for x in xs)
            ead = mean(proposed(x, j) * gain(x, j) for x in xs)
            expected += F(len(xs), n)**2 * (ead - ea * ed)
        assert F(contrast, 2 * n * n) == expected
        if block_quote or fee is date_fee:
            assert paid == 0
        total += expected
        spend += F(paid, 2 * n * n)
    return total, spend


def check():
    law = ((1, 1, True), (2, 2, False))
    s, m, q, scale = rates(law)
    assert q == [F(1, 2), 1, 0]
    assert sum(q) == F(3, 2) and scale == F(2, 3)
    # Fit hazards on survivors not yet selected: 1/2 at 1, 1 at 2.
    naive = [F(1, 2), F(1, 2), F(0)]
    used = [p * prob for p, prob in zip(naive, s)]
    assert sum(m) == 1 and sum(used) == F(3, 4)
    assert sum(p * date_fee(None, j) for j, p in zip(dates, m)) == 2
    assert sum(p * date_fee(None, j) for j, p in zip(dates, used)) == F(5, 4)
    unit = lambda x, j: 1
    benefit = lambda x, j: (2 if x[0] == 1 else -2) if j == 1 else 3
    assert pair(law, unit) == (0, 0)
    assert pair(law, benefit) == (1, 0)
    assert pair(law, benefit, quote) == (1, F(1, 2))
    assert pair(law, benefit, quote, True) == (0, 0)
    # There are C(13,4) equal-mass multisets, including censored and tied cases.
    types = [(last, first, last == 1) for last in range(4)
             for first in range(last + 1)]
    count = infeasible = 0
    for law in combinations_with_replacement(types, 4):
        count += 1
        infeasible += int(sum(rates(law)[2]) > 1)
        assert pair(law, unit) == (0, 0)
        pair(law, benefit, quote)
        pair(law, benefit, quote, True)
    assert count == 715 and 0 < infeasible < count
    print(f"Exact checks passed: {count} finite laws, {infeasible} unmatched calendars.")


if __name__ == "__main__":
    check()
