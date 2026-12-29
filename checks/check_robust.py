"""Deterministic exact certificate for perturbed mixture weights, no sampling."""

from fractions import Fraction as F
from functools import cache
from itertools import product


TYPES = tuple((F(a, 20), F(b, 20)) for a, b in
              [(1, 19), (10, 1), (19, 10), (19, 1), (1, 10), (10, 19)])
P = (F(3, 10),) * 3 + (F(1, 30),) * 3
Q = P[3:] + P[:3]
ZERO, ONE = F(0), F(1)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), ZERO)


def series(x):
    """Rigorous interval for log(x) when 1 <= x <= 2."""
    assert ONE <= x <= 2
    z = (x - 1) / (x + 1)
    val = 2 * sum((z**j / j for j in range(1, 41, 2)), ZERO)
    return val, val + 2 * z**41 / (41 * (1 - z*z))


LOG2 = series(F(2))


@cache
def log_bounds(x):
    assert x > 0
    if x < 1:
        lo, hi = log_bounds(1/x)
        return -hi, -lo
    k = 0
    while x > 2:
        x /= 2
        k += 1
    lo, hi = series(x)
    scale = 10**24
    return (F(((lo + k*LOG2[0])*scale)//1, scale),
            -F((-(hi + k*LOG2[1])*scale)//1, scale))


class Logs:
    """A linear combination of log(rational). Never infer equality by rounding."""

    def __init__(self, terms=None):
        self.terms = {x: v for x, v in (terms or {}).items() if v and x != 1}

    @staticmethod
    def atom(x, weight=ONE):
        return Logs({x: weight} if x >= 1 else {1/x: -weight})

    def __add__(self, other):
        new = self.terms.copy()
        for k, v in other.terms.items():
            new[k] = new.get(k, ZERO) + v
        return Logs(new)

    def __mul__(self, a):
        return Logs({k: a*v for k,v in self.terms.items()})

    def __sub__(self, other):
        return self + other * (-1)

    def bounds(self):
        lo = hi = ZERO
        for k, v in self.terms.items():
            a, b = log_bounds(k)
            lo += v * (a if v > 0 else b)
            hi += v * (b if v > 0 else a)
        return lo, hi

    def __lt__(self, other):
        difference = self - other
        if not difference.terms:
            return False
        lo, hi = difference.bounds()
        if not (hi < 0 or lo > 0):
            raise ArithmeticError("unresolved log comparison")
        return hi < 0


def leaves(prefix='', outcomes='', kind='timed'):
    if len(prefix) < 2:
        action = 'TR'[len(prefix)]
    elif len(prefix) == 2:
        action = 'R' if outcomes == '11' else 'T'
    elif (len(prefix) == 3 and outcomes != '110'
          and not (kind != 'timed' and outcomes == '001')
          and not (kind == 'preset2' and outcomes == '100')):
        action = 'T' if outcomes == '000' else 'R'
    else:
        yield prefix, outcomes
        return
    for result in '01':
        yield from leaves(prefix+action, outcomes+result, kind)


@cache
def law(word, outcomes):
    def probability(a, b):
        mass = ONE
        for arm, y in zip(word, outcomes, strict=True):
            prob = a if arm == 'T' else b
            mass *= prob if y == '1' else 1 - prob
        return mass
    return tuple(probability(a, b) for a, b in TYPES)


def features(p0=P, q0=Q, tree=None):
    masses = [(len(w), law(w, y)) for w, y in (tree or leaves())]
    assert all(sum(p[i] for _, p in masses) == 1 for i in range(6))
    ratios = [dot(p0, p)/dot(q0, p) for _, p in masses]
    def by_type(s):
        return tuple(dot((p[i] for _, p in masses), s) for i in range(6))
    return (by_type(ratios), by_type([log_bounds(e)[0] for e in ratios]),
            by_type([log_bounds(e)[1] for e in ratios]), by_type([n for n, _ in masses]))


def swap(x):
    return x[3:] + x[:3]


def shift(u, v, t=F(9,10)):
    a, b = t/3, (ONE-t)/3
    row = (a, a+u, a+v, b, b-u, b-v)
    assert min(row) >= 0 and sum(row) == 1
    return row


def words(depth):
    return (''.join(x) for x in product('TR', repeat=depth))


def best_scores(p0, q0, c):
    """Exact optimal surpluses at a symbolic log price, separately for each j."""
    @cache
    def score(w, y):
        z = law(w, y)
        p, q = dot(p0, z), dot(q0, z)
        return Logs.atom(p / q, p), c*p

    @cache
    def plan(w, y, todo, mode):
        stop, charge = score(w, y)
        choices = []
        if w:
            choices.append(stop)
        if todo:
            left, right = [plan(w+todo[0], y+b, todo[1:], mode) for b in '01']
            choices.append(left+right-charge)
        if mode == "timed" or (mode == "preset" and not todo):
            choices.append(commit(w, y))
        return max(choices)

    @cache
    def commit(w, y):
        return max(plan(w, y, suffix, "used") for suffix in words(4-len(w)))

    preset = [max(plan('', '', word, "preset") for word in words(j)) for j in range(5)]
    timed = max(plan('', '', word, "timed") for word in words(4))
    return preset, timed


def vertices(r):
    return [shift(x, y, t) for x, y, t in product((-r, r), (-r, r), (F('.9'), F('.93')))]


def gain(tree, weights, p, q):
    result = Logs()
    for w, y in tree:
        col = law(w, y)
        result = result + Logs.atom(dot(p, col) / dot(q, col), dot(weights, col))
    return result


def certify(r, kind, expect_equal):
    tree = tuple(leaves(kind=kind))
    p = shift(-r, -r)
    q = swap(p)
    e, _, _, n = features(p, q, tree)
    price = gain(tree, p, p, q) * (1 / dot(p, n))
    assert price.bounds()[0] > 0
    assert dot(q, e) == max(dot(swap(z), e) for z in vertices(r)) == 1
    for z in vertices(r):
        net = gain(tree, z, p, q) - price * dot(z, n)
        if z == p:
            assert not net.terms
        else:
            assert net.bounds()[0] > 0
    preset, timed = best_scores(p, q, price)
    if kind == 'timed':
        assert not timed.terms and max(preset).bounds()[1] < 0
    else:
        assert not max(preset).terms and not preset[2].terms
        assert (not timed.terms) == expect_equal
        if not expect_equal:
            assert timed.bounds()[0] > 0
    print('rho',str(r),kind,'rate',float(price.bounds()[0]),
          'preset surplus',float(max(preset).bounds()[0]),
          'timed surplus',float(timed.bounds()[0]))
    return price


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert [i for i,(x,y) in enumerate(TYPES) if y-x >= F(3,5)] == [0]
    e0, lo0, hi0, n0 = features()
    small, large = F('.001'), F('.005')
    for word in words(2):
        for y in ('00', '01', '10', '11'):
            col = law(word, y)
            assert dot(P,col) == dot(Q,col)
    event = law('TTR', '001')
    assert dot(P,event) == F('.2843') and dot(Q,event) == F('.2357')
    for r in (small, large):
        gap = (min(dot(z, event) for z in vertices(r))
               - max(dot(swap(z), event) for z in vertices(r)))
        assert gap >= F('.0486') - 4*r > 0
        print('rho',r,'TTR event gap',gap)
        null = swap(shift(-r, -r))
        assert dot(null, e0) > 1 and dot(null, hi0) < 0 and null[0] == Q[0]
        assert min(min(z) for z in vertices(r)) >= F(11,600)
        assert max(max(z) for z in vertices(r)) <= F(189,600)
        print('rho',r,'original null E e',float(dot(null,e0)))
    assert 2 * log_bounds(F(189,11))[1] < 6
    bad = tuple((a+b)/2 for a,b in zip(Q, (F(1,30),F(29,30),ZERO,ZERO,ZERO,ZERO)))
    assert bad[0] == Q[0] and min(bad) > 0 and dot(bad,lo0) > F('.078')
    print('outside box, original null E log e',float(dot(bad,lo0)))
    a = certify(small, 'timed', False)
    b = certify(small, 'preset', False)
    assert (a - b).bounds()[0] > F('.00002047')
    d = certify(large, 'preset2', True)
    for price, numeral in ((a,'.072135724181374'), (b,'.072115248150259'),
                           (d,'.068445085913142')):
        lo, hi = price.bounds()
        assert F(numeral) < lo <= hi < F(numeral) + F(1,10**15)
    print('ALL EXACT CHECKS PASSED')
