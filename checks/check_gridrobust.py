"""Four-trial minimax certificate on a matched 3x3 grid. No sampling."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

from check_matched import law, pairs, x, statistic
from check_robust import Logs, words

HI, LO = (F('.9'), F('.93')), (F('.1'), F('.07'))
ETA = F('.005')
ARMS, BITS = str.maketrans('TR', 'RT'), str.maketrans('01', '10')


@cache
def emission(w, y):
    def column(a, b):
        return prod((p if s == '1' else 1-p)
                    for arm, s in zip(w, y, strict=True)
                    for p in (a if arm == 'T' else b,))
    return tuple(column(x[i], x[j]) for i,j in pairs)


@cache
def density(t, z):
    return tuple(law(t,z).values())


@cache
def mass(t, z, w, y):
    return sum(p*q for p,q in zip(density(t, z), emission(w,y), strict=True))


@cache
def label(w, y):
    p, q = mass(HI[0],0,w,y), mass(LO[0],0,w,y)
    return p, p/q


def solve_price(c, kind):
    """Carry all Q_.005 minus Q_0 multiplier expectations across optimal ties."""
    def best(options):
        options = list(options)
        winner = max(options, key=lambda o:o[0])
        slopes = set()
        for opt in options:
            if not (opt[0]-winner[0]).terms:
                slopes.update(opt[-1])
        return winner[:-1]+(frozenset(slopes),)

    @cache
    def commit(w,y):
        value, nodes, _, suffix, slopes = best(
            annotated(w,y,s,'used') for s in words(4-len(w)))
        return value, nodes, ((w,y,suffix),), slopes

    def annotated(w,y,s,mode):
        value,nodes,dates,slopes = step(w,y,s,mode)
        return value,nodes,dates,s,slopes

    @cache
    def step(w,y,todo,mode):
        p, ratio = label(w,y)
        options = []
        if w:
            delta = (mass(LO[0],ETA,w,y)-mass(LO[0],0,w,y))*ratio
            options.append((Logs.atom(ratio,p), ((w,y),), (), (delta,)))
        if todo:
            left,right = (step(w+todo[0], y+b, todo[1:],mode) for b in '01')
            slopes = frozenset(a+b for a,b in product(left[3],right[3]))
            options.append((left[0]+right[0]-c*p,left[1]+right[1],left[2]+right[2],slopes))
        if mode == 'timed' or (mode == 'preset' and not todo):
            options.append(commit(w,y))
        return best(options)

    lengths = range(5) if kind == 'preset' else (4,)
    return best(annotated('','',w,kind) for j in lengths for w in words(j))


def optimum(kind):
    c = Logs()
    for _ in range(24):
        val, tree, dates, initial, slopes = solve_price(c,kind)
        if not val.terms:
            assert c.bounds()[0] > 0
            return c,tree,dates,initial,slopes
        assert val.bounds()[0] > 0
        length = sum(label(w,y)[0]*len(w) for w,y in tree)
        c = c + val*(1/length)
    raise RuntimeError('No exact fixed point')


def mirror(w,y):
    return w.translate(ARMS), y.translate(BITS)


def evaluate(tree,c,t,z,g):
    e, n, total, s = F(0),F(0),F(0),Logs()
    for w,y in tree:
        ww,yy = mirror(w,y) if g else (w,y)
        p = mass(t,z,ww,yy)
        assert p == mass(t,-z if g else z,w,y)
        _,ratio = label(w,y)
        assert ratio == label(ww,yy)[1]
        e += p*ratio
        n += p*len(w)
        total += p
        s = s + Logs.atom(ratio,p)
    assert total == 1
    return e,n,s-c*n


def certify(c,tree,h,pure):
    worst = F(0)
    for t,z in product(HI+LO, (-h,h)):
        e,n,s = evaluate(tree,c,t,z,False)
        f,m,u = evaluate(tree,c,t,z,True)
        a,b,d = evaluate(tree,c,t,F(0),False)
        assert e+f == 2*a and n+m == 2*b and not (s+u-d*2).terms
        if pure:
            assert e == a and n == b and not (s-d).terms
        if t in LO:
            assert a <= 1 and (a==1) == (t==LO[0])
            worst = max(worst,e)
        else:
            if t == HI[0]:
                assert not d.terms
            else:
                assert d.bounds()[0]>0
    print('radius',h,'largest pure null E e',float(worst))


def run():
    ref = statistic(law(HI[0],F(0)))
    for t,z in product(HI+LO, (-ETA,F(0),ETA)):
        cell = law(t,z)
        assert sum(cell.values()) == 1 and min(cell.values()) > 0
        assert statistic(cell) == ref and cell[0,2] == t/3
        assert all(cell[i,j] == law(t,-z)[2-j,2-i] == law(1-t,z)[j,i]
                   for i,j in pairs)
    prices = []
    delta = F(12729960567,24806578975000)
    for kind in ('preset','timed'):
        c,tree,dates,w,slopes = optimum(kind)
        prices.append(c)
        print(kind,float(c.bounds()[0]),w,dates)
        print('all tied offsets',sorted(slopes))
        assert slopes == ({F(0)} if kind=='preset' else {-delta,delta})
        print(tree)
        for h in (F(0),ETA):
            certify(c,tree,h,kind=='preset')
    p,t = prices
    for c,low in ((p,F('.073443009512630')),(t,F('.073598572321974'))):
        assert low < c.bounds()[0] <= c.bounds()[1] < low + F(1,10**15)
    assert (t-p).bounds()[0] > F('.00015556')
    assert F('.00211366') < 1-p.bounds()[1]/t.bounds()[0]
    assert 1-p.bounds()[0]/t.bounds()[1] < F('.00211367')
    print('reduction',float(1-p.bounds()[1]/t.bounds()[0]))
    print('ALL EXACT CHECKS PASSED')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    run()
