"""Finite, deterministic audit of adjoining calendar deadlines. Python 3.10+."""
from decimal import Decimal, localcontext
from functools import cache
from itertools import product

S = 10**30
ROOT = (0, 0, 0, 0)
TYPES = ((1, 19), (10, 1), (19, 10))
def words(d):
    return map(''.join, product('TR', repeat=d))

@cache
def children(s, a):
    def child(x):
        i = 2*(a == 'R') + x
        return tuple(n + (j == i) for j, n in enumerate(s))
    return child(0), child(1)

def study(H, price):
    with localcontext() as ctx:
        ctx.prec = 90
        c = int(Decimal(price)*S)
        assert c == Decimal(price)*S
    D = 30*20**H
    def fmt(v):
        return f'{v/(D*S):.12g}'

    @cache
    def terminal(s):
        z, t, y, r = s
        def m(a,b):
            return (20-a)**z*a**t*(20-b)**y*b**r
        A = sum(m(a,b) for a,b in TYPES)
        B = sum(m(b,a) for a,b in TYPES)
        factor = 20**(H-sum(s))
        p,q = (9*A+B)*factor, (A+9*B)*factor
        with localcontext() as ctx:
            ctx.prec = 90
            # Decimal.ln is correctly rounded, and p,q have < 20 digits.
            # Error after conversion to an integer is < 2 scaled units.
            atom = int((Decimal(p).ln()-Decimal(q).ln())*S)
        return p, p*atom

    def fee(s):
        return c*terminal(s)[0]
    def stop(s):
        return terminal(s)[1]
    def go(s,w,fn):
        return sum(fn(x,w[1:]) for x in children(s,w[0]))-fee(s)
    def optional(s,v):
        return max(stop(s),v) if s!=ROOT else v

    @cache
    def static(s,w):
        return optional(s,go(s,w,static)) if w else stop(s)

    @cache
    def commit(s):
        return max(static(s,w) for w in words(H-sum(s)))

    @cache
    def date(s,w,j):
        if not j:
            return commit(s)
        return optional(s,go(s,w,lambda x,v:date(x,v,j-1)))

    @cache
    def opt(s,w,k):
        if not k:
            return max(date(s,w,j) for j in range(len(w)+1))
        return max(commit(s),go(s,w,lambda x,v:opt(x,v,k-1)))

    # All paths, including those not reached by either optimal prefix.
    audited = clipped = 0
    example = None
    def audit(s,w,path):
        nonlocal audited, clipped, example
        if not w:
            return
        xs = children(s,w[0])
        assert sum(terminal(x)[0] for x in xs)==terminal(s)[0]
        common = sum(stop(x) for x in xs)-stop(s)-fee(s)
        rows = [[date(x,w[1:],j)-stop(x) for j in range(len(w))] for x in xs]
        U = common+sum(max(row) for row in rows)
        L = common+max(sum(col) for col in zip(*rows))
        B = commit(s)-stop(s)
        old = opt(s,w,0)-stop(s)
        new = opt(s,w,1)-stop(s)
        assert old==max(L,B) and new==max(U,B)
        assert new-old==min(U-L,max(0,U-B))>=0
        audited += 1
        if U-L>20*D and B-U>20*D:
            clipped += 1
            if not example:
                example = (path or 'root',w,fmt(U-L),fmt(B-U))
        for bit,x in enumerate(xs):
            audit(x,w[1:],path+w[0]+str(bit))
    for w in words(H):
        audit(ROOT,w,'')
    assert audited==2**H*(2**H-1)
    print('H',H,'price',price,'path-word nodes',audited,'clipped',clipped,'first',example)

    # Force one optimal prefix on both deadlines. At depth k, reoptimize
    # both continuations separately. No conditioning on joint survival.
    def replay(w,k,extra):
        marks = []
        def visit(s,v,left,path):
            if not left:
                x,y=opt(s,v,0),opt(s,v,1)
                if y>x+20*D:
                    marks.append((path or 'root',fmt(y-x)))
                return x,y,y-x,terminal(s)[0]
            if opt(s,v,left+extra)==commit(s):
                return commit(s),commit(s),0,0
            a,b=[visit(x,v[1:],left-1,path+v[0]+str(bit))
                 for bit,x in enumerate(children(s,v[0]))]
            return (a[0]+b[0]-fee(s),a[1]+b[1]-fee(s),a[2]+b[2],a[3]+b[3])
        x,y,g,mass = visit(ROOT,w,k,'')
        assert y-x==g and (x,y)[extra]==opt(ROOT,w,k+extra)
        return g, mass/D, marks
    for w in words(H):
        for k in range(H):
            jump = opt(ROOT,w,k+1)-opt(ROOT,w,k)
            assert replay(w,k,0)[0] <= jump <= replay(w,k,1)[0]
    best = [max((opt(ROOT,w,k),w) for w in words(H)) for k in range(H+1)]
    for k,((lo,w0),(hi,w1)) in enumerate(zip(best,best[1:])):
        a,p,ma = replay(w0,k,0)
        b,q,mb = replay(w1,k,1)
        assert 0<=a<=hi-lo<=b
        print(k,w0,w1,'L diff U',fmt(a),fmt(hi-lo),fmt(b),
              'reach',round(p,7),round(q,7),'first',ma[:1],mb[:1])
    assert best[-1][0]==best[-2][0]
    return [(b[0]-a[0])/(D*S) for a,b in zip(best,best[1:])]

if __name__=='__main__':
    assert __debug__, 'Do not disable audits'
    for H,c in [(4,'.07312'),(5,'.09'),(5,'.0864158542'),(8,'.11'),(8,'.1152192467')]:
        gaps=study(H,c)
        assert max(gaps)>1e-8
    print('PASS deterministic audit. Units: nats per scene, not rate gains.')
