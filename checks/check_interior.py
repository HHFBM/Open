"""Independent finite-tree certificate. Run with Python >=3.10."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from decimal import Decimal as D, localcontext

p,q,u,v=map(F,['.883','.5','.62','.99'])
t0=F(69079605338400000,87915204026726549)
f0=F(-5748165562025000,87915204026726549)
H=4
def append(h,a,i):
    w,y=h
    return w+a,y+str(i)
@cache
def masses(h):
    w,y=h
    def mass(a,b):
        r=F(1)
        for action,o in zip(w,y,strict=True):
            x=a if action=='T' else b
            r*=x if o=='1' else 1-x
        return r
    return mass(p,p), (mass(u,v)+mass(v,u))/2, mass(q,q)

def first(h):
    w,y=h
    P,A,B=masses(h)
    return (t0*A+(1-t0)*B)*(y.count('1')-p*len(y))-f0*len(y)*P

def fixed(n):
    return (''.join(x) for x in product('TR',repeat=n))
def optimize(score,mode):
    # frozenset of trees, each encoded by its ordered terminal histories
    def winner(opts):
        best=max(x[0] for x in opts)
        return (best,frozenset().union(*(trees for s,trees in opts if s==best)))
    @cache
    def dp(h,suffix,rewrite):
        n=len(h[0])
        opts=[(score(h),{(h,)})] if n else []
        if n<H:
            if mode=='Free':
                letters='TR'
            else:
                letters=suffix[0]
                if rewrite:
                    opts.extend(dp(h,r,False) for r in fixed(H-n))
            for a in letters:
                (l,tl),(r,tr)=[dp(append(h,a,i),suffix[1:],rewrite) for i in (0,1)]
                opts.append((l+r,{i+j for i in tl for j in tr}))
        return winner(opts)
    return winner([dp(('',''),s,mode=='Timed') for s in fixed(H)])

k0=(('T','0'),('TT','10'),('TTTR','1100'),('TTTR','1101'),('TTTT','1110'),('TTTT','1111'))
k1=(k0[0],('TTR','100'),('TTRR','1010'),('TTRR','1011'))+k0[2:]
def swap(tree):
    return tuple((w.translate(str.maketrans('TR','RT')),y) for w,y in tree)
target={k0,k1,swap(k0),swap(k1)}

def log_at(x):
    # Decimal.ln is correctly rounded, incl. when the division input was rounded.
    assert F('1e-10')<x<10**10
    with localcontext() as ctx:
        ctx.prec=60
        return F((D(x.numerator)/D(x.denominator)).ln())

class I:
    def __init__(self,a,b=None):
        self.a=F(a)
        self.b=F(b) if b is not None else self.a
        assert self.a<=self.b
    def __add__(self,o):
        o=iv(o)
        return I(self.a+o.a,self.b+o.b)
    __radd__=__add__
    def __neg__(self):
        return I(-self.b,-self.a)
    def __sub__(self,o):
        return self+-iv(o)
    def __rsub__(self,o):
        return iv(o)+-self
    def __mul__(self,o):
        o=iv(o)
        m=[a*b for a in (self.a,self.b) for b in (o.a,o.b)]
        return I(min(m),max(m))
    __rmul__=__mul__
    def __truediv__(self,o):
        o=iv(o)
        assert o.a>0
        return self*I(1/o.b,1/o.a)
    def log(self):
        e=F('1e-55')
        return I(log_at(self.a)-e,log_at(self.b)+e)
    def __repr__(self):
        return str((float(self.a),float(self.b)))
def iv(a):
    return a if isinstance(a,I) else I(a)

def top(score):
    @cache
    def recur(h):
        pool=[(score(h),(h,))] if h[0] else []
        if len(h[0])<H:
            for a in 'TR':
                left,right=[recur(append(h,a,i)) for i in (0,1)]
                pool.extend((v+w,r+s) for v,r in left for w,s in right)
        return sorted(pool,reverse=True)[:5]
    return recur(('',''))

def check(e):
    def uv(h,t):
        P,A,B=masses(h)
        return (1-e)*P+e*(t*(A-B)+B), (1-e*e)*B+e*e*(A+P)/2
    def approx(tree,t):
        d=n=F(0)
        for h in tree:
            a,b=uv(h,t)
            d+=a*log_at(a/b)
            n+=a*len(h[0])
        return d/n
    l,r=F('.7'),F('.9')
    for _ in range(70):
        m=(l+r)/2
        if approx(k1,m)>approx(k0,m):
            r=m
        else:
            l=m
    def rate(tree,t):
        d=n=I(0)
        for h in tree:
            a,b=uv(h,t)
            d+=a*(a/b).log()
            n+=a*len(h[0])
        return d/n
    for t,sign in ((l,-1),(r,1)):
        assert ((rate(k1,I(t))-rate(k0,I(t)))*sign).a>0
    t=I(l,r)
    R=rate(k0,t)
    def net(h,delta=0):
        a,b=uv(h,t)
        P,A,B=masses(h)
        a+=delta*(A-F('.08')*B-F('.92')*P)
        return (a*((a/b).log()-R*len(h[0]))).b
    best=top(net)
    assert {tree for _,tree in best[:4]}==target and best[-1][0]<0
    # Deadline one cannot use K1 or its mirror. Even Free with just
    # these two removed suffers a strict loss at this rational shift.
    shifted=top(lambda h:net(h,e/100))
    gap=max(x for x,tree in shifted if tree not in (k1,swap(k1)))
    assert gap<F('-3.2899e-7')
    assert best[-1][0]<F('-1.7189e-6')
    assert F('.33210851503557')<R.a<=R.b<F('.33210851503558')
    assert l==F(4633487422692322107417,5902958103587056517120)
    assert r==F(4633487422692322107418,5902958103587056517120)
    print('shifted upper',float(gap),'rate gap at least',float(-gap/4))
    def gradients(tree):
        d1=d2=I(0)
        for h in tree:
            a,b=uv(h,t)
            P,A,B=masses(h)
            d1+=(A-F('.08')*B-F('.92')*P)*((a/b).log()-R*len(h[0]))
            d2+=(P-B)*(a/b)
        return d1,d2
    x,y=gradients(k0),gradients(k1)
    assert x[0].b<F('-.03289') and y[0].a>F('.03673') and y[1].a>F('5.2550')
    assert r<F('.98')
    high,low=uv(('T','1'),t)
    high+=I(0,e/4)*((u+v)/2-F('.08')*q-F('.92')*p)
    low=I(low)+I(0,e*e/4)*(q-p)
    reverse=low*(low/high).log()+(1-low)*((1-low)/(1-high)).log()
    assert reverse.a>F('.44127')>R.b
    print('e',e,'t bracket',l,r,'R',R,'5th upper',float(best[-1][0]))
    print('dK0',x,'dK1',y,'reverse',reverse)
    return l,r,R,best[-1][0],x,y,reverse

if __name__=='__main__':
    for mode in ['Fixed','Timed','Free']:
        s,trees=optimize(first,mode)
        print(mode,s,float(s),len(trees))
        if mode!='Fixed':
            assert s==0 and trees==target
    check(F('.001'))
    print('PASS interior comparison')
