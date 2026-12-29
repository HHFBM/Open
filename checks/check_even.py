"""H=4 matched perturbations of equal total variation and opposite symmetries."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from check_robust import Logs, words

X=tuple(map(F,('.05','.40','.60','.95')))
M=((0,1,-1,0),(-1,0,2,-1),(1,-2,0,1),(0,1,-1,0))
ODD=((0,1,-1,0),(-1,0,0,1),(1,0,0,-1),(0,-1,1,0))
CELLS=list(product(range(4),repeat=2))
HIGH=(F('.9'),F('.93'))
LOW=(F('.1'),F('.07'))


@cache
def law(t,e,o=F(0)):
    def base(i,j):
        if (i,j)==(0,3):
            return F(1,3)
        if (i,j) in ((1,0),(2,0),(3,1),(3,2)):
            return F(1,6)
        return F(0)
    return tuple(F(1,100)+F(21,25)*(t*base(i,j)+(1-t)*base(j,i))+e*M[i][j]+o*ODD[i][j]*F(3,2)
                 for i,j in CELLS)


@cache
def emission(w,y):
    return tuple(prod((p if b=='1' else 1-p)
                      for a,b in zip(w,y,strict=True)
                      for p in (X[i] if a=='T' else X[j],))
                 for i,j in CELLS)


@cache
def mass(par,w,y):
    return sum(v*u for v,u in zip(law(*par),emission(w,y),strict=True))


def verify_model(h):
    # Check all four extremes, including corners of the box with both effects.
    for t,e,o in product(HIGH+LOW,(-h,F(0),h),(-h,F(0),h)):
        a=law(t,e,o)
        g=law(t,e,-o)
        center=law(t,e)
        assert min(a)>0 and sum(a)==1
        assert all(a[4*i+j]==g[4*(3-j)+3-i] for i,j in CELLS)
        assert all(p+q==2*z for p,q,z in zip(a,g,center,strict=True))
        assert sum(abs(p-q) for p,q in zip(a,center,strict=True))==12*abs(o)
        assert sum(abs(p-q) for p,q in zip(center,law(t,0),strict=True))==12*abs(e)
        assert all(a[4*i+j]==law(1-t,-e,-o)[4*j+i] for i,j in CELLS)
        assert a[3]==F('.01')+t*F('.28')
        assert all(sum(a[4*i+j]-center[4*i+j] for j in range(4))==0 for i in range(4))
        assert all(sum(a[4*i+j]-center[4*i+j] for i in range(4))==0 for j in range(4))
        assert all((a[4*i+j]+a[4*j+i])==(center[4*i+j]+center[4*j+i]) for i,j in CELLS)
    ref=None
    for t,e in product(HIGH+LOW,(-h,F(0),h)):
        a=law(t,e)
        assert min(a)>0 and sum(a)==1 and a[3]==F('.01')+t*F('.28')
        flip=law(1-t,-e)
        assert all(a[4*i+j]==a[4*(3-j)+3-i]==flip[4*j+i] for i,j in CELLS)
        margins=tuple(sum(a[4*i+j] for j in range(4)) for i in range(4))
        assert margins==tuple(sum(a[4*i+j] for i in range(4)) for j in range(4))
        stats=(margins,mass((t,e),'TR','11'),tuple(
            sum(a[4*i+j] for i,j in CELLS if abs(X[i]-X[j])==d)
            for d in sorted(set(abs(X[i]-X[j]) for i,j in CELLS))))
        if ref is None:
            ref=stats
        assert stats==ref
    assert mass((HIGH[0],h),'TTR','001')-mass((HIGH[0],0),'TTR','001')==-F('.077')*h


def solve(h,kind,odd):
    P,Q=(HIGH[0],h),(LOW[0],-h)

    def score(tree,par,c):
        n=sum(len(w)*mass(par,w,y) for w,y in tree)
        e=F(0)
        total=Logs()-c*n
        for w,y in tree:
            ratio=mass(P,w,y)/mass(Q,w,y)
            e+=mass(par,w,y)*ratio
            total=total+Logs.atom(ratio,mass(par,w,y))
        return e,n,total

    def opt(c):
        @cache
        def walk(w,y,future,allowed):
            p=mass(P,w,y)
            choices=[]
            if w:
                choices.append((Logs.atom(p/mass(Q,w,y),p),((w,y),)))
            if future:
                a=future[0]
                left,right=(walk(w+a,y+b,future[1:],allowed) for b in '01')
                choices.append((left[0]+right[0]-c*p,left[1]+right[1]))
            if allowed and (kind=='timed' or not future):
                choices.extend(walk(w,y,s,False) for s in words(4-len(w)))
            return max(choices,key=lambda z:z[0])
        lengths=range(5) if kind=='preset' else (4,)
        return max((walk('','',w,True) for n in lengths for w in words(n)),key=lambda z:z[0])

    c=Logs()
    for _ in range(30):
        z,tree=opt(c)
        _,n,value=score(tree,P,c)
        assert not (z-value).terms
        if not z.terms: break
        assert z.bounds()[0]>0
        c=c+z*(1/n)
    assert not z.terms
    support=max(score(tree,(t,e),c)[0] for t,e in product(LOW,(-h,h)))
    drift=min(score(tree,(t,e),c)[2] for t,e in product(HIGH,(-h,h)))
    print('radius',float(h),kind,'candidate',float(c.bounds()[0]),
          'worst null',float(support),'min surplus',float(drift.bounds()[0]))
    assert support==1 and not drift.terms
    # Equal randomization over the chosen tree and its reflection. The latter
    # sees the same history law as the chosen tree at the opposite odd shift.
    for t,e,o in product(HIGH+LOW,(-h,h),(-odd,odd)):
        a,n,v=score(tree,(t,e,o),c)
        b,m,u=score(tree,(t,e,-o),c)
        g,l,z=score(tree,(t,e),c)
        assert a+b==2*g and n+m==2*l and not (v+u-z*2).terms
        if t in LOW:
            assert g<=1
        else:
            assert not z.terms or z.bounds()[0]>0
    return c


def main():
    values=[]
    for h in (F(0),F('.004')):
        verify_model(h)
        p,t=(solve(h,k,F('.004')) for k in ('preset','timed'))
        values.append((p,t))
        print('cost reduction',float(1-p.bounds()[1]/t.bounds()[0]))
    for pair,targets in zip(values,((44916067631614,45048474787427),
                                    (43426919962916,43551782990830)),strict=True):
        for c,i in zip(pair,targets,strict=True):
            lo,hi=c.bounds()
            assert F(i,10**15) < lo <= hi < F(i+1,10**15)
    for x,y in zip(values[0],values[1],strict=True):
        assert (x-y).bounds()[0] > F('.00148')
    print('PASS matched odd and even perturbation checks')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main()
