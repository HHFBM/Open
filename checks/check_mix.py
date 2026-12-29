"""R9. Exact H=2 enumeration. No third-party dependencies, data or simulation."""
from fractions import Fraction as F
from itertools import product

g, d = F(9,10), F(1,100)
e = d / (3 - 3*d/(1+g) - d/(2-g))
m, n = g-d, g-e
h = (d*(1-n)+e)/(d*(1+m))
A = [(w, x, n-h*(x-m)) for w,x in
     [(F(3,10),F(68,100)),(F(7,10),F(98,100))]]
P = [(F(1),g,g)]
assert all(F(1,2)<min(x,y)<=max(x,y)<1 and x+y>F(8,5) for w,x,y in A)
assert sum(w*x for w,x,y in A)==m and sum(w*y for w,x,y in A)==n
assert g>max(m,n)>F(4,5) and e==F(209,62180)
assert sum(w*(x-m)**2 for w,x,y in A)==d*(1+m)
assert sum(w*(x-m)*(y-n) for w,x,y in A)==-d*(1-n)-e
print('A',A,'h',h,'m,n',m,n)

def mass(model,word,outcomes):
    total=F(0)
    for w,x,y in model:
        for a,o in zip(word,outcomes,strict=True):
            z=x if a=='T' else y
            w*=z if o=='1' else 1-z
        total+=w
    return total

def leaves(tree):
    # The second and third letters specify the actions after 0 and 1.
    for o,suffix in zip('01',tree[1:],strict=True):
        if suffix=='-':
            yield tree[0],o
        else:
            for j in '01':
                yield tree[0]+suffix,o+j

def profile(tree):
    a=b=c=k=pa=pb=F(0)
    for w,y in leaves(tree):
        z=mass(A,w,y)
        z0=mass(P,w,y)
        a+=len(y)*z
        k+=y.count('1')*z
        b+=len(y)*z0
        c+=(z-z0)**2/z0
        pa+=z
        pb+=z0
    assert pa==pb==1
    return k/a, a, b, c

all_trees={''.join(t):profile(''.join(t)) for t in product('TR','-TR','-TR')}
fixed={t:k for t,k in all_trees.items() if len(set(t[1:])-{'-'})<=1}
assert len(fixed)==14 and len(all_trees)==18
assert max(row[0] for row in fixed.values())==g
assert {t for t,row in fixed.items() if row[0]==g}=={'T-T','RT-'}
assert all_trees['TRT'][0]==max(v[0] for v in all_trees.values())>g
print('gamma free',all_trees['TRT'][0],'gamma fixed',g)
for t in ('T-T','RT-'):
    print(t,'gamma,a,b,c',*fixed[t])
_,a1,b1,c1=fixed['T-T']
_,a2,b2,c2=fixed['RT-']
assert (a1,b1)==(1+m,1+g) and (a2,b2)==(2-n,2-g)
assert c1==d**2/(g*(1-g))*(1+1/g)
assert c2==e**2/(g*(1-g))*(1+1/(1-g))
L=(b1/a1)/(b2/a2)
assert L==(c2/a2)/(c1/a1)==3*e/d==F(3135,3109)
t=a2/(a1+a2)
a,b,c=[t*x+(1-t)*y for x,y in ((a1,a2),(b1,b2),(c1,c2))]
pure=a1**2/(b1*c1)
mixed=a**2/(b*c)
assert pure==a2**2/(b2*c2)>mixed
gain=1-mixed/pure
assert gain==((L-1)/(L+1))**2
print('L, probability of T-T',L,t)
print('pure, mixed, relative reduction',pure,mixed,gain,float(gain))
print('ALL RATIONAL CHECKS PASSED')
