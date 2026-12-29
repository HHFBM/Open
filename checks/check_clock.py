"""Four-trial composite example. Y codes T failure or R success. No sampled data."""
from fractions import Fraction as F
from functools import cache
from check_robust import Logs, words

H = 4
p,q,u,v = map(F, ('.883','.5','.62','.99'))
p1 = (u+v)/2
assert 2*p-1 > F('.6') and u+v-1 > F('.6') and 2*q-1 < F('.6')

@cache
def mass(w, y, a, b):
    m = F(1)
    for d,t in zip(w,y,strict=True):
        z = a if d=='T' else b
        m *= z if t=='1' else 1-z
    return m

def D(a,b):
    return Logs.atom(a/b,a) + Logs.atom((1-a)/(1-b),1-a)

r = D(p,q)
reverse = D(q,(9*p+p1)/10)
assert (reverse-r).bounds()[0] > 0

def solve(s):
    @cache
    def stop(w,y):
        n = len(w)
        m1 = (mass(w,y,u,v)+mass(w,y,v,u))/2
        if s is None:
            return m1*(y.count('1')-p*n)
        m = (1-s)*mass(w,y,p,p) + s*m1
        return Logs.atom(m/mass(w,y,q,q),m)-r*(m*n)

    @cache
    def V(w,y,S,k):
        # k=-2 committed. k=-1 revision fixed at the end of S.
        n = len(w)
        opts = [stop(w,y)] if n else []
        if S and (k < 0 or n < k):
            opts.append(V(w+S[0],y+'0',S[1:],k)+V(w+S[0],y+'1',S[1:],k))
        if (k==-1 and not S) or n < k:
            opts.append(max(V(w,y,z,-2) for z in words(H-n)))
        if n == k:
            opts.extend(V(w,y,S[:j],-1) for j in range(H-n+1))
        return max(opts)

    return [max(V('','',S,k) for S in words(H)) for k in range(H+1)]

def witness(a,b,n,used=False):
    if not n:
        return F(0)
    z = b if used else a
    return (z-p + z*witness(a,b,n-1,used)
            + (0 if used else (1-z)*witness(a,b,n-1,True)))

G = solve(None)
assert G[:3] == list(map(F, ('-.020253653','-.0033868815','.003139139')))
assert G[2] == G[3] == G[4] == (witness(u,v,H)+witness(v,u,H))/2
print('G', G)
print('rate, reverse',float(r.bounds()[0]),float(reverse.bounds()[0]))
Fvals = solve(F('.03'))
assert F('-.000113743') < Fvals[1].bounds()[0] <= Fvals[1].bounds()[1] < F('-.000113742')
assert Fvals[1].bounds()[1]/4 < F('-.000028')
assert F('.33224240408244') < r.bounds()[0] <= r.bounds()[1] < F('.33224240408245')
assert reverse.bounds()[0] > F('.4140256546')
print('deadline one surplus',float(Fvals[1].bounds()[1]))
print('ALL EXACT CHECKS PASSED')
