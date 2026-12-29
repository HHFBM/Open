"""Check an exact control with fixed marginals and fixed paired outcomes."""
from fractions import Fraction as F
from itertools import product
from json import dumps

x = (F(1,20), F(1,2), F(19,20))
Z = ((4,-3,0),(-3,4,-3),(0,-3,4))
M = ((1,-1,0),(-1,0,1),(0,1,-1))
cycle={(0,2),(1,0),(2,1)}
pairs=list(product(range(3),repeat=2))


def law(t,eta):
    def mass(i,j):
        original = t/3 if (i,j) in cycle else (1-t)/3 if (j,i) in cycle else F(0)
        return original+F(Z[i][j],400)+eta*M[i][j]
    return {(i,j):mass(i,j) for i,j in pairs}


def statistic(w):
    def mean(f):
        return sum(w[i,j]*f(x[i],x[j]) for i,j in pairs)
    return (tuple(mean(lambda a,b:a==z) for z in x),
            tuple(mean(lambda a,b:b==z) for z in x),
            mean(lambda a,b:a*b),
            tuple(mean(lambda a,b:abs(b-a)==z) for z in (0,F(9,20),F(9,10))))


def run():
    # Affinity in t and eta extends equalities and positivity from vertices.
    ts=[F(i,100) for i in (7,10,90,93)]
    etas=[F(-1,200),F(0),F(1,200)]
    base=statistic(law(ts[0],0))
    minimum=F(1)
    for t,eta in product(ts,etas):
        w=law(t,eta)
        assert sum(w.values())==1 and min(w.values())>0
        minimum=min(minimum,min(w.values()))
        assert statistic(w)==base
        assert sum(w[i,j] for i,j in pairs if x[j]-x[i]>=F(3,5))==t/3
    def third(t,e):
        w=law(t,e)
        return sum(w[i,j]*(1-x[i])**2*x[j] for i,j in pairs)
    gap=min(third(t,e) for t,e in product(ts[2:],etas))-max(
        third(t,e) for t,e in product(ts[:2],etas))
    assert gap>0
    return dict(vertices_and_centers=len(ts)*len(etas),min_cell=str(minimum),
                margins=[str(z) for z in base[0]],paired_success=str(base[2]),
                event_gap=str(gap), event="T0 T0 R1",
                interpretation="Moment separation only. No claim about optimal timing.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    print(dumps(run(),indent=2))
