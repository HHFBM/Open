"""Three calls per instance, persistent hidden type, paid reference instances.

No simulation. Exhaustive policies, rational KL enclosures and a two-column
game. The final numerical reports round only after the certificate checks.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json

S = 10**24
ERR = F(64, S)
D, Z = (1,-2,1), (1,0,-1)
X = (F(1,20), F(1,2), F(19,20))
cells = list(product(range(3), repeat=2))

def population(a,b):
    # worlds A+, B+, A-, B-.  A and B have exactly the same target at each sign.
    def atom(i,j,ty,sign):
        g,h = -D[i]*Z[j],Z[i]*D[j]
        return F(1,9)+sign*(a*(g+h)+ty*b*(g-h))/2
    mat = [tuple(atom(i,j,t,s) for i,j in cells) for s in (1,-1) for t in (1,-1)]
    for k,w in enumerate(mat):
        assert min(w)>0 and sum(w)==1
        assert w[2]==F(1,9)+(a if k<2 else -a)
        assert all(sum(w[3*i:3*i+3])==sum(w[i::3])==F(1,3) for i in range(3))
        assert sum(w[i*3+j]*X[i]*X[j] for i,j in cells)==F(1,4)
    return mat

def histories(h=()):
    # Node symbols 0,1 are T failures/successes and 2,3 likewise for R.
    if len(h)==3:
        yield "_",(h,)
        return
    if h:
        yield "_",()
    for i in (0,1):
        for (left,u),(right,v) in product(histories(h+(2*i,)),histories(h+(2*i+1,))):
            yield ("TR"[i]+left+right), u+v

@lru_cache(None)
def coeff(h):
    out=[]
    for ij in cells:
        val=F(1)
        for j in h:
            v=X[ij[j//2]]
            val*=v if j%2 else 1-v
        out.append(val)
    return tuple(out)

def walk(code,h=()):
    if code[0]=="_":
        return F(0),code[1:],set()
    action="TR".index(code[0])
    u,rest,p=walk(code[1:],h+(2*action,))
    v,rest,q=walk(rest,h+(2*action+1,))
    return sum(coeff(h))/9+u+v,rest,p|q|{(len(h),action)}

trees=[]
for code, leaves in histories():
    c,rest,calls=walk(code)
    assert 1<=c<=3 and rest==""
    fixed = len({d for d,i in calls})==len(calls)
    trees.append((code,leaves,c,fixed))
assert len(trees)==722

@lru_cache(None)
def term(x,y):
    # Lower bound on x log(x/y), in integer units 1/S.
    if x==y:
        return 0
    z=(x-y)/(x+y)
    assert abs(z)<1
    n=41
    while 2*S*abs(z)**n>=n*(1-z*z):
        n+=20
    v=2*x*sum(z**j/j for j in range(1,n,2))
    return (v*S)//1-1

def model(a,b):
    pop=population(a,b)
    mass={h:tuple(sum(x*y for x,y in zip(row,coeff(h))) for row in pop)
          for h in product(range(4),repeat=3)}
    for k in (1,2):
        for h in product(range(4),repeat=k):
            assert len(set(sum(x*y for x,y in zip(row,coeff(h))) for row in pop))==1
    return mass

def rates(mass, fraction, blind=False, open_only=False, main=True, actual=None):
    # Each reference has known positive sign and independent type errors.
    # Blind policies use a symmetrized design fixed across instances.
    table={}
    for h,p in mass.items():
        if main:
            js=range(4) if blind else (0,)
            row=[sum(term(p[i],p[i^u]) for i in js) for u in (2,3)]
            table[h]=row
        else:
            x,y=p[:2]
            l=x+(y-x)*(fraction if actual is None else actual)
            r=y+(x-y)*fraction
            assert actual is None or not blind
            table[h]=[0,term(l,r)+(term(r,l) if blind else 0)]
    n=(4 if main else 2) if blind else 1
    out=[]
    for code,leaves,c,fixed in trees:
        if open_only and not fixed:
            continue
        scale=1/(c*S*n)
        u,v=(sum(table[h][j] for h in leaves)*scale for j in (0,1))
        out.append((max(F(0),u),max(F(0),v),code))
    return out

def best(rows):
    # The nondominated upper concave chain. Mixture weights are shares of
    # total expected calls. Check the solution with a dual supporting line.
    pts=[]
    for r in sorted(rows,reverse=True):
        if pts and pts[-1][1]>=r[1]:
            continue
        pts.append(r)
    hull=[]
    for c in reversed(pts):
        while len(hull)>1:
            a,b=hull[-2:]
            if (b[1]-a[1])*(c[0]-b[0])>(c[1]-b[1])*(b[0]-a[0]):
                break
            hull.pop()
        hull.append(c)
    if hull[-1][0]<=hull[-1][1]:
        r=hull[-1]
        ans,dual,mix=r[0],F(1),[(r,F(1))]
    elif hull[0][0]>=hull[0][1]:
        r=hull[0]
        ans,dual,mix=r[1],F(0),[(r,F(1))]
    else:
        for r,s in zip(hull,hull[1:]):
            if r[0]<=r[1] and s[0]>=s[1]:
                den=s[0]-r[0]+r[1]-s[1]
                q=(s[0]-s[1])/den
                ans,dual=q*r[0]+(1-q)*s[0],(r[1]-s[1])/den
                mix=[(r,q),(s,1-q)]
                break
    assert 0<=dual<=1 and sum(w for r,w in mix)==1
    assert min(sum(w*r[j] for r,w in mix) for j in (0,1))==ans
    assert max(dual*i+(1-dual)*j for i,j,_ in rows)==ans
    return ans,dual,mix

def record(m,k):
    base,lam,mm=best(m)
    val,dual,mix=best(m+[(F(0),k[1],"aux:"+k[2])])
    assert val>=base>0
    gain=(max(0,1-(base+ERR)/val),1-base/(val+ERR))
    return {"main":float(base),"joint":float(val),"aux_rate":float(k[1]),
        "saving_pct":[float(100*x) for x in gain],
        "aux_fraction":float(sum(w for r,w in mix if r[2].startswith("aux:"))),
        "main_dual":float(lam),"joint_dual":float(dual),
        "mix":[[r[2],float(w)] for r,w in mix]}

def trial(a,b):
    mass=model(a,b)
    out={"a":str(a),"b":str(b)}
    for tag,blind,fixed in [("full",False,False),("fixed",False,True),
                             ("static",True,False),("both",True,True)]:
        m=rates(mass,0,blind,fixed)
        k=max(rates(mass,0,blind,fixed,False),key=lambda t:t[1])
        out[tag]=record(m,k)
    return out

def knife_edge():
    a,b=F(1,40),F(1,20)
    mass=model(a,b)
    m=rates(mass,0)
    u,dual,mix=best(m)
    # Certify a slack same-type constraint at an exact cross-type optimum.
    # The gap check is supplemented by exact maximizing-tree comparison below.
    i,j,code=max(m,key=lambda t:t[1])
    assert i>j+ERR and dual==0 and j==u
    assert all(ii>u+ERR for ii,jj,_ in m if jj+ERR>=u)
    def krate(e):
        return max(t[1] for t in rates(mass,e,False,False,False))
    l,r=F(24400,100000),F(24402,100000)
    assert krate(l)>u+ERR and krate(r)+ERR<u
    # The true reference is perfectly aligned, yet the null can have
    # a different unknown mismatch level up to cap. No truth is revealed.
    def optimistic(cap):
        k=max(rates(mass,cap,False,False,False,F(0)),key=lambda t:t[1])
        return k,record(m,k)
    low,high=F(49085,100000),F(49087,100000)
    assert optimistic(low)[0][1]>u+ERR and optimistic(high)[0][1]+ERR<u
    half,hidden=optimistic(F(1,2))
    assert half[1]+ERR<u
    exact=optimistic(0)[0][1]
    value=best(m+[(F(0),exact,"aux")])[0]
    needed=(value-u-ERR)/(exact-u)
    assert needed>F(65,100)
    return {"epsilon":[float(l),float(r)],"main":float(u),
            "perfect_true_unknown_cap":[float(low),float(high)],
            "untrusted":hidden,"aux_share_lower_bound":float(needed),
            "at_left":float(krate(l)),"at_right":float(krate(r)),
            "slack":float(i-j),"code":code}

if __name__=="__main__":
    assert __debug__
    rows=[trial(F(1,40),F(x,160)) for x in (0,2,3,4,5,6,8,10,12)]
    orig=trial(F(1,20),F(1,20))
    assert abs(orig["full"]["main"]-.00569358791708734)<1e-14
    assert rows[3]["full"]["saving_pct"][1]<1e-15
    assert rows[6]["full"]["saving_pct"][0]>65
    assert rows[-1]["full"]["saving_pct"][0]>81
    print(json.dumps({"trees":len(trees),"open_trees":sum(t[3] for t in trees),
          "cert_width":str(ERR),"original":orig,"rows":rows,
          "threshold":knife_edge()},indent=2))
