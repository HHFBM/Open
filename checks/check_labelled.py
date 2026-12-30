"""Integer lower and constructive upper risks, labelled iid arms, H=10.
Usage: python -B check_labelled.py 256 68
"""
from math import comb
import sys
import numpy as np

K,W,H=1<<24,1<<34,10

def masses(s):
    a,b,c,d=s
    def f(x,y):
        return x**a*(20-x)**b*y**c*(20-y)**d
    A=f(1,19)+f(10,1)+f(19,10)
    C=f(19,1)+f(10,19)+f(1,10)
    return (9*A+C,A+9*C,10*A,10*C),30*20**sum(s)

def solve(G,B):
    assert __debug__ and 0<G<=4096 and G%2==0 and K%G==0 and K*W==1<<58
    s=[(a,b,c,n-a-b-c) for n in range(H+1) for a in range(n+1)
       for b in range(n-a+1) for c in range(n-a-b+1)]
    N=len(s)
    ix={q:i for i,q in enumerate(s)}
    start=[0]+[comb(n+4,4) for n in range(H+1)]
    assert N==start[H+1]
    child=np.array([[ix[tuple(x+int(z==k) for z,x in enumerate(q))]
                     for q in s[:start[H]]] for k in range(4)],dtype=np.int64)
    nvec=np.array(list(map(sum,s)),dtype=np.int64)
    J,L,R,T=np.empty((4,N,G+1),dtype=np.int64)
    up=np.empty((4,N,1),dtype=np.int64)
    for row,q in enumerate(s):
        mass,D=masses(q)
        if sum(q)<H:
            for arm in (0,2):
                x,y=[masses(s[child[k,row]])[0] for k in (arm,arm+1)]
                assert all(u+v==20*z for u,v,z in zip(x,y,mass))
        up[:,row,0]=[(x*W+D-1)//D for x in mass]
        for i in range(G+1):
            p=mass[0]*i
            m=p+mass[1]*(G-i)
            j,r=divmod(G*p,m)
            if j==G:j,r=G-1,m
            J[row,i]=j
            L[row,i]=(m-r)*W//(D*G)
            R[row,i]=r*W//(D*G)
            T[row,i]=j+int(2*r>=m)
    idx=np.arange(G+1,dtype=np.int64)
    lo=np.zeros((B+1,G+1),dtype=np.int64)
    hi=np.zeros((2,B+1,G+1),dtype=np.int64)
    lo[0]=np.minimum(idx,G-idx)*(K//G)
    hi[0,0]=(idx<=G//2)*K
    hi[1,0]=K-hi[0,0]
    print('G',G,'K',K,'W',W,'numpy',np.__version__,flush=True)
    print('B lower_num hi_error_num lo_error_num lower upper_after_mirror excluded feasible',flush=True)
    last=0
    first=None
    for b in range(1,B+1):
        depth=min(b,H)
        top=start[depth+1]
        ll=np.empty((top,G+1),dtype=np.int64)
        uu=np.empty((4,top,G+1),dtype=np.int64)
        rows=(b-nvec[1:top])[:,None]
        j=J[1:top]
        ll[1:]=lo[rows,j]*L[1:top]+lo[rows,j+1]*R[1:top]
        for k in range(4):
            uu[k,1:]=hi[k%2,rows,T[1:top]]*up[k,1:top]
        ll[0]=lo[0]*W
        # End at a leaf, or commit to paying for one iid arm, then see the outcome.
        for n in range(depth-1,-1,-1):
            z=slice(start[n],start[n+1])
            a,c,d,e=child[:,z]
            lower=(ll[a]+ll[c]+ll[d]+ll[e])//2
            np.minimum(ll[z],lower,out=ll[z])
            upper=(uu[:,a]+uu[:,c]+uu[:,d]+uu[:,e]+1)//2
            if n:
                def price(v):
                    return (v[0]>>14)*idx+(v[1]>>14)*(G-idx)
                choose=price(upper)<price(uu[:,z])
                np.copyto(uu[:,z],upper,where=choose[None])
            else:
                uu[:,0]=upper[:,0]
        lo[b]=ll[0]//W
        assert (lo[b]==lo[b,::-1]).all() and ll.min()>=0
        assert uu.min()>=0 and uu.max()<=2*K*W
        best=np.minimum(K,(np.maximum(uu[:2,0],uu[2:,0])+W-1)//W)
        take=best[0]*idx+best[1]*(G-idx)<lo[0]*G
        hi[:,b]=np.where(take[None],best,hi[:,0])
        u,v=map(int,hi[:,b,G//2])
        m=int(lo[b,G//2])
        assert 2*m<=u+v
        yes=20*m>K
        ok=20*(u+v)<=2*K
        if yes:last=b
        if ok and first is None:first=b
        print(b,m,u,v,m/K,(u+v)/(2*K),yes,ok,flush=True)
    print('last excluded',last,'first feasible',first,flush=True)

if __name__=='__main__':
    solve(*map(int,sys.argv[1:]))
