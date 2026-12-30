"""Directed Bayes risk lower bounds for high/low pairs of asymmetric laws."""
from functools import lru_cache
import sys
import numpy as np

S, K = 1 << 32, 1 << 28
H=10
def solve(G,Bmax):
    assert 0<G<=4096 and G%2==0 and K%G == 0 and K*S < 1<<62
    u=np.arange(G+1,dtype=np.int64)
    history=[np.minimum(u,G-u)*(K//G)]
    @lru_cache(None)
    def coeff(a,b,c,d):
        D=300*20**(a+b+c+d)
        def mass(t,r):
            return t**a*(20-t)**b*r**c*(20-r)**d
        A=mass(1,19)+mass(10,1)+mass(19,10)
        C=mass(1,10)+mass(10,19)+mass(19,1)
        p=90*A+10*C
        q=10*A+82*C+12*mass(16,16)+12*mass(4,13)
        buf=[]
        for i in range(G+1):
            x=i*p
            mix=x+(G-i)*q
            j=min(G-1,G*x//mix)
            rem=G*x-j*mix
            buf.append((j,(mix-rem)*S//(G*D), rem*S//(G*D)))
        return np.array(buf,dtype=np.int64).T.copy()
    for B in range(1,Bmax+1):
        limit=min(B,H)
        prev={}
        for n in reversed(range(limit+1)):
            layer={}
            for a in range(n+1):
                for b in range(n-a+1):
                    for c in range(n-a-b+1):
                        d=n-a-b-c
                        if n:
                            j,l,r=coeff(a,b,c,d)
                            fut=history[B-n]
                            close=l*fut[j]+r*fut[j+1]
                        if n==limit:
                            x=close
                        else:
                            t=prev[a+1,b,c]+prev[a,b+1,c]
                            r=prev[a,b,c+1]+prev[a,b,c]
                            x=np.minimum(t,r)
                            if n:
                                np.minimum(x,close,out=x)
                        layer[a,b,c]=x
            prev=layer
        x=prev[0,0,0]
        risk=np.minimum(history[0],x//S)
        assert (risk>=0).all()
        history.append(risk)
        yield B,int(risk[G//2]),int(risk.max()),int(risk.argmax())

if __name__=='__main__':
    assert __debug__
    G=int(sys.argv[1])
    print('Cross-family test, high (.90,0,0), low (.10,.04,.04), G',G,'K',K,'W',S,flush=True)
    vals=list(solve(G,48))
    for B,half,mx,i in vals:
        if B>=40:
            print(B,'equal',half,half/K,'best',mx,mx/K,'ix',i,'20*best-K',20*mx-K,flush=True)
    print('last ruled out',max(B for B,h,m,i in vals if m*20>K),flush=True)
