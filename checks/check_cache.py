"""Finite exact checks of the queue statements in R9_CACHE_ZH.md. No sampling."""
from functools import cache
from itertools import product
from math import inf


def node(a, left=None, right=None):
    return (a,left,right)


def both(a, t=None):
    return node(a,t,t)


def plus(x,a):
    return (x[0]+(a==0),x[1]+(a==1))


class Certificate:
    def __init__(self, tree):
        self.data = {}
        def visit(t,h,x):
            if t is None:
                self.data[h] = (None,x,x,sum(x))
                return x,sum(x)
            a = t[0]
            (l,n),(r,m) = [visit(t[i+1],h+(i,),plus(x,a)) for i in range(2)]
            safe = tuple(min(u,v) for u,v in zip(l,r))
            self.data[h] = (a,x,safe,min(m,n))
            return safe,min(m,n)
        visit(tree,(),(0,0))

    def zero(self):
        def walk(h,y,count,history,b):
            a,x,m,_ = self.data[h]
            if a is None:
                assert x == y and count == b[-1]
                return count
            release = next(j for j,z in enumerate(history+[m]) if z[a]>x[a])
            b2 = b+[max(b[-1],1+b[release])]
            if x[a] == y[a]:
                count += 1
                y = m
            return max(walk(h+(i,),y,count,history+[m],b2) for i in range(2))
        return walk((),(0,0),0,[],[0])

    def compressed(self,e):
        @cache
        def need(h,s):
            a,x,m,n = self.data[h]
            opts = []
            for delta in product(range(e+1),repeat=2):
                y = tuple(z+w for z,w in zip(m,delta))
                if delta[1-a] >= s and sum(y) <= n+e:
                    opts.append(1+front(h,y))
            return min(opts,default=inf)

        def front(h,y):
            a,x,m,_ = self.data[h]
            if a is None:
                assert sum(y)-sum(x) <= e
                return 0
            if x[a]==y[a]:
                return need(h,max(0,y[1-a]-m[1-a]))
            return max(front(h+(i,),y) for i in range(2))
        return front((),(0,0))

    def oracle(self,e,width=None,first=None):
        # Independent exhaustive oracle, testing waste only at terminal leaves.
        H = max(map(len,self.data))
        W = 2*H if width is None else width
        @cache
        def cost(h,y):
            a,x,_,_ = self.data[h]
            if a is None:
                return 0 if sum(y)-sum(x)<=e else inf
            if y[a]>x[a]:
                return max(cost(h+(i,),y) for i in range(2))
            return 1+min((cost(h,z) for z in product(range(y[0],H+1),range(y[1],H+1))
                          if z[a]>x[a] and sum(z)-sum(y)<=W),default=inf)
        return cost((),(0,0)) if first is None else 1+cost((),first)


def sequence(a,n):
    return None if n==0 else both(a,sequence(a,n-1))


def interleaved(m):
    if m==0:
        return None
    return node(1,both(0,interleaved(m-1)),sequence(1,m-1))


def reordered(m,count=0,live=True):
    if m==0:
        return sequence(0,count)
    return node(1,reordered(m-1,count+int(live),live),reordered(m-1,count,False))


def demand(t,tapes):
    x = (0,0)
    while t is not None:
        a = t[0]
        t = t[1+tapes[a][x[a]]]
        x = plus(x,a)
    return x


def run():
    # First outcome changes order. Second outcome changes final length.
    width_tree = node(0,node(0,both(1),both(1,both(0))),
                        node(1,both(0),both(0,both(0))))
    # 00 and 11 stop, 01 and 10 demand a repeated arm conditionally.
    waste_tree = node(0,node(0,None,node(0,None,both(0))),
                        node(0,node(1,None,both(1)),None))
    # The same tree, except each continuing branch has a fixed single suffix.
    path_tree = node(0,node(0,None,both(0)),node(0,both(1),None))
    w,b,p = map(Certificate,(width_tree,waste_tree,path_tree))
    assert w.zero()==2 and w.oracle(0,2)==3
    assert b.oracle(1)==b.oracle(1,first=(2,0))==2
    assert b.oracle(1,first=(3,0))==b.oracle(1,first=(2,1))==3
    assert p.oracle(1)==2
    for c in (w,b,p):
        assert c.zero()==c.oracle(0)
        for e in range(3):
            assert c.compressed(e)==c.oracle(e)
    m=3
    old,new = interleaved(m),reordered(m)
    assert Certificate(old).zero()==m+1 and Certificate(new).zero()==2
    for tape in product((0,1),repeat=2*m):
        tapes = (tape[:m],tape[m:])
        assert demand(old,tapes)==demand(new,tapes)
    print('Same terminal arm prefixes on 64 tapes, old and new optima: 4, 2')
    print('W=2 offline path bound 2, causal optimum 3')
    print('Waste cap 1, first TT vs TTT vs TTR: 2, 3, 3')
    print('ALL EXACT CHECKS PASSED')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    run()
