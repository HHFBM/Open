"""Finite-cost, two-direction certificates for paired binary evaluations.

Python standard library only. No random draws or simulator. Costs count all
executed labels. Planning edits and physical revisits are distinct resources.
Use --policy H b m to emit a certified mixture as JSON (b=-1 means free).
"""
import sys
import json
from functools import lru_cache
from fractions import Fraction as F
from math import isqrt

S = 10**24
RISK_DEN = 20


@lru_cache(None)
def root_floor(m):
    # Enclose S * 20^(1/m) using integer powers only.
    assert 1 <= m <= 4096
    a, b = S, RISK_DEN*S+1
    n = RISK_DEN*S**m
    while b-a > 1:
        t = (a+b)//2
        if t**m <= n:
            a = t
        else:
            b = t
    assert a**m <= n < (a+1)**m
    return a


class Family:
    def __init__(self, H):
        assert 1 <= H <= 12
        self.H = H
        self.D = 30*20**H
        self.den = self.D*S
        # A state includes whether R has been visited, left, or revisited.
        self.nodes = []
        self.idx = {}

        def build(a, b, c, d, mode):
            key = a, b, c, d, mode
            if key in self.idx:
                return self.idx[key]
            n = a+b+c+d

            def f(x, y):
                return x**a*(20-x)**b*y**c*(20-y)**d
            A = f(1, 19)+f(10, 1)+f(19, 10)
            B = f(19, 1)+f(1, 10)+f(10, 19)
            p, q = (9*A+B)*20**(H-n), (A+9*B)*20**(H-n)
            child = []
            if n < H:
                tmode = (0, 2, 2, 3)[mode]
                rmode = (1, 1, 3, 3)[mode]
                child = [(build(a, b+1, c, d, tmode), build(a+1, b, c, d, tmode)),
                         (build(a, b, c, d+1, rmode), build(a, b, c+1, d, rmode))]
                for i, j in child:
                    for k, x in [(0, p), (1, q)]:
                        assert self.nodes[i][k]+self.nodes[j][k] == x
            ix = self.idx[key] = len(self.nodes)
            # The mirror mixture's revisit probability uses (p+q)/(2D).
            revisit = p+q if mode == 3 else 0
            self.nodes.append((p, q, n, mode, child, isqrt(p*q*S*S), revisit))
            return ix
        self.start = build(0, 0, 0, 0, 0)
        assert self.nodes[self.start][:2] == (self.D, self.D)

    def weights(self, m, upper):
        k = root_floor(m)+int(upper)
        scale = [S**n for n in range(self.H+1)]
        gamma = [k**n for n in range(self.H+1)]
        out = []
        for _, _, n, _, _, s, _ in self.nodes:
            w = (s+int(upper))*gamma[n]
            out.append((w+int(upper)*(scale[n]-1))//scale[n])
        return out

    def optimize(self, weights, b, alpha=1, beta=0, ban=False, trace=False):
        """Minimize alpha * weighted affinity + beta * revisit mass.

        b=-1 gives unrestricted feedback. For b>=0 each node may inherit
        the planned tail, or replace it before acting, spending one edit.
        Stopping always costs zero extra edits. Root word is free.
        """
        assert b >= -1 and alpha > 0 and beta >= 0
        H = self.H
        tables = []
        best = []
        for i, (_, _, n, mode, child, _, revisit) in enumerate(self.nodes):
            stop = (alpha*weights[i]+beta*revisit, weights[i], revisit)
            if trace:
                stop += (("stop",),)
            if not child:
                v = (stop,)
                tables.append([v]*(b+1))
                best.append(stop)
                continue
            options = child[:1] if ban and mode == 2 else child
            if b == -1:
                z = stop if n else None
                for act, (left, right) in enumerate(options):
                    l, r = best[left], best[right]
                    value = (l[0]+r[0], l[1]+r[1], l[2]+r[2])
                    if trace:
                        value += (("TR"[act], l[3], r[3]),)
                    if z is None or value[:3] < z[:3]:
                        z = value
                best.append(z)
                continue

            layers = []
            previous = stop if n else None
            for j in range(b+1):
                arr = []
                # previous = best of all words with j-1 edits left.
                # A switch of word can be made now, before the next label.
                half = 1 << (H-n-1)
                for act, (left, right) in enumerate(child):
                    if ban and mode == 2 and act == 1:
                        arr.extend([previous]*half)
                        continue
                    for l, r in zip(tables[left][j], tables[right][j]):
                        value = (l[0]+r[0], l[1]+r[1], l[2]+r[2])
                        if previous is not None and previous[:3] <= value:
                            value = previous
                        elif trace:
                            value += (("TR"[act], l[3], r[3]),)
                        arr.append(value)
                assert len(arr) == 2*half
                k = min(range(len(arr)), key=arr.__getitem__)
                previous = arr[k]
                if trace and previous[3][0] not in ("stop", "edit", "start"):
                    bits = format(k, "0%db" % (H-n)).translate(str.maketrans("01", "TR"))
                    previous = previous[:3]+(("edit" if n else "start", bits, previous[3]),)
                layers.append(arr)
            tables.append(layers)
            best.append(previous)
        res = best[self.start]
        return res[1]-self.den, res[2], res[3] if trace else None

    @lru_cache(None)
    def feasible(self, m, b, ban):
        hi = self.optimize(self.weights(m, True), b, ban=ban)[0]
        if hi <= 0:
            return True
        lo = self.optimize(self.weights(m, False), b, ban=ban)[0]
        assert lo > 0, "Inconclusive cost bound"
        return False

    def minimum(self, b, ban, hint=100):
        # Feasibility is monotone in m. Verify both sides of the boundary.
        l, r = 0, max(hint, 1)
        while not self.feasible(r, b, ban):
            l, r = r, 2*r
        while r-l > 1:
            mid = (l+r)//2
            if self.feasible(mid, b, ban):
                r = mid
            else:
                l = mid
        assert r > 1 and not self.feasible(r-1, b, ban)
        return r

    def hull(self, m, b, upper, trace=False):
        # Upper-rounded weights make a sufficient constraint. Lower-rounded
        # weights give a relaxation. Both linear programs are solved exactly.
        weights = self.weights(m, upper)
        x = self.optimize(weights, b, ban=True, trace=trace)
        if x[0] <= 0:
            return F(0), [(F(1), x)]
        y = self.optimize(weights, b, trace=trace)
        if y[0] > 0:
            return None, []
        for _ in range(128):
            assert x[0] > 0 >= y[0] and y[1] > x[1]
            alpha, beta = y[1]-x[1], x[0]-y[0]
            t = self.optimize(weights, b, alpha, beta, trace=trace)
            gap = alpha*(t[0]-x[0])+beta*(t[1]-x[1])
            assert gap <= 0
            if gap == 0:
                w = F(-y[0], beta)
                freq = (w*x[1]+(1-w)*y[1])/(2*self.D)
                assert w*x[0]+(1-w)*y[0] == 0
                return freq, [(w, x), (1-w, y)]
            if t[0] > 0:
                x = t
            else:
                y = t
        raise ArithmeticError("No supporting segment")

    def check_tree(self, tree, b, m):
        """Independent path replay of an emitted plan, without drawing a row."""
        weights = self.weights(m, True)

        def visit(i, t, word, left):
            p, q, n, mode, child, _, ret = self.nodes[i]
            what = t[0]
            if what == "stop":
                assert n >= 1
                return weights[i], ret, p, q, 1
            if what in ("start", "edit"):
                assert (what == "start") == (n == 0)
                assert len(t[1]) == self.H-n and left >= (n > 0)
                return visit(i, t[2], t[1], left-(n > 0))
            if b >= 0:
                assert word and word[0] == what
            l, r = child["TR".index(what)]
            a = visit(l, t[1], word[1:], left)
            c = visit(r, t[2], word[1:], left)
            return tuple(x+y for x, y in zip(a, c))
        a, r, p, q, leaves = visit(self.start, tree, "", b)
        assert p == q == self.D
        return a-self.den, r, leaves

    def policy(self, m, b):
        lo, _ = self.hull(m, b, False)
        hi, plan = self.hull(m, b, True, True)
        if lo is None or hi is None:
            assert lo == hi
            return None
        assert 0 <= lo <= hi <= 1 and hi-lo < F(1, 10**16)
        rows = []
        for w, node in plan:
            a, r, leaves = self.check_tree(node[2], b, m)
            assert (a, r) == node[:2]
            rows.append(dict(weight=str(w), leaves=leaves, tree=node[2]))
        return dict(H=self.H, edits=b, m=m, guaranteed_calls=m+self.H-1,
                    lower=str(lo), upper=str(hi), mixture=rows,
                    mirror="Each row independently flip all routing bits with probability 1/2. Score raw labels.")


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    if len(sys.argv) == 5 and sys.argv[1] == "--policy":
        H, b, m = map(int, sys.argv[2:])
        print(json.dumps(Family(H).policy(m, b)))
        return
    for H in (3, 10):
        f = Family(H)
        ref = f.minimum(-1, False)
        print("H", H, "free minimum m", ref, "cost cap", ref+H-1, flush=True)
        for b in (0, 1, 2, -1):
            a = f.minimum(b, False, ref)
            c = f.minimum(b, True, a)
            print("edits", b, "m with/without revisit", a, c, flush=True)
            for m in sorted({ref, ref+1, ref+(ref+19)//20}):
                if m < a:
                    print("  m", m, "infeasible", flush=True)
                    continue
                v = f.policy(m, b)
                print("  m", m, "minimax revisit probability", round(float(F(v['upper'])), 10),
                      "leaves", [row['leaves'] for row in v['mixture']], flush=True)
        # With no R revisit a path is T* R* T*, so two edits always suffice.
        assert f.minimum(-1, True, ref) == f.minimum(2, True, ref)


if __name__ == "__main__":
    main()
