"""Finite information diagnostics for stopping at the first successful batch.

Two laws randomize the number k of usable policies and permute their indices
uniformly. Calculate a per-query KL upper bound for the exact-label oracle.
There are no sampled rows or experimental runs. Requires NumPy.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from math import comb, log
import numpy as np


def populations(K, start, eps):
    """A dyadic multiplicity family and a perturbation with coverage gap 3 eps."""
    grid = []
    d = start
    while d <= K:
        grid.append(d)
        d *= 2
    assert K % start == 0 and grid[-1] == K and eps <= 1/12
    a = np.zeros(K+1)
    b = np.zeros(K+1)
    for d in grid:
        a[K//d] = start/(4*d)
        b[K//d] = a[K//d]+3*eps/len(grid)
    a[0], b[0] = 1-a.sum(), 1-b.sum()
    assert a[0] >= .5 and b[0] >= .25 and abs(a[0]-b[0]-3*eps) < 1e-12
    return a, b


def pattern(weights):
    # Joint mass of any specified length-n binary string with h hits.
    K = len(weights)-1
    z = np.zeros((K+1, K+1))
    z[K] = [w/comb(K, h) for h, w in enumerate(weights)]
    for n in range(K-1, -1, -1):
        z[n, :n+1] = z[n+1, :n+1]+z[n+1, 1:n+2]
    assert abs(z[0, 0]-1) < 1e-12
    return z


def triangle(K):
    choose = np.zeros((K+1, K+1))
    choose[:, 0] = 1
    for j in range(1, K+1):
        choose[j, 1:j+1] = choose[j-1, :j]+choose[j-1, 1:j+1]
    return choose


def rates(a, b, choose):
    K = len(a)-1
    p, q = pattern(a), pattern(b)
    same = (p > 0)
    assert np.array_equal(same, q > 0)
    joint = np.zeros_like(p)
    joint[same] = p[same]*np.log(p[same]/q[same])
    assert np.max(abs(np.sum(choose*p, axis=1)-1)) < 1e-12
    # If j failures came first, an unconditionally weighted batch ending at n
    # gives sum_h C(n-j,h) joint[n,h] minus the incoming log likelihood term.
    j, n = np.triu_indices(K+1, 1)
    info = np.zeros_like(p)
    cost = np.zeros_like(p)
    info[j, n] = (joint @ choose.T)[n, n-j]-joint[j, 0]
    assert info.min() > -1e-12
    info = info.clip(min=0)
    cost[j, n] = p[j, 0]*(n-j)
    one_batch = max(info[0, 1:]/cost[0, 1:])
    serial = max(np.cumsum(np.diag(info, 1))/np.cumsum(p[:-1, 0]))
    # Reach weight P(j zeros) is already included, so only the empty result
    # can carry the continuation value to a new batch.
    def batch(price):
        value = np.zeros(K+1)
        for t in range(K-1, -1, -1):
            sel = slice(t+1, K+1)
            value[t] = max(0., np.max(info[t, sel]-price*cost[t, sel]+value[sel]))
        return value[0]

    # For the unrestricted oracle a state is any observed prefix (n,h).
    # Work in unnormalized mass per sequence to avoid posterior divisions.
    local = joint[1:, :-1]+joint[1:, 1:]-joint[:-1, :-1]
    local = np.tril(local)
    assert local.min() > -1e-12

    def free(price, limit=K+1):
        value = np.zeros(K+1)
        for t in range(K-1, -1, -1):
            value = np.maximum(0., local[t, :t+1] - price*p[t, :t+1] +
                               value[:-1] + value[1:])
            value[limit:] = 0
        return value[0]

    def root(surplus):
        lo, hi = 0., 1.
        while surplus(hi) > 0:
            hi *= 2
        for _ in range(54):
            mid = (lo+hi)/2
            if surplus(mid) > 0:
                lo = mid
            else:
                hi = mid
        return hi

    adaptive, unrestricted = root(batch), root(free)
    assert adaptive+1e-13 >= max(serial, one_batch)
    assert unrestricted+1e-13 >= adaptive
    return one_batch, serial, adaptive, unrestricted, root(lambda z: free(z, 2))


def main():
    print("K start eps R coverage one_batch serial batch free two ratio_two_batch risk_gap n_batch n_free")
    risk = .9*log(19)
    for K in (8, 16, 32, 64, 128, 256, 512):
        choose = triangle(K)
        for start in (2, max(4, 1 << ((K.bit_length()-1)//2))):
            for eps in (.05, 1/(8*K)):
                a, b = populations(K, start, eps)
                r = sum(K*a[k]/k for k in range(1, K+1))
                v = rates(a, b, choose)
                print(K, start, f"{eps:.6g}", f"{r:.6g}", f"{1-a[0]:.6g}",
                      *(f"{x:.8g}" for x in v), f"{v[4]/v[2]:.5f}", f"{v[4]/v[2]*risk/(log(20)+log(a[0]/b[0])):.5f}",
                      f"{risk/v[2]:.6g}", f"{risk/v[3]:.6g}")
    # Independent small reference from a distinct two-moment construction.
    f, g = np.zeros(33), np.zeros(33)
    f[[0, 1, 8, 16]] = np.array([45, 64, 40, 1])/150
    g[[2, 4, 32]] = np.array([128, 20, 2])/150
    u = rates(.75*f+.25*g, .25*f+.75*g, triangle(32))
    assert abs(risk/u[3]-128.6428) < .0001
    print("Binary64 approximations. No claim of directed bounds or realized speedup.")


if __name__ == "__main__":
    main()
