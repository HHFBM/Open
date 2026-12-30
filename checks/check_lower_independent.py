"""Independent deterministic lower bound for the two endpoint populations.

Use prior odds t:1 on [0,1], taking advantage of bit-flip symmetry. The value
here is unnormalized (t * error_P + error_Q), not posterior mean risk.
The grid lower bound uses concavity of the infimum of affine policy losses.
Only serial, fresh independent scenes are covered. At a scene boundary the
previous scene is no longer accessible. In fixed-order mode every fresh
scene gets its own pending word and unrestricted observation-dependent exit.
"""
from functools import lru_cache
import numpy as np


H = 10
D = 30*20**H
S = 2**30
K = 2**27
assert (2*S*K) < 2**62


def mass(a, b, c, d):
    # Numerators for one particular ordered prefix, not a histogram.
    t = ((1,19), (10,1), (19,10))
    def numer(flip):
        return sum((20-x if flip else x)**a * (x if flip else 20-x)**b
                   * (20-y if flip else y)**c * (y if flip else 20-y)**d
                   for x, y in t) * 20**(H-a-b-c-d)
    x, y = numer(False), numer(True)
    return 9*x+y, x+9*y


def certify(grid, Bmax, fixed, preset=False):
    assert not preset or fixed
    assert 1 <= grid <= 2048 and D*grid < 2**62
    z = np.arange(grid+1, dtype=np.int64)
    history = [K*z//grid]
    assert mass(0, 0, 0, 0) == (D,D)

    @lru_cache(None)
    def coeff(p, q):
        # M and m are the larger and smaller unnormalized prior-weighted
        # masses. Symmetry lets us read the same boundary table in both cases.
        left, right, col = [], [], []
        for i in range(grid+1):
            m, M = sorted((i*p, grid*q))
            ix, residue = divmod(grid*m, M)
            col.append(ix)
            left.append((M-residue)*S//(grid*D))
            right.append(residue*S//(grid*D))
        return tuple(np.array(t, dtype=np.int64) for t in (left, right, col))

    for B in range(1, Bmax+1):
        depth = min(B, H)
        # Each entry of the rolling dictionaries is one count state.
        # Fixed-order arrays have a row for every future word, ordered
        # lexicographically with T before R. In free mode arrays are vectors.
        # Preset mode uses the current action as the LEAST significant bit.
        below = {}
        for n in range(depth, -1, -1):
            now = {}
            for a in range(n+1):
                for b in range(n+1-a):
                    for c in range(n+1-a-b):
                        d = n-a-b-c
                        if n > 0:
                            L, R, j = coeff(*mass(a, b, c, d))
                            tail = history[B-n]
                            close = L*tail[j]+R*tail[np.minimum(j+1, grid)]
                        if n == depth:
                            score = close[None, :] if fixed else close
                        else:
                            T = below[a+1,b,c]+below[a,b+1,c]
                            U = below[a,b,c+1]+below[a,b,c]
                            if preset:
                                # The first 2^h rows are no-edit words of
                                # length h. Further groups are fixed prefixes
                                # of lengths h-1, ..., 1. Both outcomes inherit
                                # the same remaining prefix AND preset date.
                                h = depth-n
                                score = np.stack((T,U), axis=1).reshape(-1,grid+1)
                                if h > 1:
                                    # An edit immediately after this label
                                    # allows independent suffix selection,
                                    # with no further edits after that date.
                                    k = 1 << (h-1)
                                    def fresh(i,j,l):
                                        return below[i,j,l][:k].min(axis=0)
                                    first_t = fresh(a+1,b,c)+fresh(a,b+1,c)
                                    first_r = fresh(a,b,c+1)+fresh(a,b,c)
                                    score = np.vstack((score,first_t,first_r))
                                assert len(score) == (1 << (h+1))-2
                            else:
                                score = (np.vstack((T,U)) if fixed
                                         else np.minimum(T,U))
                            if n:
                                np.minimum(score, close, out=score)
                        now[a,b,c] = score
            below = now
        root = below[0,0,0]
        if fixed:
            root = root.min(axis=0)
        # All immediate guesses are allowed, including never opening a scene.
        lower = np.minimum(K*z//grid, root//S)
        assert (lower >= 0).all()
        history.append(lower)
    return int(history[-1][-1])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    for fixed, cap in [(False,41), (True,44)]:
        n = certify(256, cap, fixed)
        print("fixed" if fixed else "free", cap, n, 2*K, n/(2*K), flush=True)
        assert 20*n > 2*K
    n = certify(256, 42, True, preset=True)
    print("preset", 42, n, 2*K, n/(2*K), flush=True)
    assert 20*n > 2*K
