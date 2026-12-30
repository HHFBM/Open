"""Integer bounds on finite-budget classification risk in the two-row-mixture family.

Uses NumPy, with no simulator or sampling. Commands in the accompanying note.
A scene may be dropped after any trial. All remaining budget carries over.
"""
import sys
import numpy as np
from check_fusion import Family

# Grid values are scaled by K, prefix probabilities by W. At most 2^10
# leaves contribute rounding noise per row. Scores have a further factor G.
K = 1 << 22
W = 1 << 29


def graph(H, G, ban):
    fam = Family(H)
    D = fam.D
    todo = []
    seen = {}
    cache = {}

    def build(i):
        p, q, n, mode, children, _, _ = fam.nodes[i]
        # Merge only identical continuation subgraphs. Nodes at different
        # depths or with different terminal masses remain distinct.
        links = tuple((build(l), build(r)) for l, r in
                      (children[:1] if ban and mode == 2 else children))
        key = (p, q, n, links)
        if key in seen:
            return seen[key]
        if (p, q) not in cache:
            data = []
            for u in range(G+1):
                x, y = p*u, q*(G-u)
                j = min(G-1, G*x//(x+y))
                rem = G*x-j*(x+y)
                data.append((j, j+int(2*rem >= x+y),
                             W*(x+y-rem)//(D*G), W*rem//(D*G)))
            cache[p, q] = (np.array(data, dtype=np.int64).T.copy(),
                           (p*W+D-1)//D, (q*W+D-1)//D,
                           ((9*p-q)*W+8*D-1)//(8*D),
                           ((9*q-p)*W+8*D-1)//(8*D))
        index = len(todo)
        seen[key] = index
        todo.append((n, links, cache[p, q]))
        return index

    # Avoid expanding the same history class more than once.
    from functools import lru_cache
    build = lru_cache(None)(build)
    start = build(fam.start)
    assert start == len(todo)-1
    return todo


def sweep(H, G, budget, edits, ban, date=None, record=None):
    assert 1 <= H <= 10 and 0 <= budget <= 256 and edits in (-1, 0, 1, 2)
    assert 2 <= G <= 1024 and K % G == 0 and G % 2 == 0
    assert (W+2**H)*(K+1)*G < 2**62
    # A policy is stored by an upper bound on its two conditional errors.
    # Store a separate lower bound on the optimal weighted average.
    u = np.arange(G+1, dtype=np.int64)
    v = G-u
    prior = np.minimum(u, v)*(K//G)
    values = [(prior, (u <= v).astype(np.int64)*K, (u > v).astype(np.int64)*K)]
    todo = graph(H, G, ban)

    assert date is None or edits == 1
    if record is not None:
        record.update(values=values, choices=[None], graph=todo, H=H, G=G, edits=edits, ban=ban, date=date)

    def best(x, y):
        mask = (x[1]-y[1])*u+(x[2]-y[2])*v <= 0
        return (np.minimum(x[0], y[0]),) + tuple(
            np.where(mask, a, b) for a, b in zip(x[1:], y[1:]))

    def reduce_words(t):
        if t[0].shape[0] == 1:
            return tuple(x[0] for x in t)
        arg = np.argmin(t[1]*u+t[2]*v, axis=0)
        return (t[0].min(axis=0),) + tuple(x[arg, u] for x in t[1:])

    def join(x, y):
        return tuple(a+b for a, b in zip(x, y))

    def stack(x):
        return tuple(t[None, :] for t in x)

    def step(B, replay=False):
        left = min(B, H)
        days = (list(range(1, left)) if date == 0 else
                [date] if date is not None and 0 < date < left else [])
        tables = []
        for n, children, info in todo:
            if n > left:
                tables.append(None)
                continue
            if n:
                bounds, cp, cq, ca, cb = info
                j, nearest, wl, wr = bounds
                old, hp, lq = values[B-n]
                end = (wl*old[j]+wr*old[j+1], cp*hp[nearest], cq*lq[nearest],
                       ca*hp[nearest], cb*lq[nearest])
            else:
                end = None
            if n == left:
                tables.append([end] if edits < 0 else [stack(end)]*(1 if date is not None else edits+1))
                continue
            if edits < 0:
                x = end
                for l, r in children:
                    t = join(tables[l][0], tables[r][0])
                    x = t if x is None else best(x, t)
                tables.append([x])
                continue

            # Each axis-0 entry is one possible pending word. Both outcomes
            # inherit exactly the same tail. A replacement uses a smaller layer.
            base, levels = end, []
            for k in range(1 if date is not None else edits+1):
                both = [join(tables[l][k], tables[r][k]) for l, r in children]
                if len(both) == 1:
                    # Only T is legal now. R as a planned next action requires
                    # stopping or editing before it can be executed.
                    filler = tuple(np.broadcast_to(x, both[0][0].shape) for x in base)
                    both.append(filler)
                x = tuple(np.concatenate(pair) for pair in zip(*both))
                if base is not None:
                    x = best(x, base)
                levels.append(x)
                if k < edits and date is None:
                    base = reduce_words(x)
            if date is not None:
                # One predetermined replan date. Before that date only the
                # precommitted prefix matters, after it choose a fresh word.
                for d in days:
                    if d < n:
                        levels.append(None)
                    elif d == n:
                        levels.append(stack(reduce_words(levels[0])))
                    else:
                        slot = len(levels)
                        both = [join(tables[l][slot], tables[r][slot]) for l, r in children]
                        if len(both) == 1:
                            both.append(tuple(np.broadcast_to(x, both[0][0].shape) for x in end))
                        z = tuple(np.concatenate(pair) for pair in zip(*both))
                        levels.append(z if end is None else best(z, end))
            tables.append(levels)
        if replay:
            return tables
        if date is not None:
            # A fixed date also allows carrying out the initial plan verbatim.
            root = reduce_words(tables[-1][0])
            for table in tables[-1][1:]:
                root = best(reduce_words(table), root)
        else:
            root = tables[-1][-1]
            if edits >= 0:
                root = reduce_words(root)
        low = root[0]//W
        # For the SAME policy, row risk using future class bounds is
        # affine in the current mixing weight. Check both ends of each
        # class here, after summing leaves of possibly different depth.
        hp = np.minimum(K, (np.maximum(root[1], root[3])+W-1)//W)
        lq = np.minimum(K, (np.maximum(root[2], root[4])+W-1)//W)
        # Include both immediate decisions. Select a monotone menu of attainable
        # vectors on the grid. At both class endpoints the same policy is used.
        hp = np.r_[hp, np.int64(0), np.int64(K)]
        lq = np.r_[lq, np.int64(K), np.int64(0)]
        choice = np.argmin(np.outer(u, hp)+np.outer(v, lq), axis=1)
        if record is not None:
            record['choices'].append(choice)
        hp, lq = hp[choice], lq[choice]
        assert (np.diff(hp) <= 0).all() and (np.diff(lq) >= 0).all()
        assert (low*G <= u*hp+v*lq).all() and (low >= 0).all()
        return low, hp, lq

    for B in range(1, budget+1):
        lo, hp, lq = step(B)
        values.append((lo, hp, lq))
        j = G//2
        yield B, int(lo[j]), int(hp[j]+lq[j])
    if record is not None:
        record["step"] = step


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    G, B = (map(int, sys.argv[1:3]) if len(sys.argv) > 2 else (128, 50))
    modes = sys.argv[3:] or ['0', '1n', '1', 'fn', 'f']
    for mode in modes:
        date = int(mode[1:].rstrip('n') or '0') if mode[0] == 'p' else None
        b = 1 if date is not None else -1 if mode[0] == 'f' else int(mode[0])
        rows = list(sweep(10, G, B, b, mode.endswith('n'), date))
        lower = max([t for t, l, a in rows if l*20 > K] or [0])
        upper = min([t for t, l, a in rows if a*20 <= 2*K] or [B+1])
        print('mode', mode, 'G', G, 'last ruled out', lower,
              'first certified', upper if upper <= B else None, flush=True)
        for t, l, a in rows:
            if t in (lower, upper, B) or (t % 5 == 0 and t >= 30):
                print(t, l, a, round(l/K, 7), round(a/(2*K), 7), flush=True)


if __name__ == '__main__':
    main()
