"""Compile and independently check the BF03 one-edit, no-R-revisit witness.

    python -B check_fusion_policy.py build policy.json
    python -B check_fusion_policy.py verify policy.json

Only build requires NumPy. No simulated labels or external data are used.
A single fair mirror bit covers the entire decision, not each new scene.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

H, G, B = 10, 128, 42


def compile_plan():
    from check_budget_risk import sweep
    rec = {}
    rows = list(sweep(H, G, B, 1, True, record=rec))
    assert rows[-1][2]*20 <= 2*(1 << 22)
    graph, choices, values = rec["graph"], rec["choices"], rec["values"]
    needs = [set() for _ in range(B+1)]
    needs[B].add(G//2)
    roots = {}
    nodes, ids = [], {}

    def intern(*data):
        if data not in ids:
            ids[data] = len(nodes)
            nodes.append(data)
        return ids[data]

    for budget in range(B, -1, -1):
        if not needs[budget]:
            continue
        tables = rec["step"](budget, True) if budget else None
        length = min(budget, H)

        def scores(ix, slot, word, u):
            return tuple(int(t[word, u]) for t in tables[ix][slot][1:])

        def word_text(idx, size):
            return format(idx, "0%db" % size).translate(str.maketrans("01", "TR"))

        @lru_cache(None)
        def select(ix, slot, u):
            p, q = tables[ix][slot][1:3]
            return int((p[:, u]*u+q[:, u]*(G-u)).argmin())

        @lru_cache(None)
        def extract(ix, slot, w, u):
            n, links, info = graph[ix]
            target = scores(ix, slot, w, u)
            if n:
                mat, cp, cq, ca, cb = info
                nxt = int(mat[1, u])
                _, hp, lq = values[budget-n]
                a, b = int(hp[nxt]), int(lq[nxt])
                if target == (cp*a, cq*b, ca*a, cb*b):
                    needs[budget-n].add(nxt)
                    return intern("next", budget-n, nxt)
                if slot:
                    idx = select(ix, 0, u)
                    if scores(ix, 0, idx, u) == target:
                        return intern("edit", word_text(idx, length-n),
                                      extract(ix, 0, idx, u))
            assert n < length
            arm, rest = divmod(w, 1 << (length-n-1))
            left, right = links[arm]
            assert tuple(x+y for x, y in zip(scores(left, slot, rest, u),
                                              scores(right, slot, rest, u))) == target
            return intern("TR"[arm], extract(left, slot, rest, u),
                          extract(right, slot, rest, u))

        for req in sorted(needs[budget]):
            key = f"{budget}/{req}"
            if not budget:
                roots[key] = intern("high" if 2*req > G else "low")
                continue
            u = int(choices[budget][req])
            if u > G:
                roots[key] = intern("high" if u == G+1 else "low")
                continue
            ix = len(graph)-1
            w = select(ix, 1, u)
            roots[key] = intern("plan", word_text(w, length), extract(ix, 1, w, u))
        extract.cache_clear()
        select.cache_clear()
        tables = None
    return dict(H=H, budget=B, grid=G, entry=f"{B}/{G//2}",
                mirror="one fair bit per complete test; flip outcomes and final decision",
                roots=roots, nodes=nodes)


def verify(data):
    # Independent arithmetic: reconstruct raw probabilities directly from the
    # two triples. Neither posterior grids nor the planner enter the proof.
    assert (data["H"], data["grid"], data["budget"]) == (H, G, B)
    root, tree = data["roots"], data["nodes"]
    D, S = 30*20**H, 10**14

    @lru_cache(None)
    def mass(a, b, c, d):
        def f(x, y):
            return x**a*(20-x)**b*y**c*(20-y)**d
        z = 20**(H-a-b-c-d)
        A = (f(1,19)+f(10,1)+f(19,10))*z
        C = (f(19,1)+f(1,10)+f(10,19))*z
        return 9*A+C, A+9*C, 10*A, 10*C

    @lru_cache(None)
    def solve(budget, key):
        pointer = root[key]
        tag, *args = tree[pointer]
        if tag in ("high", "low"):
            return (0, S) if tag == "high" else (S, 0)
        assert tag == "plan" and budget > 0
        word, start = args
        assert len(word) == min(budget, H) and set(word) <= set("TR")

        def walk(pos, pending, used, seq, a, b, c, d):
            action, x, y = tree[pos]
            n = len(seq)
            if action == "next":
                assert 1 <= n <= min(H, budget) and x == budget-n
                hi, lo = solve(x, f"{x}/{y}")
                p, q, A, C = mass(a, b, c, d)
                return p*hi, q*lo, A*hi, C*lo, p, q
            if action == "edit":
                assert n and not used and len(x) == len(pending) and set(x) <= set("TR")
                return walk(y, x, True, seq, a, b, c, d)
            assert action in ("T", "R") and pending and pending[0] == action
            assert (seq+action).strip("T").count("T") == 0
            prefix = pending[1:], used, seq+action
            if action == "T":
                l = walk(x, *prefix, a, b+1, c, d)
                r = walk(y, *prefix, a+1, b, c, d)
            else:
                l = walk(x, *prefix, a, b, c, d+1)
                r = walk(y, *prefix, a, b, c+1, d)
            return tuple(i+j for i, j in zip(l, r))

        p, q, A, C, check_p, check_q = walk(start, word, False, "", 0, 0, 0, 0)
        assert check_p == check_q == D
        return (max(p, A)+D-1)//D, (max(q, C)+D-1)//D

    assert data['entry'] == f"{B}/{G//2}"
    x, y = solve(B, data["entry"])
    assert (x+y)*20 <= 2*S
    print("before mirror:", x, y, "scale", S)
    print("both risks <=", (x+y)/(2*S), "budget", B,
          "reachable menu entries", solve.cache_info().currsize, "nodes", len(tree))
    print("initial plan", tree[root[data["entry"]]][1])


def play(data, mirror, start_scene, query):
    """One real use needs an independent fair bit and two authorized callbacks.

    start_scene() returns a new opaque handle. query(handle, arm) returns one
    fresh Bernoulli bit for that scene. The caller counts every paid launch.
    This function is never called by the deterministic certificate.
    """
    root, nodes = data['roots'], data['nodes']
    node, count = root[data['entry']], 0
    while True:
        tag, *args = nodes[node]
        if tag in ("high", "low"):
            return ("high" if (tag == "high") != bool(mirror) else "low"), count
        if tag == "next":
            node = root[f"{args[0]}/{args[1]}"]
        elif tag in ("plan", "edit"):
            if tag == "plan":
                handle = start_scene()
            node = args[1]
        else:
            assert tag in ("T", "R") and count < B
            bit = query(handle, tag)
            assert bit in (0, 1)
            count += 1
            node = args[int(bit) ^ int(bool(mirror))]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    command, filename = sys.argv[1:]
    path = Path(filename)
    if command == "build":
        rule = compile_plan()
        verify(rule)
        with path.open("x", encoding="utf-8") as f:
            json.dump(rule, f, separators=(",", ":"))
    elif command == "verify":
        verify(json.loads(path.read_text(encoding="utf-8")))
    else:
        raise ValueError(command)
