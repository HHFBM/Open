"""Fixed empirical graph checks. Prints exact probabilities of declaring high."""
from collections import deque
import hashlib
from heapq import heappop, heappush
import json
import random
import time

VERSION = "bf-grid-v1"
N = 33
FAMILIES = {"dev": ("scatter", "baffles"), "holdout": ("rooms", "blocks")}
MAP_SEEDS = {"dev": 4619001, "holdout": 8731913}
WEIGHT_HUNDREDTHS = 165
NOISE_TENTHS = 60  # uniform additive perturbation in [-6,6], sampled once per cell
STRETCH_PERCENT = 115


def _key(*parts):
    raw = json.dumps([VERSION, *parts], ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _neighbors(v, cells):
    # Fixed four-neighbor order. Vertices are row-major IDs.
    x, y = v % N, v // N
    if x > 0 and cells[v-1]:
        yield v-1
    if x+1 < N and cells[v+1]:
        yield v+1
    if y > 0 and cells[v-N]:
        yield v-N
    if y+1 < N and cells[v+N]:
        yield v+N


def _draw(family, rng):
    cells = bytearray([1]) * (N*N)
    start, goal = N*rng.randrange(2, N-2), N*rng.randrange(2, N-2)+N-1
    if family == "scatter":
        density = rng.uniform(.17, .31)
        for v in range(N*N):
            if rng.random() < density:
                cells[v] = 0
    elif family == "baffles":
        for x in range(4, N-1, 5):
            gap = rng.randrange(1, N-2)
            for y in range(N):
                if not (gap <= y <= gap+1):
                    cells[y*N+x] = 0
    elif family == "rooms":
        # Per-room doors in both axes. Intersections stay closed.
        for wall in (8, 16, 24):
            for base in (0, 8, 16, 24):
                a, b = rng.randrange(1, 8), rng.randrange(1, 8)
                for offset in range(8):
                    if offset != a:
                        cells[wall*N+base+offset] = 0
                    if offset != b:
                        cells[(base+offset)*N+wall] = 0
            cells[wall*N+N-1] = 0
            cells[(N-1)*N+wall] = 0
    elif family == "blocks":
        for _ in range(rng.randint(12, 23)):
            w, h = rng.randint(2, 7), rng.randint(2, 7)
            x, y = rng.randrange(1, N-w), rng.randrange(N-h+1)
            for r in range(y, y+h):
                cells[r*N+x:r*N+x+w] = bytes(w)
    else:
        raise ValueError(family)
    cells[start] = cells[goal] = 1
    return bytes(cells), start, goal


def _reachable(cells, start, goal):
    """Only reject disconnected pairs. This is independent of search performance."""
    todo, seen = [start], {start}
    while todo:
        v = todo.pop()
        if v == goal:
            return True
        for u in _neighbors(v, cells):
            if u not in seen:
                seen.add(u)
                todo.append(u)
    return False


def _map(split, scene_id):
    family = FAMILIES[split][scene_id % len(FAMILIES[split])]
    for retry in range(128):
        key = _key("layout", split, MAP_SEEDS[split], family, scene_id, retry)
        graph = _draw(family, random.Random(int(key, 16)))
        if _reachable(*graph):
            return graph, family, retry, key
    raise RuntimeError("No connected pair in the specified attempts; retain the failed ID")


def _exact(cells, start, goal):
    """Scorer-only shortest distance in the unweighted graph."""
    queue, dist, pops = deque([start]), {start: 0}, 0
    while queue:
        v = queue.popleft()
        pops += 1
        if v == goal:
            return dist[v], pops
        for u in _neighbors(v, cells):
            if u not in dist:
                dist[u] = dist[v]+1
                queue.append(u)
    raise RuntimeError("Map generator and shortest-path scorer disagree")


def _search(cells, start, goal, budget, key):
    """One weighted A* search, with reopens and no shortest-path oracle."""
    begin = time.perf_counter_ns()
    if key is None:
        jitter, tie = [0]*(N*N), range(N*N)
    else:
        rng = random.Random(int(key, 16))
        jitter = [rng.randint(-NOISE_TENTHS, NOISE_TENTHS) for _ in range(N*N)]
        tie = [rng.getrandbits(32) for _ in range(N*N)]

    def item(v, g, link):
        d = abs(goal % N - v % N) + abs(goal // N - v // N)
        h10 = 0 if v == goal else max(0, d*10 + jitter[v])
        # Exact integer priority proportional to g + 1.65*h.
        return (1000*g + WEIGHT_HUNDREDTHS*h10, tie[v], v, g, link)

    queue = [item(start, 0, None)]
    best = {start: 0}
    pops = stale = expanded = 0
    path = None
    while queue and pops < budget:
        _, _, v, g, link = heappop(queue)
        if best[v] != g:
            stale += 1
            continue
        pops += 1
        if v == goal:
            path = [v]
            while link is not None:
                v0, link = link
                path.append(v0)
            path.reverse()
            break
        expanded += 1
        for u in _neighbors(v, cells):
            if g+1 < best.get(u, N*N+1):
                best[u] = g+1
                heappush(queue, item(u, g+1, (v, link)))
    status = "found" if path is not None else ("budget" if pops == budget else "empty")
    return dict(key=key, budget=budget, nonstale_pops=pops, expanded=expanded, stale_pops=stale,
                status=status, path=path, length=None if path is None else len(path)-1,
                search_ns=time.perf_counter_ns()-begin)


def _score(graph, path, shortest):
    if path is None:
        return False
    cells, start, goal = graph
    if path[0] != start or path[-1] != goal or any(
            u not in _neighbors(v, cells) for v, u in zip(path, path[1:])):
        raise ValueError("Invalid path")
    length = len(path)-1
    if length < shortest:
        raise ValueError("Invalid reference length")
    return 100*length <= STRETCH_PERCENT*shortest


from fractions import Fraction as F
from math import comb
from concurrent.futures import ProcessPoolExecutor

def instance(job):
    split, i, cap, noise=job
    global NOISE_TENTHS
    NOISE_TENTHS=noise
    graph,family,_,_=_map(split,i)
    shortest,_=_exact(*graph)
    short=long=0
    for rep in range(40):
        key=_key('noise',split,'bf05-reversed-v1',i,rep,'shared',0)
        a,b=(_score(graph,_search(*graph,limit,key)['path'],shortest) for limit in (cap//2,cap))
        assert a<=b
        short+=a
        long+=b
    return family,F(80*short-short**2,1600),F(long,40)

def rates(pairs):
    # Each visit to a fresh scene is uniform with replacement.
    assert len(pairs)==90
    mean=lambda f:sum(f(x,y) for x,y in pairs)/90
    w=F(58171281412,290130268633)
    always_miss=mean(lambda x,y:(1-x)**3)
    a=always_miss+2*mean(lambda x,y:x*(1-x))*mean(lambda x,y:1-x)
    b=always_miss+mean(lambda x,y:x)*mean(lambda x,y:(1-x)**2)
    pos=mean(lambda x,y:(1-x)*y)
    tie=mean(lambda x,y:x*y+(1-x)*(1-y))
    signed=sum(comb(j-1,4)*pos**5*tie**(j-5) for j in range(5,23))
    return {'free':str(w*a+(1-w)*b),'sign':str(signed)}

def cohort(executor,split,start,cap,noise):
    rows=list(executor.map(instance,[(split,i,cap,noise) for i in range(start,start+180)],chunksize=3))
    out={}
    for name in FAMILIES[split]:
        pairs=[(x,y) for fam,x,y in rows if fam==name]
        count=sum(y-x>=F(3,5) for x,y in pairs)
        out[name]=dict(count=count,TR=rates(pairs),TT=rates([(x,x) for x,y in pairs]),RR=rates([(y,y) for x,y in pairs]))
    return out

if __name__=='__main__':
    assert __debug__
    with ProcessPoolExecutor(8) as pool:
        primary=cohort(pool,'dev',0,384,60)
        assert [v['count'] for v in primary.values()]==[1,1]
        print('Original cap 384, qualifying graphs out of 90:',[v['count'] for v in primary.values()])
        for group,split,start in [('dev','dev',0),('shadow','dev',180),('holdout','holdout',0)]:
            d=cohort(pool,split,start,960,60)
            for family,r in d.items():
                print(group,family,r['count'],*[float(F(r['TR'][k])) for k in ('free','sign')])
                assert r['TR']['free']==r['TT']['free']
                assert max(F(r[q]['sign']) for q in ('TT','RR'))<=F(1,32)
            print(json.dumps([group,d],sort_keys=True))
