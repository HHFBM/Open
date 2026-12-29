"""Independent double-precision verification of the restricted-order bounds.

Uses every action and outcome string, with no simulated or sampled data.
The integer calculation remains authoritative. Only the selected pair
upper bounds for restricted words and one revision are verified here.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import torch
from check_strings import weights


@torch.no_grad()
def verify(row, device, which):
    H = row["H"]
    levels = [(k, z) for k, z in (("k1", 1), ("k2", 2), ("all", H-1))
              if k in row]
    keys = [(k, z, t) for k, z in levels for t in which]
    certs = [row[k][t] for k, z, t in keys]
    tensor = lambda x: torch.tensor(x, device=device, dtype=torch.float64)
    a = tensor([weights(9, c["upperAt"][0]) for c in certs])
    b = tensor([weights(1, c["upperAt"][1]) for c in certs])
    price = tensor([int(c["hi32"])/10**32 for c in certs])[:, None, None]
    cap = torch.tensor([z for k, z, t in keys], device=device)[:, None]
    grid = tensor([.05,.5,.95])
    x, y = grid.repeat_interleave(3), grid.repeat(3)
    idx = torch.arange(1<<H, device=device)
    cnt = torch.tensor([bin(i).count("1") for i in range(1<<H)], device=device)
    # fixed and pre are indexed by *all* full orders and outcome prefixes.
    # Count changes only within the newly selected suffix after a rewrite.
    for d in range(H,-1,-1):
        n, m = 1<<d, 1<<(H-d)
        u, v = idx[:n, None], idx[None, :n]
        a1 = cnt[u & v]
        a0 = cnt[u] - a1
        b1 = cnt[v] - a1
        b0 = d - cnt[u] - b1
        W = (x**b1[...,None]*(1-x)**b0[...,None]*
             y**a1[...,None]*(1-y)**a0[...,None]).reshape(-1,9).T.contiguous()
        p, q = [(vmat @ W).view(len(keys), n, n) for vmat in (a, b)]
        leaf = p*((p/q).log()-price*d)
        if d==H:
            fixed = pre = leaf
            continue

        def back(z):
            s = (z[...,::2]+z[...,1::2]).reshape(len(keys), n, m, n)
            if d:
                s = torch.maximum(s, leaf[:,:,None,:])
            return s

        nxt = back(fixed)
        suffix = idx[:m]
        transitions = cnt[(suffix ^ (suffix>>1)) & ((m>>1)-1)]
        legal = transitions[None, :] <= cap
        post = nxt.masked_fill(~legal[:,None,:,None], -torch.inf).amax(2, keepdim=True)
        fixed = nxt.flatten(1,2)
        # Before a revision the whole initially selected order must be legal.
        # Do not mask an intermediate suffix of the first word prematurely.
        if d:
            pre = torch.maximum(back(pre),post).flatten(1,2)
        else:
            start = back(pre).masked_fill(~legal[:,None,:,None], -torch.inf).amax(2,keepdim=True)
            residual = torch.stack([post[i] if t=="open" else start[i]
                                    for i,(_,_,t) in enumerate(keys)]).flatten().tolist()
    for k, val in zip(keys,residual):
        if not (math.isfinite(val) and abs(val)<1e-11):
            raise ValueError((H,k,val))
    return {k+"_"+t:r for (k,_,t),r in zip(keys,residual)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate",type=Path)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    parser.add_argument("--family",choices=["open","one","both"],default="both")
    args=parser.parse_args()
    rows=json.loads(args.certificate.read_text(encoding="utf-8-sig"))
    if [r["H"] for r in rows]!=list(range(3,11)):
        raise ValueError("expected eight horizons")
    modes=["open","one"] if args.family=="both" else [args.family]
    if args.device=="cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        torch.set_num_threads(min(8,torch.get_num_threads()))
    start=perf_counter()
    results=[verify(r,args.device,modes) for r in rows]
    elapsed=perf_counter()-start
    print(json.dumps(dict(backend=args.device,torch=torch.__version__,
        family=args.family,checks=sum(map(len,results)),
        max_abs=max(abs(x) for result in results for x in result.values()),
        elapsed=elapsed,peak_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
        last=results[-1]),indent=2))
