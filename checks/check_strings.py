"""Independent full-string check of check_joint.cjs. No sampling.

Usage: python check_strings.py path/to/joint_certificate.json --device cuda
Requires PyTorch. The BigInt calculation is authoritative. This check
keeps every trial order and every outcome string separately (float64).
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import torch


def weights(t, beta):
    # Row-major shape. The mirror mixture removes the odd perturbation.
    order = {2, 3, 7}
    vec = (1, -2, 1)
    w = [(40 + 5*beta*vec[i//3]*vec[i%3] +
          (108*t if i in order else (0 if i%4==0 else 108*(10-t))))/3600
         for i in range(9)]
    assert min(w)>0 and abs(sum(w)-1)<1e-14
    return w


@torch.no_grad()
def residuals(row, device):
    H = row['H']
    kinds = ['b0', 'preset', 'hit', 'b1', 'b2', 'free']
    tensor = lambda arr: torch.tensor(arr, device=device, dtype=torch.float64)
    a = tensor([weights(9, row[k]['upperAt'][0]) for k in kinds])
    b = tensor([weights(1, row[k]['upperAt'][1]) for k in kinds])
    prices = tensor([int(row[k]['hi32'])/10**32 for k in kinds])[:, None, None]
    # The first axis is a complete order (0=T), the second an outcome
    # string. Broadcast all nine latent types simultaneously.
    probs = tensor([.05,.5,.95])
    x, y = probs.repeat_interleave(3), probs.repeat(3)
    pop = torch.tensor([bin(i).count('1') for i in range(2**H)],device=device)
    masks = torch.arange(1,15,device=device)[:,None,None]
    times = torch.arange(1,H,device=device)[:,None,None]
    allocated = torch.arange(1<<H,device=device)[:,None]
    for d in range(H, -1, -1):
        size = 1<<d
        width = 1<<(H-d)
        w, o = allocated[:size], allocated[:size].T
        hit_r = pop[w & o]
        miss_r = pop[w]-hit_r
        hit_t = pop[o]-hit_r
        miss_t = d-pop[w]-hit_t
        probs9 = (x**hit_t[...,None] * (1-x)**miss_t[...,None] *
                  y**hit_r[...,None] * (1-y)**miss_r[...,None])
        mass = probs9.reshape(-1,9).T.contiguous()
        p,q = [(mat @ mass).reshape(len(kinds),size,size) for mat in (a,b)]
        leaf = p*((p/q).log()-prices*d)
        if d==H:
            fixed = leaf
            one, two, free = fixed[3:5], fixed[4], fixed[5]
            dated = fixed[1].expand(H-1,-1,-1)
            trigger = fixed[2].expand(14,-1,-1)
            continue

        def follow(z,stop):
            z = z[...,::2]+z[...,1::2]
            if not d:
                return z
            return torch.maximum(z.view(*z.shape[:-2],size,width,size),
                                 stop.unsqueeze(-2)).flatten(-3,-2)

        def revise(z):
            return z.unflatten(-2,(size,width)).amax(-2,keepdim=True).expand(
                *z.shape[:-2],size,width,size).flatten(-3,-2)

        fixed = follow(fixed,leaf)
        f = revise(fixed)
        two = torch.maximum(follow(two,leaf[4]),revise(follow(one[1],leaf[4])))
        two = torch.maximum(two,f[4])
        one = torch.maximum(follow(one,leaf[3:5]),f[3:5])
        free = revise(follow(free,leaf[5]))
        dated = torch.where(times==d,f[1],follow(dated,leaf[1]))
        event = 2*((allocated>>(H-d))&1)+(o&1)
        trigger = follow(trigger,leaf[2])
        if d:  # No last action or outcome at the empty prefix.
            trigger = torch.where(((masks>>event)&1).bool(),f[2],trigger)
    ans = torch.stack([z.amax() for z in (fixed[0],dated,trigger,one[0],two,free)])
    values = ans.tolist()
    if not all(math.isfinite(v) and abs(v)<1e-11 for v in values):
        raise ValueError((H, dict(zip(kinds, values))))
    return dict(zip(kinds,values))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('certificate',type=Path)
    arg.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=arg.parse_args()
    rows=json.loads(args.certificate.read_text(encoding='utf-8-sig'))
    assert [x['H'] for x in rows]==list(range(3,11))
    gpu=args.device=='cuda'
    if gpu:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        torch.set_num_threads(min(torch.get_num_threads(),8))
    start=perf_counter()
    results=[residuals(row,args.device) for row in rows]
    elapsed=perf_counter()-start
    print(json.dumps({'backend':args.device,'torch':torch.__version__,
          'largest_absolute_residual':max(abs(x) for row in results for x in row.values()),
          'comparisons':sum(map(len,results)),'elapsed_seconds':elapsed,
          'peak_tensor_bytes':torch.cuda.max_memory_allocated() if gpu else None,
          'ten_trial_residuals':results[-1]},indent=2))


if __name__=='__main__':
    main()
