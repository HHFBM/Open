"""Batched Bellman sign check for the paid-reference thresholds.

Uses analytic leaf masses and a different recursion from check_paid.py.
No sampling. The rational calculation is authoritative.
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import torch

def run(data,device):
    dtype=torch.float64
    make=lambda a:torch.tensor(a,dtype=dtype,device=device)
    t=make([.05,.5,.95])
    x,y=t.repeat_interleave(3),t.repeat(3)
    # Branch alphabet T0,T1,R0,R1. All matched laws agree through depth 2.
    L=torch.stack([1-x,x,1-y,y])
    leaf=torch.einsum('ai,bi,ci->abci',L,L,L).reshape(64,9)
    second=(L @ L.T)/9
    f=make([0,-1,1,1,0,-1,-1,1,0])
    g=make([-1,1,0,1,0,-1,0,-1,1])
    rows=data['rows']+[data['original']]
    a=make([float(Fraction(r['a'])) for r in rows])[:,None]
    b=make([float(Fraction(r['b'])) for r in rows])[:,None]
    A=(1/9+a*f+b*g) @ leaf.T
    B=(1/9+a*f-b*g) @ leaf.T
    negA=(1/9-a*f-b*g) @ leaf.T
    negB=(1/9-a*f+b*g) @ leaf.T

    def bellman(v,price):
        # v has shape (...,4,4,4) and price shape (...,1,1).
        def act(u):
            return torch.maximum(u[...,0]+u[...,1],u[...,2]+u[...,3])
        stage2=(act(v)-price*second).clamp_min(0)
        stage1=(act(stage2)-.5*price.squeeze(-1)).clamp_min(0)
        return act(stage1)-price[...,0,0]

    def kl(p,q):
        return (p*(p/q).log()).unflatten(-1,(4,4,4))

    def column(field):
        return make([r['full'][field] for r in rows])[:,None,None]

    # Check the optimizing dual against *every* early stopping tree via DP.
    u,v=kl(A,negA),kl(A,negB)
    z=kl(A,B)
    rho=column('joint_dual')
    lam=column('main_dual')
    joined=column('joint')
    base=column('main')
    aux=column('aux_rate')
    def mix(w):
        return v+(u-v)*w[...,None]
    residuals=torch.stack([bellman(mix(lam),base),bellman(z,aux),
                          torch.maximum(bellman(mix(rho),joined),
                                        bellman(z*(1-rho[...,None]),joined))])
    # Evaluate fixed prices at a dense deterministic grid of reference mismatches.
    i=6
    assert rows[i]['a']=='1/40' and rows[i]['b']=='1/20'
    eps=torch.arange(50001,device=device,dtype=dtype)[:,None]/100000
    left=A[i]+eps*(B[i]-A[i])
    right=B[i]+eps*(A[i]-B[i])
    p=base[i].expand(len(eps),1,1)
    curves=torch.stack([bellman(kl(left,right),p),bellman(kl(A[i],right),p)])
    errors=residuals.abs().amax().item()
    cuts=(curves>0).sum(dim=1).tolist()
    if not errors<1e-12 or not (curves.diff(dim=1)<=1e-13).all().item():
        raise ArithmeticError('dual or order check failed')
    if cuts[0] not in (24401,24402) or cuts[1] not in (49086,49087):
        raise ArithmeticError(cuts)
    return dict(dual_checks=residuals.numel(),max_abs=errors,grid_size=curves.numel(),
                positive_counts=cuts,sign_below_above=[[float(v[c-1]),float(v[c])]
                for v,c in zip(curves,cuts)])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    docs=json.loads(args.certificate.read_text(encoding="utf-8-sig"))
    if args.device=="cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        torch.set_num_threads(min(8,torch.get_num_threads()))
    start=perf_counter()
    result=run(docs,args.device)
    elapsed=perf_counter()-start
    result.update(backend=args.device,time=elapsed,torch=torch.__version__)
    print(json.dumps(result,indent=2))
