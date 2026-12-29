"""Independent optimal-stopping recursion on the *full* trial/outcome tree.

Optional floating-point cross-check. The directed integer bounds in
check_regroup.py are authoritative. No simulation or training.
"""
import argparse
import json
from time import perf_counter
import torch

@torch.no_grad()
def run(device):
    make=lambda x:torch.tensor(x,dtype=torch.float64,device=device)
    X=make([.05,.50,.95])
    x,y=X.repeat_interleave(3),X.repeat(3)
    pairs=torch.stack([1-x,x,1-y,y])
    event=torch.einsum("ai,bi,ci->abci",pairs,pairs,pairs).reshape(64,9)
    f=make([0,-1,1,1,0,-1,-1,1,0])
    g=make([-1,1,0,1,0,-1,0,-1,1])
    p=event @ (1/9+f/40+g/20)
    u=event @ (1/9+f/40-g/20)
    r=u/p
    b=(pairs @ pairs.T/9).flatten()
    mid=620
    grid=torch.arange(-mid,mid+1,device=device,dtype=torch.float64)
    base=make(1.02)
    # Convex chords in the raw likelihood ratio, not its logarithm.
    raw=(r.log()/base.log()).round(decimals=12)
    shift=raw.floor()
    weights=(r/(base**shift)-1)/.02
    idx=torch.arange(2*mid+1,device=device)[:,None]+shift.long()
    left=(idx<0)
    end=(idx>=2*mid)
    safe=idx.clamp(0,2*mid-1)
    initial=make(2.).log()-torch.log1p(base**grid)
    price=.00139817
    def step(v,t):
        # The state is at a completed instance boundary. Early exit from an
        # instance still leaves the other scheduled instances to be taken.
        fut=torch.lerp(v[safe],v[safe+1],weights)
        fut=torch.where(left,make_ln2-t*price,fut)
        fut=torch.where(end,initial[-1]+t*.4,fut)
        def choose(w):
            return torch.maximum(w[:,::4]+w[:,1::4],w[:,2::4]+w[:,3::4])
        v2=torch.maximum(b*v[:,None],choose(fut*p)-price*b)
        v1=torch.maximum(v[:,None]*.5,choose(v2)-price*.5)
        return (choose(v1)-price).flatten()
    make_ln2=make(2.).log()
    v=initial
    net=[]
    for t in range(495):
        v=step(v,t)
        net.append(v[mid])
    values=torch.stack(net)
    best,where=values.max(0)
    if best.item()>=-1e-4 or where.item()!=0:
        raise ArithmeticError("fixed allocation")
    two=step(torch.maximum(initial,step(initial,0)),1)[mid].item()
    if two<=0:
        raise ArithmeticError("second visit")
    return dict(fixed_count=values.numel(),best_fixed_net=best.item(),
                best_length=where.item()+1,interpolated_two_visit_net=two)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    opt=ap.parse_args()
    if opt.device=="cuda":
        torch.cuda.init()
        torch.cuda.synchronize()
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))
    start=perf_counter()
    result=run(opt.device)
    result.update(backend=opt.device,torch=torch.__version__,seconds=perf_counter()-start)
    print(json.dumps(result,indent=2))
