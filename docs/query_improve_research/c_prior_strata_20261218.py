"""Fit and screen source-level and conditional class priors on 25102 training-side rows."""
from pathlib import Path
import json
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.c_level_query_prior import load_query_prior

def fit(x,y):
    x=x.double()
    y=y.double()
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-6)
    z=torch.cat([(x-mu)/sd,torch.ones_like(x[:,:1])],1)
    reg=torch.eye(z.shape[1],dtype=z.dtype)*(.001*len(x))
    reg[-1,-1]=0
    w=z.new_zeros(z.shape[1])
    w[-1]=torch.logit(y.mean())
    for _ in range(12):
        p=(z@w).sigmoid()
        grad=z.T@(p-y)+reg@w
        hess=z.T@((p*(1-p))[:,None]*z)+reg
        w-=torch.linalg.solve(hess,grad)
    raw=w[:-1]/sd
    if not torch.isfinite(w).all() or raw[0]<=0:
        raise ValueError('Invalid conditional slope')
    return (raw[1:]/raw[0]).float()


def proxy(data,z):
    rows=[]
    for i in range(10):
        sub=data[:,0]==i
        y=data[sub,-1][z[sub].argsort(descending=True,stable=True)]
        precision=y.cumsum(0)/torch.arange(1,len(y)+1)
        rows.append(float((precision*y).sum()/y.sum())*100)
    return torch.tensor(rows)


def estimate(data):
    a,v=[data[key].flatten(0,1) for key in ('train','heldout')]
    w=load_query_prior('cpu')
    x=a[:,2:8]
    xv=v[:,2:8]
    logit=a[:,1]-x@w
    y=a[:,-1]
    features=torch.cat([logit[:,None],x],1)
    same=fit(features,y)
    print('refit vs fixed:',(same-w).tolist())
    terms=x[:,:4]*x[:,4:5]
    level=fit(torch.cat([features,terms],1),y)
    category=torch.stack([fit(features[a[:,0]==i],y[a[:,0]==i]) for i in range(10)])
    # Preserve the training mean of the original six-feature correction within each group.
    offset=torch.stack([(x[a[:,0]==i]@(w-u)).mean() for i,u in enumerate(category)])
    # Remove per-class base-rate differences during fitting, use one shared readout at inference.
    indicator=torch.nn.functional.one_hot(a[:,0].long(),10).float()
    shared=fit(torch.cat([features,indicator],1),y)[:6]
    z=v[:,1]
    d=z-xv@w
    cls=v[:,0].long()
    scores=dict(fixed=z,refit=d+xv@same,level=d+torch.cat([xv,xv[:,:4]*xv[:,4:5]],1)@level,
              category=d+(xv*category[cls]).sum(1)+offset[cls],shared=d+xv@shared)
    p=proxy(v,z)
    report={}
    for name,pred in scores.items():
        delta=proxy(v,pred)-p
        report[name]=dict(proxy_delta=float(delta.mean()),positive_classes=int((delta>0).sum()),
                scale=float((pred-z).std()),per_class=delta.tolist())
        print(name,round(float(delta.mean()),5),int((delta>0).sum()),round(float((pred-z).std()),4),
              [round(x,3) for x in delta.tolist()])
    return dict(fixed=w,refit=same,level=level,category=category,offset=offset,shared=shared),report


if __name__=='__main__':
    saved,info=estimate(torch.load(sys.argv[1],map_location='cpu',weights_only=True))
    Path(sys.argv[2]).write_text(json.dumps(dict(weights={k:v.tolist() for k,v in saved.items()},heldout=info),
                                             indent=2)+'\n')
