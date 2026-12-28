# ===================================================================
# ch14_sets.py -- Chapter 14, "Is it only these images?" and temperature scaling.
# The network and the training of ch14_experiments.py with OTHER training images: eight sets
# of 2,000 images (images 0..15,999), two seeds each, for five rows of the table; then the
# temperature T is chosen on the 2,000 validation images.
# Run in the folder that holds data/ (Fashion-MNIST).  Writes ch14_sets.json with rows
# [remedy, set, seed, test error, test loss, T, test loss with T].
# ===================================================================
import json, math, os, sys
import numpy as np, torch
from torch import nn
from torchvision.datasets import FashionMNIST
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch14_sets.json")
torch.set_num_threads(1);CE=nn.functional.cross_entropy
f=lambda t:FashionMNIST("data",train=t); d=f(True);X,y=d.data.flatten(1)/255.,d.targets;d=f(False);Xt,yt=d.data.flatten(1)/255.,d.targets;Xv,yv=X[50000:52000],y[50000:52000]
def aug(A):
    I=nn.functional.pad(A.view(-1,28,28),(1,)*4);n=len(I);r,c=torch.randint(3,(n,1,1)),torch.randint(3,(n,1,1));a=torch.arange(28);Z=I[torch.arange(n)[:,None,None],r+a[None,:,None],c+a[None,None,:]];q=torch.rand(n)<.5;Z[q]=Z[q].flip(2);return Z.flatten(1)
def run(a):
    torch.set_num_threads(1);name,S,seed=a;torch.manual_seed(seed);drop=.35 if name=="dropout" else 0;L=[]
    for u,v in((784,256),(256,256)):L+=[nn.Linear(u,v)]+([nn.BatchNorm1d(v)] if name=="batch" else [])+[nn.ReLU()]+([nn.Dropout(drop)] if drop else [])
    m=nn.Sequential(*L,nn.Linear(256,10))
    for l in m:
        if isinstance(l,nn.Linear):nn.init.kaiming_normal_(l.weight,nonlinearity="relu");nn.init.zeros_(l.bias)
    A,b=X[2000*S:2000*S+2000],y[2000*S:2000*S+2000];o=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=3 if name=="decay" else 0)
    for e in range(60):
        o.param_groups[0]["lr"]=1e-3*.5*(1+math.cos(math.pi*e/60))
        for j in torch.randperm(2000).split(64):
            loss=CE(m(aug(A[j]) if name=="copies" else A[j]),b[j]);o.zero_grad();loss.backward();o.step()
    m.eval()
    with torch.no_grad():zv,zt=m(Xv),m(Xt)
    G=np.linspace(.5,8,151);T=G[int(np.argmin([float(CE(zv/t,yv)) for t in G]))]
    return [name,S,seed,float((zt.argmax(1)!=yt).float().mean()),float(CE(zt,yt)),float(T),float(CE(zt/T,yt))]
if __name__=="__main__":
    from multiprocessing import Pool
    J=[(n,S,s) for S in range(8) for n in("nothing","dropout","decay","batch","copies") for s in(0,1)]
    with Pool(2) as P:R=P.map(run,J,chunksize=1)
    json.dump(R,open(OUT,"w"),indent=0)
    N=("nothing","dropout","decay","batch","copies");E={n:np.array([np.mean([r[3] for r in R if r[0]==n and r[1]==S]) for S in range(8)]) for n in N}
    for n in N:
        d=100*(E[n]-E["nothing"]);Q=[r for r in R if r[0]==n]
        print("%-8s error %.2f%% (sets: %s) | minus nothing %+.2f, SE over sets %.2f, better in %d of 8 | loss %.3f, after temperature %.2f: %.3f"%(n,100*E[n].mean(),(100*E[n]).round(1),d.mean(),d.std(ddof=1)/8**.5,(d<0).sum(),np.mean([r[4] for r in Q]),np.mean([r[5] for r in Q]),np.mean([r[6] for r in Q])))
