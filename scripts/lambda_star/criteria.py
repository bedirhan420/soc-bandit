# Üç ölçüt, λ ızgarasında (41 nokta): (1) mse: ||z − p||² (eski, yanlış uzay); (2) r_int: p ~ z doğrusal uyum artığı;
# (3) r_clk: tıklama olasılıklarının z⊗v üzerinde en iyi ortak doğrusal (LinUCB biçiminde) tahmininin artığı. λ̂ = argmin.
import numpy as np, glob, pandas as pd
from scipy.stats import spearmanr
def sig(p,V):
    pn=p/np.linalg.norm(p,axis=1,keepdims=True); Vn=V/np.linalg.norm(V,axis=1,keepdims=True)
    return 1/(1+np.exp(-8*(pn@Vn.T-0.9)))
lams=np.linspace(0,1,41); rows=[]
for f in sorted(glob.glob("scripts/lambda_star/pairs/*.npz")):
    d=np.load(f); zs,zn,p,V=d["zs"],d["zn"],d["p"],d["V"]; P=sig(p,V)
    parts=f.split("/")[-1][:-4].split("_"); h=float(parts[0]); s=float(parts[-2]); net="_".join(parts[1:-2]); seed=int(parts[-1])
    for l in lams:
        z=(1-l)*zs+l*zn
        mse=((z-p)**2).sum(1).mean()
        Z=np.hstack([z,np.ones((len(z),1))]); W,*_=np.linalg.lstsq(Z,p,rcond=None); r_int=((Z@W-p)**2).sum(1).mean()
        X=np.einsum("ni,mj->nmij",z,V).reshape(len(z)*50,-1); X=np.hstack([X,np.ones((len(X),1))])
        th,*_=np.linalg.lstsq(X,P.ravel(),rcond=None); r_clk=((X@th-P.ravel())**2).mean()
        rows.append(dict(h=h,net=net,s=s,seed=seed,lam=l,mse=mse,r_int=r_int,r_clk=r_clk))
df=pd.DataFrame(rows); df.to_csv("scripts/lambda_star/criteria_curves.csv",index=False)
