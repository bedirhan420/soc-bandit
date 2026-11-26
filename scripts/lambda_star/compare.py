import pandas as pd, numpy as np
from scipy.stats import spearmanr, pearsonr
ls=pd.read_csv("scripts/lambda_star/moments_seeds0-4.csv",names=["h","net","s","seed","A","B","C","lam"])
g=ls.groupby(["h","net","s"])[["A","B","C"]].mean().reset_index()
g["lam_pred"]=((g.A-g.C)/(g.A+g.B-2*g.C)).clip(0,1)
g=g.merge(ls.groupby(["h","net","s"]).lam.std().reset_index(name="lam_sd"))
na=pd.read_csv("results/report/e2a_phase_diagram/network_ablation.csv")
na=na[na.agent.str.startswith("net_mean")][["neighbor_weight","rel_regret","cond_users.homophily","cond_network.kind","cond_users.profile_noise_sd"]]
na.columns=["lam","rel","h","net","s"]
rows=[]
for (h,n,s),c in na.groupby(["h","net","s"]):
    c=pd.concat([c,pd.DataFrame([{"lam":0.0,"rel":0.0,"h":h,"net":n,"s":s}])]).sort_values("lam")
    b=c.loc[c.rel.idxmin()]
    co=np.polyfit(c.lam,c.rel,2); lc=float(np.clip(-co[1]/(2*co[0]),0,1)) if co[0]>0 else float(b.lam)
    rows.append(dict(h=h,net=n,s=s,lam_best=b.lam,lam_fit=lc,rel_best=b.rel,rel_at=dict(zip(c.lam,c.rel))))
m=g.merge(pd.DataFrame(rows),on=["h","net","s"])
grid=np.array([0,.25,.5,.75,1])
m["lam_pred_grid"]=m.lam_pred.apply(lambda x: grid[np.abs(grid-x).argmin()])
m["rel_at_pred"]=[r[l] for r,l in zip(m.rel_at,m.lam_pred_grid)]
m["loss_pp"]=(m.rel_at_pred-m.rel_best)*100
pd.set_option("display.width",250)
print(m[["h","net","s","A","B","C","lam_pred","lam_sd","lam_best","lam_fit","rel_best","rel_at_pred","loss_pp"]].round(3).to_string())
print("spearman pred~fit", spearmanr(m.lam_pred,m.lam_fit), "pearson", pearsonr(m.lam_pred,m.lam_fit)[0])
print("MAE fit", (m.lam_pred-m.lam_fit).abs().mean(), "exact", (m.lam_pred_grid==m.lam_best).mean(), "±1 step", ((m.lam_pred_grid-m.lam_best).abs()<=0.25).mean())
print("loss pp mean",m.loss_pp.mean(),"max",m.loss_pp.max())
m.drop(columns=["rel_at"]).to_csv("scripts/lambda_star/lambda_star_vs_empirical.csv",index=False)
