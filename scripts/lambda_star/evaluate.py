import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
df=pd.read_csv("scripts/lambda_star/criteria_curves.csv"); emp=pd.read_csv("scripts/lambda_star/lambda_star_vs_empirical.csv")
na=pd.read_csv("results/report/e2a_phase_diagram/network_ablation.csv"); na=na[na.agent.str.startswith("net_mean")]
rel={(r["cond_users.homophily"],r["cond_network.kind"],r["cond_users.profile_noise_sd"],r.neighbor_weight):r.rel_regret for _,r in na.iterrows()}
grid=np.array([0,.25,.5,.75,1]); snap=lambda x: grid[np.abs(grid-x).argmin()]
cur=df.groupby(["h","net","s","lam"])[["mse","r_int","r_clk"]].mean().reset_index()
out=[]
for (h,n,s),c in cur.groupby(["h","net","s"]):
    e=emp[(emp.h==h)&(emp.net==n)&(emp.s==s)].iloc[0]
    row=dict(h=h,net=n,s=s,emp=e.lam_fit,emp_grid=e.lam_best,rel_best=e.rel_best)
    for k in ["mse","r_int","r_clk"]:
        l=c.lam.values[np.argmin(c[k].values)]; row[k]=l
        g=snap(l); row[k+"_loss"]=((0 if g==0 else rel[(h,n,s,g)])-e.rel_best)*100
        row[k+"_exact"]=g==e.lam_best
    out.append(row)
o=pd.DataFrame(out); pd.set_option("display.width",220)
print(o[["h","net","s","emp","mse","r_int","r_clk","mse_loss","r_int_loss","r_clk_loss"]].round(2).to_string())
for k in ["mse","r_int","r_clk"]:
    print(f"{k:6s} spearman {spearmanr(o[k],o.emp)[0]:.2f}  bias {np.mean(o[k]-o.emp):+.2f}  MAE {np.mean(abs(o[k]-o.emp)):.2f}  mean loss {o[k+'_loss'].mean():.2f}pp  max {o[k+'_loss'].max():.1f}  exact {o[k+'_exact'].sum()}/30  help/harm ok {((o[k].apply(snap)>0)==(o.emp_grid>0)).sum()}/30")
o.to_csv("scripts/lambda_star/criteria_vs_empirical.csv",index=False)
