# %% [markdown]
# # 04 — CRM-informed neural network baseline
# Models: fixed analytical CRM, matched residual NN and physics-informed neural
# network (PINN) with soft discrete CRM residual. A second pair receives lagged
# monitoring variables. All seven scenarios share a neural model; same original
# chronological split, no test target used in fitting. Conditional evaluation
# with measured lagged monitoring is NOT a fully autonomous forecast.
# %%
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from scipy.special import expit
import matplotlib.pyplot as plt
ROOT = Path.cwd()
OUT = ROOT/'pinn_results'; OUT.mkdir(exist_ok=True)
SPLIT=3652.; SCALE=100.; LAMBDA=1.; RIDGE=1e-4; H=16
SEEDS=[7,19,42]; MAXITER=500
ORDER=['H00','H01','H02','H03','H04','H05','O01']
master=pd.read_csv(ROOT/'data/crm_pinn_master.csv')
metrics=pd.read_csv(ROOT/'crm_results/crm_metrics.csv')
p=pd.read_csv(ROOT/'crm_results/crm_predictions.csv')
assert not p.duplicated(['scenario','producer','elapsed_days']).any()
p=p.merge(metrics[['scenario','producer','f','tau_day']],on=['scenario','producer'],validate='many_to_one')
# CSV roundoff does not affect the rounded join keys; verify uniqueness.
p['day_key']=p.elapsed_days.round(7)
m=master[['scenario','elapsed_days','qinj_interval_avg_rc_m3d','cum_inj_rc_m3']].copy()
m['day_key']=m.elapsed_days.round(7)
assert not m.duplicated(['scenario','day_key']).any()
p=p.merge(m.drop(columns='elapsed_days'),on=['scenario','day_key'],validate='many_to_one')
p=p.sort_values(['scenario','producer','elapsed_days']).reset_index(drop=True)
assert len(p)==len(pd.read_csv(ROOT/'crm_results/crm_predictions.csv'))
train=p.split.eq('train').to_numpy(); test=~train
assert (p.elapsed_days.to_numpy()[train]<=SPLIT).all()
assert (p.elapsed_days.to_numpy()[test]>SPLIT).all()
g=p.groupby(['scenario','producer'],sort=False)
p['dt']=g.elapsed_days.diff()
first=p.dt.isna().to_numpy()
p['wc_lag']=g.watercut.shift()
p['bhp_lag']=g.bhp_kpa.shift()
# At the first observed day initial q is known identically for all models.
# No current/future CMG q, current water cut, or test labels are input.
p['wc_missing_lag']=p.wc_lag.isna().astype(float)
p['wc_lag_filled']=p.wc_lag.fillna(0.)
p['bhp_lag_filled']=p.bhp_lag.fillna(25000.)
a=np.exp(-p.dt.fillna(0).to_numpy()/p.tau_day.to_numpy())
q0=p.q_crm.to_numpy()/SCALE
y=p.q_cmg.to_numpy()/SCALE
prev=np.arange(len(p))-1
idx=np.where(~first)[0]
# exact baseline transition with interval-average commanded/realized injection
forcing=(1-a)*p.f.to_numpy()*p.qinj_interval_avg_rc_m3d.to_numpy()/SCALE
assert np.max(abs(q0[idx]-a[idx]*q0[prev[idx]]-forcing[idx]))<1e-7
edge=idx[train[idx]&train[prev[idx]]]
trainidx=np.where(train)[0]
# Fixed engineering units; transforms do not depend on held-out rate values.
Xbase=np.column_stack([q0,p.f.to_numpy()*4,np.log10(p.tau_day.to_numpy())/3,
                       p.qinj_interval_avg_rc_m3d.to_numpy()/600,p.cum_inj_rc_m3.to_numpy()/2e6])
Xmon=np.column_stack([Xbase,p.wc_lag_filled,p.wc_missing_lag,(p.bhp_lag_filled-25000)/2000])
assert np.isfinite(Xmon).all()
# %% [markdown]
# ## Architecture and soft physics residual
# qhat = qCRM + NN(x), projected to nonnegative rates using a smooth softplus.
# Initial rate fixed to common observed q0. The discrete exact CRM operator is
# R_k = qhat_k - exp(-dt/tau)*qhat_(k-1) - (1-exp(-dt/tau))*f*I_k.
# Loss = MSE_data + lambda * MSE_R + ridge * mean(weight²).
# Rates nondimensionalized by 100 m3/d. This is an ODE/discrete-physics-informed
# residual MLP, not a spatial PDE PINN; the constraint is soft because model
# discrepancy is deliberately allowed. Data-only ablation uses lambda=0.
# %%
def init_theta(d,seed):
    rng=np.random.default_rng(seed)
    return np.r_[rng.normal(0,0.27,(d,H)).ravel(),np.zeros(H),
                 rng.normal(0,0.22,(H,H)).ravel(),np.zeros(H),
                 rng.normal(0,0.025,H),0.]
def unpack(t,d):
    i=d*H; W1=t[:i].reshape(d,H); b1=t[i:i+H]; i+=H
    W2=t[i:i+H*H].reshape(H,H); i+=H*H; b2=t[i:i+H]; i+=H
    W3=t[i:i+H]; b3=t[-1]
    return W1,b1,W2,b2,W3,b3
def network(t,X,base,initial):
    W1,b1,W2,b2,W3,b3=unpack(t,X.shape[1])
    h1=np.tanh(X@W1+b1); h2=np.tanh(h1@W2+b2)
    raw=base+h2@W3+b3
    # Smooth nonnegative q, temperature 1 m3/d.
    z=0.01*np.logaddexp(0,raw/0.01)
    z[initial]=base[initial]
    d=expit(raw/0.01); d[initial]=0.
    return z,h1,h2,d
# Fit ONLY on training rows. Since sorted by trajectory, select/remap indices.
Xt_idx=trainidx; remap=np.full(len(p),-1,int); remap[Xt_idx]=np.arange(len(Xt_idx))
ei=remap[edge]; ej=remap[prev[edge]]; at=a[edge]; ft=forcing[edge]
def loss_grad(t,Xt,lam):
    W1,b1,W2,b2,W3,b3=unpack(t,Xt.shape[1])
    z,h1,h2,d=network(t,Xt,q0[Xt_idx],first[Xt_idx])
    error=z-y[Xt_idx]; R=z[ei]-at*z[ej]-ft
    loss=np.mean(error**2)+lam*np.mean(R**2)+RIDGE*np.mean(t*t)
    dz=2*error/len(error)
    np.add.at(dz,ei,2*lam*R/len(R)); np.add.at(dz,ej,-2*lam*at*R/len(R))
    dr=dz*d; dW3=h2.T@dr; db3=dr.sum()
    dh2=dr[:,None]*W3[None,:]*(1-h2*h2); dW2=h1.T@dh2; db2=dh2.sum(0)
    dh1=(dh2@W2.T)*(1-h1*h1); dW1=Xt.T@dh1; db1=dh1.sum(0)
    grad=np.r_[dW1.ravel(),db1,dW2.ravel(),db2,dW3,db3]+2*RIDGE*t/len(t)
    return loss,grad
# Numerical gradient direction check (avoids evaluating hundreds of coefficients)
t=init_theta(Xbase.shape[1],SEEDS[0]); rng=np.random.default_rng(123)
u=rng.normal(size=t.size); u/=np.linalg.norm(u)
eps=1e-5
v,grad=loss_grad(t,Xbase[train],LAMBDA)
fd=(loss_grad(t+eps*u,Xbase[train],LAMBDA)[0]-loss_grad(t-eps*u,Xbase[train],LAMBDA)[0])/(2*eps)
assert abs(fd-grad@u)<1e-6,(fd,grad@u)
print('Directional gradient check passed',flush=True)
# %% [markdown]
# ## Run the pre-specified four model variants
# Seeds and iterations fixed in advance; use ensemble mean, not best test seed.
# This quantifies initialization sensitivity, not calibrated uncertainty.
# %%
variants={'NN_equal':(Xbase,0.),'PINN_equal':(Xbase,LAMBDA),
          'NN_monitor':(Xmon,0.),'PINN_monitor':(Xmon,LAMBDA)}
logs=[]; weights={}; seedpred=[]
archive_mode='--archived-weights' in sys.argv
if archive_mode:
    archived_weights=np.load(ROOT/'reference/pinn_results/network_weights.npz',allow_pickle=False)
    archived_log=pd.read_csv(ROOT/'reference/pinn_results/training_log.csv').set_index(['model','seed'])
for name,(X,lam) in variants.items():
    preds=[]
    for seed in SEEDS:
        t0=init_theta(X.shape[1],seed)
        if archive_mode:
            row=archived_log.loc[(name,seed)]
            coeff=archived_weights[f'{name}_{seed}']
            res=SimpleNamespace(x=coeff,nit=int(row.iterations),success=bool(row.converged),
                                message=str(row.message),fun=loss_grad(coeff,X[train],lam)[0])
        else:
            res=minimize(loss_grad,t0,args=(X[train],lam),jac=True,method='L-BFGS-B',
                         options={'maxiter':MAXITER,'ftol':1e-10,'gtol':1e-6,'maxls':40})
        z=network(res.x,X,q0,first)[0]*SCALE
        assert np.isfinite(z).all() and (z>=0).all()
        assert np.allclose(z[first],p.q_crm.to_numpy()[first])
        R=(z[idx]-a[idx]*z[prev[idx]]-forcing[idx]*SCALE)
        logs.append(dict(model=name,seed=seed,lambda_physics=lam,iterations=res.nit,
                         converged=bool(res.success),message=str(res.message),objective=res.fun,
                         train_rmse=np.sqrt(np.mean((z[train]-p.q_cmg.to_numpy()[train])**2)),
                         train_phys_rms=np.sqrt(np.mean(R[train[idx]&train[prev[idx]]]**2))))
        weights[f'{name}_{seed}']=res.x
        preds.append(z)
        seedpred.append(pd.DataFrame({'scenario':p.scenario,'producer':p.producer,'elapsed_days':p.elapsed_days,
                                      'split':p.split,'model':name,'seed':seed,'q_pred':z}))
        print(name,seed,res.nit,res.success,round(logs[-1]['train_rmse'],3),flush=True)
    p[name]=np.mean(preds,axis=0)
    p[name+'_sd_seed']=np.std(preds,axis=0)
p['CRM']=p.q_crm
pd.DataFrame(logs).to_csv(OUT/'training_log.csv',index=False)
np.savez_compressed(OUT/'network_weights.npz',**weights)
pd.concat(seedpred,ignore_index=True).to_csv(OUT/'seed_predictions.csv',index=False)
# %% [markdown]
# ## Test metrics, physical violation and discrepancy
# Mean per-well errors preserve prior CRM convention. Physics residual reported
# as RMS discrete operator error for transitions within each split. Discrepancy
# D = PINN - CRM, so residual CRM = (CMG-PINN)+D. D is an estimator not ground truth.
# %%
models=['CRM']+list(variants)
rows=[]
for model in models:
    pred=p[model].to_numpy()
    p[model+'_phys_residual']=np.nan
    p.loc[idx,model+'_phys_residual']=pred[idx]-a[idx]*pred[prev[idx]]-forcing[idx]*SCALE
    for (s,j,split),d in p.groupby(['scenario','producer','split'],sort=False):
        err=d.q_cmg-d[model]; centered=d.q_cmg-d.q_cmg.mean()
        phys=d[model+'_phys_residual'].iloc[1:]
        rows.append(dict(model=model,scenario=s,producer=j,split=split,n=len(d),
                         RMSE=np.sqrt(np.mean(err**2)),MAE=np.mean(abs(err)),bias=err.mean(),
                         R2=1-np.sum(err**2)/np.sum(centered**2) if np.sum(centered**2)>1e-12 else np.nan,
                         physics_RMS=np.sqrt(np.mean(phys**2))))
well=pd.DataFrame(rows)
well.to_csv(OUT/'model_metrics_by_well.csv',index=False)
summ=well.groupby(['model','scenario','split'],sort=False)[['RMSE','MAE','bias','R2','physics_RMS']].mean().reset_index()
summ.to_csv(OUT/'model_metrics_by_scenario.csv',index=False)
print(summ.query("split=='test'").pivot(index='scenario',columns='model',values='RMSE').reindex(ORDER).round(3).to_string(),flush=True)
print(summ.query("split=='test'").pivot(index='scenario',columns='model',values='physics_RMS').reindex(ORDER).round(3).to_string(),flush=True)
for name in ['PINN_equal','PINN_monitor']:
    p['D_'+name]=p[name]-p.CRM
    p['residual_'+name]=p.q_cmg-p[name]
p.to_csv(OUT/'pinn_predictions.csv',index=False)
# Breakthrough timing: threshold crossing observed within simulated history.
ev=[]
for (s,j),d in p.groupby(['scenario','producer']):
    hit=d.loc[d.watercut>=0.01,'elapsed_days']
    bt=hit.min() if len(hit) else np.nan
    for split,dd in d.groupby('split'):
        for phase,h in dd.assign(phase=np.where(dd.watercut.isna(),'unknown',np.where(dd.elapsed_days>=bt,'post','pre_or_no_crossing'))).groupby('phase'):
            for mod in models:
                e=h.q_cmg-h[mod]
                ev.append(dict(scenario=s,producer=j,split=split,phase=phase,breakthrough_day=bt,model=mod,n=len(h),RMSE=np.sqrt(np.mean(e**2)),bias=e.mean()))
pd.DataFrame(ev).to_csv(OUT/'watercut_phase_metrics.csv',index=False)
# Overall test RMSE per seed (not used for selection).
sr=pd.concat(seedpred,ignore_index=True).merge(p[['scenario','producer','elapsed_days','q_cmg']],on=['scenario','producer','elapsed_days'],validate='many_to_one')
sr['sqerr']=(sr.q_pred-sr.q_cmg)**2
ss=sr.groupby(['model','scenario','producer','split','seed']).sqerr.mean().pow(.5).reset_index(name='RMSE')
ss.to_csv(OUT/'seed_metrics.csv',index=False)
# %% [markdown]
# ## Publication-ready figures, 300 dpi
# %%
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'CRM':'#777777','NN_equal':'#56B4E9','PINN_equal':'#0072B2','NN_monitor':'#E69F00','PINN_monitor':'#D55E00'}
fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained')
for i,mod in enumerate(models):
    v=summ.query("split=='test' and model==@mod").set_index('scenario').reindex(ORDER)
    ax.bar(np.arange(7)+(i-2)*.16,v.RMSE,width=.155,label=mod,color=colors[mod])
ax.set(xticks=range(7),xticklabels=ORDER,ylabel='Mean well RMSE (m³/d RC)',title='Chronological test — model comparison')
ax.legend(ncol=3,frameon=False); ax.grid(axis='y',alpha=.2)
fig.savefig(OUT/'fig01_test_rmse.png',dpi=300);plt.close(fig)
fig,axs=plt.subplots(4,2,figsize=(12,12),layout='constrained')
for ax,s,j in zip(axs.flat,ORDER,[1,1,1,2,2,4,2]):
    d=p.query('scenario==@s and producer==@j')
    ax.plot(d.elapsed_days/365.25,d.q_cmg,'k',label='CMG',lw=1.3)
    for mod in ['CRM','PINN_equal','PINN_monitor']:
        ax.plot(d.elapsed_days/365.25,d[mod],label=mod,color=colors[mod],lw=1.2,ls='--' if mod=='CRM' else '-')
    ax.axvline(SPLIT/365.25,color='k',ls=':',lw=.8)
    ax.set(title=f'{s} — P{j}',xlabel='Elapsed years',ylabel='Rate (m³/d RC)');ax.grid(alpha=.2)
axs.flat[-1].axis('off'); handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,loc='center',frameon=False)
fig.savefig(OUT/'fig02_model_trajectories.png',dpi=300);plt.close(fig)
fig,axs=plt.subplots(4,2,figsize=(12,12),layout='constrained')
for ax,s,j in zip(axs.flat,ORDER,[1,1,1,2,2,4,2]):
    d=p.query('scenario==@s and producer==@j')
    ax.plot(d.elapsed_days/365.25,d.q_cmg-d.CRM,color='#444444',label='CMG − CRM',lw=1.4)
    ax.plot(d.elapsed_days/365.25,d.D_PINN_equal,color=colors['PINN_equal'],label='PINN equal − CRM',lw=1.1)
    ax.plot(d.elapsed_days/365.25,d.D_PINN_monitor,color=colors['PINN_monitor'],label='PINN monitor − CRM',lw=1.1)
    ax.axvline(SPLIT/365.25,color='k',ls=':',lw=.8);ax.axhline(0,color='gray',lw=.7)
    ax.set(title=f'{s} — P{j}',xlabel='Elapsed years',ylabel='Difference (m³/d RC)');ax.grid(alpha=.2)
axs.flat[-1].axis('off'); handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,loc='center',frameon=False)
fig.savefig(OUT/'fig03_discrepancy.png',dpi=300);plt.close(fig)
json.dump({'split_day':SPLIT,'rate_scale':SCALE,'lambda':LAMBDA,'ridge':RIDGE,'hidden':[H,H],'seeds':SEEDS,'maxiter':MAXITER,
           'inputs_equal':['qcrm','4*f','log10(tau)/3','interval_injection/600','cumulative_inj/2e6'],
           'extra_monitor':['lag_watercut_imputed_zero','lag_watercut_missing_flag','(lag_BHP-25000)/2000']},open(OUT/'config.json','w'),indent=2)
print('ALL STEPS PASSED',flush=True)
