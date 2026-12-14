from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares, minimize
import matplotlib.pyplot as plt

ROOT=Path.cwd()
INPUT=ROOT/'crm_pinn_master.csv'
if not INPUT.exists(): INPUT=ROOT/'data'/'crm_pinn_master.csv'
OUT=ROOT/'crm_results'; OUT.mkdir(exist_ok=True)
START_DAY=183.
SPLIT_DAY=3652. # about 10 years, no future labels in training
master=pd.read_csv(INPUT)
def forward(t,I,q0,f,tau):
    q=np.empty(len(t)); q[0]=q0
    for k in range(1,len(t)):
        a=np.exp(-(t[k]-t[k-1])/tau)
        q[k]=a*q[k-1]+(1-a)*f*I[k]
    return q
def metrics(y,p):
    e=y-p
    return dict(RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2) if np.var(y)>0 else np.nan)
out=[]; preds=[]; unconstrained=[]
for s,d in master.groupby('scenario',sort=False):
    d=d.loc[d.elapsed_days>=START_DAY].sort_values('elapsed_days').reset_index(drop=True)
    t=d.elapsed_days.to_numpy(); I=d.qinj_interval_avg_rc_m3d.to_numpy(); I[0]=d.qinj_rc_m3d.iloc[0]
    train=t<=SPLIT_DAY; test=~train; scale=max(np.mean(I[train]),1)
    Y=np.stack([d[f'qfluid_p{j}_rc_m3d'].to_numpy() for j in range(1,5)],axis=1)
    init=[]
    for j in range(4):
        y=Y[:,j]
        def residual(x): return (forward(t[train],I[train],y[0],*x)-y[train])/scale
        fits=[least_squares(residual,[.25,tau],bounds=([0,.01],[1,10000]),max_nfev=1000) for tau in [1,30,300]]
        fit=min(fits,key=lambda z: np.sum(z.fun**2)); init.append(fit.x)
        unconstrained.append({'scenario':s,'producer':j+1,'f':fit.x[0],'tau_day':fit.x[1]})
    init=np.array(init); x0=np.r_[init[:,0]/max(init[:,0].sum(),1),np.log(init[:,1])]
    def loss(x):
        q=np.column_stack([forward(t[train],I[train],Y[0,j],x[j],np.exp(x[j+4])) for j in range(4)])
        return np.mean(((q-Y[train])/scale)**2)
    constraint={'type':'ineq','fun':lambda x: 1-np.sum(x[:4])}
    bounds=[(0,1)]*4+[(np.log(.01),np.log(10000))]*4
    fit=minimize(loss,x0,method='SLSQP',bounds=bounds,constraints=constraint,options={'maxiter':500,'ftol':1e-13})
    if not fit.success or np.sum(fit.x[:4])>1+1e-6: raise RuntimeError(f'{s}: {fit.message}')
    for j in range(1,5):
        y=Y[:,j-1]; pressure=d[f'bhp_p{j}_kpa'].to_numpy()
        f,tau=fit.x[j-1],np.exp(fit.x[j+3]); p=forward(t,I,y[0],f,tau)
        result={'scenario':s,'producer':j,'f':f,'tau_day':tau,'train_n':sum(train),'test_n':sum(test),'bhp_train_span_kpa':np.ptp(pressure[train]),'bhp_test_span_kpa':np.ptp(pressure[test]),'tau_lower_bound':bool(tau<.0101),'tau_upper_bound':bool(tau>9990),'fit_success':fit.success}
        result.update({k+'_train':v for k,v in metrics(y[train],p[train]).items()}); result.update({k+'_test':v for k,v in metrics(y[test],p[test]).items()})
        out.append(result)
        preds.append(pd.DataFrame({'scenario':s,'producer':j,'elapsed_days':t,'split':np.where(train,'train','test'),'q_cmg':y,'q_crm':p,'residual':y-p,'watercut':d[f'watercut_p{j}_sc_frac'],'bhp_kpa':pressure}))
pd.DataFrame(unconstrained).to_csv(OUT/'crm_unconstrained_diagnostic.csv',index=False)
metrics_df=pd.DataFrame(out); predictions=pd.concat(preds,ignore_index=True)
metrics_df.to_csv(OUT/'crm_metrics.csv',index=False); predictions.to_csv(OUT/'crm_predictions.csv',index=False)
summary=metrics_df.groupby('scenario',sort=False).agg(f_sum=('f','sum'),tau_median=('tau_day','median'),RMSE_train_mean=('RMSE_train','mean'),RMSE_test_mean=('RMSE_test','mean'),R2_test_mean=('R2_test','mean'),tau_lower_bound_count=('tau_lower_bound','sum'),tau_upper_bound_count=('tau_upper_bound','sum')).reset_index()
summary.to_csv(OUT/'crm_scenario_summary.csv',index=False)
print(summary.to_string(index=False))
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,s in zip(axs.flat,['H00','H03','H04','H05']):
    d=predictions.query('scenario==@s and producer==1')
    ax.plot(d.elapsed_days,d.q_cmg,label='CMG',lw=1.5); ax.plot(d.elapsed_days,d.q_crm,'--',label='CRM',lw=1.5)
    ax.axvline(SPLIT_DAY,color='gray',ls=':',label='Train/test')
    ax.set(title=s,xlabel='Elapsed days',ylabel='Fluid rate (m³/d RC)'); ax.legend(fontsize=8); ax.grid(alpha=.2)
fig.savefig(OUT/'crm_cmg_comparison.png',dpi=180); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for j,d in metrics_df.groupby('producer'):
    axs[0].plot(d.scenario,d.f,marker='o',label=f'P{j}')
    axs[1].plot(d.scenario,d.RMSE_test,marker='o',label=f'P{j}')
axs[0].set(ylabel='Estimated connectivity',title='CRM connectivity'); axs[1].set(ylabel='RMSE (m³/d RC)',title='Chronological test error')
for ax in axs: ax.legend(); ax.grid(alpha=.2)
fig.savefig(OUT/'crm_sensitivity.png',dpi=180); plt.close(fig)
