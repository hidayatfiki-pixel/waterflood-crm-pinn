from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
DATA = ROOT / 'data' / 'crm_pinn_master.csv'
INPUT = ROOT / 'crm_results'
OUT = ROOT / 'crm_analysis'
OUT.mkdir(exist_ok=True)
START_DAY, SPLIT_DAY = 183., 3652.
WC_THRESHOLDS = (0.01, 0.05)
PERTURB = 0.10
STEP_WINDOW = 60.  # days after first recorded new injection plateau
master = pd.read_csv(DATA)
params = pd.read_csv(INPUT / 'crm_metrics.csv')
pred = pd.read_csv(INPUT / 'crm_predictions.csv')
uncon = pd.read_csv(INPUT / 'crm_unconstrained_diagnostic.csv')
order = ['H00','H01','H02','H03','H04','H05','O01']
labels = dict(zip(order,['Homogeneous baseline','Homogeneous lower k','Homogeneous higher k',
                         'Weak two-zone','Strong two-zone','Diagonal channel','Producer BHP stress test']))
assert set(pred.scenario) == set(order)
assert not pred.duplicated(['scenario','producer','elapsed_days']).any()
assert np.allclose(pred.residual, pred.q_cmg-pred.q_crm)
assert (params.groupby('scenario').f.sum() <= 1+1e-6).all()
assert (params.tau_day > 0).all()
def save(d,name):
    d.to_csv(OUT / (name+'.csv'), index=False)
    return d
def err_metrics(e, w=None):
    e=np.asarray(e)
    d={'n':len(e),'bias':np.mean(e),'mae':np.mean(abs(e)),'rmse':np.sqrt(np.mean(e**2))}
    if w is not None:
        w=np.asarray(w); d['duration_day']=w.sum()
        d['rmse_time_weighted']=np.sqrt(np.average(e**2, weights=w)) if w.sum()>0 else np.nan
        d['bias_time_weighted']=np.average(e,weights=w) if w.sum()>0 else np.nan
    return d


base=params.query("scenario=='H00'").set_index('producer')
param=params.copy()
param['delta_f_vs_H00']=param.f-param.producer.map(base.f)
param['tau_ratio_vs_H00']=param.tau_day/param.producer.map(base.tau_day)
spacing=pred.query("split=='train'").groupby(['scenario','producer']).elapsed_days.apply(lambda x: np.median(np.diff(np.sort(x))))
param['median_train_dt_day']=[spacing.loc[(s,j)] for s,j in zip(param.scenario,param.producer)]
param['tau_below_median_dt']=param.tau_day<param.median_train_dt_day
save(param,'parameter_by_well')
rows=[]
for s,g in param.groupby('scenario',sort=False):
    rows.append(dict(scenario=s,description=labels[s],f_sum=g.f.sum(),f_min=g.f.min(),f_max=g.f.max(),
        allocation_divergence=0.5*abs(g.f-.25).sum(),tau_min_day=g.tau_day.min(),tau_median_day=g.tau_day.median(),
        tau_max_day=g.tau_day.max(),tau_below_median_dt_count=g.tau_below_median_dt.sum(),
        independent_f_sum=uncon.loc[uncon.scenario==s,'f'].sum(),
        mean_well_rmse_train=g.RMSE_train.mean(),mean_well_rmse_test=g.RMSE_test.mean(),
        mean_well_r2_test=g.R2_test.mean()))
summary=save(pd.DataFrame(rows),'parameter_scenario_summary')
print(summary.round(4).to_string(index=False))


pred=pred.sort_values(['scenario','producer','elapsed_days']).reset_index(drop=True)
pred['weight_day']=pred.groupby(['scenario','producer','split']).elapsed_days.diff().fillna(0)
rs=[]
for (s,j,split),g in pred.groupby(['scenario','producer','split'],sort=False):
    rs.append(dict(scenario=s,producer=j,split=split,**err_metrics(g.residual,g.weight_day)))
wellres=save(pd.DataFrame(rs),'residual_by_well_split')
check=wellres.merge(params[['scenario','producer','RMSE_train','RMSE_test']],on=['scenario','producer'])
assert np.allclose(check.rmse,np.where(check.split=='train',check.RMSE_train,check.RMSE_test))
rs=[]
for (s,split),g in pred.groupby(['scenario','split'],sort=False):
    # Field residual and well-level magnitude calculated on same timestamps
    field=g.groupby('elapsed_days').residual.agg(['sum',lambda x: abs(x).sum()])
    rs.append(dict(scenario=s,split=split,**err_metrics(g.residual,g.weight_day),
                   field_rmse=np.sqrt(np.mean(field['sum']**2)),
                   cancellation_fraction=1-abs(field['sum']).sum()/field.iloc[:,1].sum()))
res_summary=save(pd.DataFrame(rs),'residual_scenario_split')
print(res_summary.round(3).to_string(index=False))


events=[]; steps=[]
for s,d in master.groupby('scenario',sort=False):
    d=d.sort_values('elapsed_days')
    for target in [400,600,350,175]:
        match=d.loc[np.isclose(d.qinj_rc_m3d,target,rtol=1e-5,atol=1e-3),'elapsed_days']
        if not match.empty: steps.append(dict(scenario=s,target_rate_rc=target,first_recorded_day=match.iloc[0]))
    for j in range(1,5):
        w=d[f'watercut_p{j}_sc_frac']
        for threshold in WC_THRESHOLDS:
            hit=d.loc[w>=threshold,'elapsed_days']
            cross=hit.min() if len(hit) else np.nan
            events.append(dict(scenario=s,producer=j,threshold=threshold,first_crossing_day=cross,
                crossing_observed=bool(len(hit)),wc_max=w.max(),wc_missing=w.isna().sum(),
                crossing_split=('not_observed' if np.isnan(cross) else 'train' if cross<=SPLIT_DAY else 'test')))
events=save(pd.DataFrame(events),'watercut_events')
steps=save(pd.DataFrame(steps),'injection_steps')
phases=[]
for threshold in WC_THRESHOLDS:
    ev=events.loc[events.threshold==threshold,['scenario','producer','first_crossing_day']]
    x=pred.merge(ev,on=['scenario','producer'],validate='many_to_one')
    x['phase']=np.where(x.watercut.isna(),'unknown',np.where(x.first_crossing_day.notna() & (x.elapsed_days>=x.first_crossing_day),'post_crossing','pre_or_no_crossing'))
    for (s,j,split,phase),g in x.groupby(['scenario','producer','split','phase'],sort=False):
        phases.append(dict(scenario=s,producer=j,split=split,threshold=threshold,phase=phase,**err_metrics(g.residual,g.weight_day)))
phase=save(pd.DataFrame(phases),'residual_watercut_phase')
pred['step_window']=False
for r in steps.itertuples():
    pred.loc[(pred.scenario==r.scenario)&pred.elapsed_days.between(r.first_recorded_day,r.first_recorded_day+STEP_WINDOW),'step_window']=True
stepres=[]
for (s,j,split,window),g in pred.groupby(['scenario','producer','split','step_window'],sort=False):
    stepres.append(dict(scenario=s,producer=j,split=split,post_step=window,**err_metrics(g.residual,g.weight_day)))
save(pd.DataFrame(stepres),'residual_injection_step')
print(events.loc[events.crossing_observed].round(3).to_string(index=False))
print(phase.query("threshold==0.01 and phase=='post_crossing'").round(3).to_string(index=False))


def forward(t,I,q0,f,tau):
    q=np.empty(len(t)); q[0]=q0
    for k in range(1,len(t)):
        a=np.exp(-(t[k]-t[k-1])/tau)
        q[k]=a*q[k-1]+(1-a)*f*I[k]
    return q
def simulate(t,I,y,f,tau):
    return np.column_stack([forward(t,I,y[0,j],f[j],tau[j]) for j in range(4)])
sens=[]
for s in order:
    d=master.loc[(master.scenario==s)&(master.elapsed_days>=START_DAY)].sort_values('elapsed_days')
    t=d.elapsed_days.to_numpy()
    I=d.qinj_interval_avg_rc_m3d.to_numpy(copy=True); I[0]=d.qinj_rc_m3d.iloc[0]
    Y=np.column_stack([d[f'qfluid_p{j}_rc_m3d'] for j in range(1,5)])
    a=params.loc[params.scenario==s].sort_values('producer')
    f=a.f.to_numpy(); tau=a.tau_day.to_numpy()
    q=simulate(t,I,Y,f,tau)
    original=pred.loc[pred.scenario==s].pivot(index='elapsed_days',columns='producer',values='q_crm')
    assert np.allclose(t,original.index) and np.allclose(q,original.to_numpy(),atol=1e-7)
    for j in range(4):
        for par in ('f','tau'):
            for direction in (-1,1):
                f1=f.copy(); t1=tau.copy()
                if par=='f':
                    f1[j]=f[j]*(1+direction*PERTURB)
                    others=np.arange(4)!=j
                    f1[others]*=(f.sum()-f1[j])/f[others].sum()
                    assert np.isclose(f1.sum(),f.sum()) and np.all(f1>=0)
                else: t1[j]=tau[j]*(1+direction*PERTURB)
                q1=simulate(t,I,Y,f1,t1)
                for split,mask in [('train',t<=SPLIT_DAY),('test',t>SPLIT_DAY)]:
                    orig=np.sqrt(np.mean((Y[mask]-q[mask])**2))
                    new=np.sqrt(np.mean((Y[mask]-q1[mask])**2))
                    sens.append(dict(scenario=s,producer=j+1,parameter=par,perturbation_pct=direction*PERTURB*100,split=split,
                        rms_target_well_change=np.sqrt(np.mean((q1[mask,j]-q[mask,j])**2)),
                        rms_all_well_change=np.sqrt(np.mean((q1[mask]-q[mask])**2)),
                        original_pooled_rmse=orig,perturbed_pooled_rmse=new,delta_pooled_rmse=new-orig))
sens=save(pd.DataFrame(sens),'local_parameter_perturbation')
local=save(sens.groupby(['scenario','parameter','split'],sort=False).agg(mean_target_well_rms_change=('rms_target_well_change','mean'),mean_all_well_rms_change=('rms_all_well_change','mean')).reset_index(),'local_sensitivity_summary')
print(local.query("split=='test'").round(3).to_string(index=False))


plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.show()
    plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for a,col,title,log in [(ax[0],'f','(a) Effective connectivity',False),(ax[1],'tau_day','(b) Time constant (days; log color)',True)]:
    z=param.pivot(index='scenario',columns='producer',values=col).reindex(order).to_numpy()
    values=np.log10(z) if log else z
    im=a.imshow(values,aspect='auto',cmap='viridis')
    for i in range(7):
        for j in range(4):
            val=z[i,j]; text=f'{val:.3f}' if not log or val<1 else f'{val:.1f}'
            a.text(j,i,text,ha='center',va='center',color='white' if im.norm(values[i,j])<.55 else 'black',fontsize=9)
    a.set(xticks=range(4),xticklabels=['P1','P2','P3','P4'],yticks=range(7),yticklabels=order,title=title)
    cb=fig.colorbar(im,ax=a,shrink=.85); cb.set_label('log10(days)' if log else 'f')
finish(fig,'fig01_connectivity_tau')
colors=['#0072B2','#E69F00','#009E73','#CC79A7']
fig,axs=plt.subplots(4,2,figsize=(12,12),layout='constrained')
for a,s in zip(axs.flat,order):
    for j,c in enumerate(colors,1):
        g=pred.loc[(pred.scenario==s)&(pred.producer==j)]
        a.plot(g.elapsed_days/365.25,g.residual,label=f'P{j}',color=c,lw=1.2)
        ev=events.loc[(events.scenario==s)&(events.producer==j)&(events.threshold==.01),'first_crossing_day'].iloc[0]
        if np.isfinite(ev):
            k=np.argmin(abs(g.elapsed_days.to_numpy()-ev)); a.scatter(ev/365.25,g.residual.iloc[k],color=c,edgecolor='black',s=35,zorder=5)
    a.axhline(0,color='gray',lw=.7); a.axvline(SPLIT_DAY/365.25,color='black',ls=':',lw=1)
    a.set(title=s+' – '+labels[s],xlabel='Elapsed years',ylabel='CMG − CRM (m³/d RC)')
    a.grid(alpha=.18)
axs.flat[-1].axis('off')
handles,leg=axs.flat[0].get_legend_handles_labels()
axs.flat[-1].legend(handles,leg,loc='center',ncol=2,frameon=False)
axs.flat[-1].text(.5,.28,'Dotted line: holdout start\nCircle: first observed water cut ≥1%\nIndependent vertical scales',ha='center',transform=axs.flat[-1].transAxes)
finish(fig,'fig02_residual_timeseries')
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax,split in zip(axs,['train','test']):
    for j,c in enumerate(colors,1):
        v=wellres.query('split==@split and producer==@j').set_index('scenario').reindex(order)
        ax.bar(np.arange(7)+(j-2.5)*.19,v.rmse,width=.18,color=c,label=f'P{j}')
    ax.set(xticks=range(7),xticklabels=order,ylabel='RMSE (m³/d RC)',title=split.capitalize(),yscale='log')
    ax.grid(axis='y',alpha=.2); ax.legend(ncol=2,frameon=False)
finish(fig,'fig03_rmse_by_well')
fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
for i,(par,c) in enumerate([('f','#0072B2'),('tau','#E69F00')]):
    v=local.query("split=='test' and parameter==@par").set_index('scenario').reindex(order)
    ax.bar(np.arange(7)+(i-.5)*.35,v.mean_all_well_rms_change,width=.34,color=c,label=par)
ax.set(xticks=range(7),xticklabels=order,ylabel='RMS prediction change (m³/d RC)',title='Local sensitivity: ±10%, mean across wells and signs')
ax.legend(frameon=False); ax.grid(axis='y',alpha=.2)
finish(fig,'fig04_local_sensitivity')

