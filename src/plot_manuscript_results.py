from pathlib import Path
import pandas as pd, numpy as np, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
figs=Path('scog_figures'); figs.mkdir(exist_ok=True)
p=pd.read_csv('pinn_results/pinn_predictions.csv')
m=pd.read_csv('pinn_results/model_metrics_by_scenario.csv').query("split=='test'")
rs=pd.read_csv('crm_analysis/residual_scenario_split.csv').query("split=='test'").set_index('scenario')
x=p.query("scenario=='H03'").copy()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.labelsize':10})
blue='#17648d'; red='#b64835'; green='#23805d'; grey='#535b64'
fig,ax=plt.subplots(2,1,figsize=(7.4,4.2),sharex=True,layout='constrained')
for j,c,ls in [(1,blue,'-'),(2,red,'-'),(3,blue,'--'),(4,red,'--')]:
 a=x[x.producer==j]; ax[0].plot(a.elapsed_days,a.residual,label=f'P{j}',c=c,ls=ls,lw=1.25)
a=x.groupby('elapsed_days').residual.agg(net='sum',gross=lambda v:np.abs(v).sum())
ax[1].plot(a.index,a.gross,c=grey,lw=1.5,label='Sum of absolute residuals')
ax[1].plot(a.index,a.net,c=green,lw=1.4,label='Signed field residual')
for t in ax:
 t.axvline(3652,c='black',ls=':',lw=1.2); t.axvline(4245.948901,c=red,ls=':',lw=1.2); t.axhline(0,c='#a5a5a5',lw=.6); t.grid(axis='y',alpha=.18)
ax[0].legend(ncol=4,loc='upper left'); ax[1].legend(ncol=2,loc='upper left')
ax[0].set_ylabel('Well residual (m³/d)'); ax[1].set_ylabel('Field residual (m³/d)'); ax[1].set_xlabel('Elapsed time (days)')
fig.savefig(figs/'residual_cancellation.png',dpi=350); plt.close(fig)
a=x.query("producer==2 and split=='test'")
fig,ax=plt.subplots(3,1,figsize=(7.4,5.0),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.3,1.15,.7]})
for col,label,c,ls in [('q_cmg','CMG','black','-'),('q_crm','CRM',grey,'--'),('PINN_equal','Physics / equal',blue,'-'),('PINN_monitor','Physics / monitoring',green,'-')]:
 ax[0].plot(a.elapsed_days,a[col],c=c,ls=ls,label=label,lw=1.4)
for col,label,c,ls in [('residual','CMG − CRM','black','-'),('D_PINN_equal','Physics / equal − CRM',blue,'--'),('D_PINN_monitor','Physics / monitoring − CRM',green,'-')]:
 ax[1].plot(a.elapsed_days,a[col],c=c,ls=ls,label=label,lw=1.3)
ax[2].plot(a.elapsed_days,a.watercut*100,c=red,lw=1.4)
ax[2].axhline(1,c=grey,ls='--',lw=.8)
for t in ax:
 t.axvline(4245.948901,c=red,ls=':',lw=1.1); t.grid(axis='y',alpha=.18)
ax[1].axhline(0,c='#aaaaaa',lw=.6)
ax[0].legend(ncol=2,loc='upper right',fontsize=8.5); ax[1].legend(ncol=2,loc='upper right',fontsize=8.5)
ax[0].set_ylabel('Liquid rate (m³/d)'); ax[1].set_ylabel('Residual (m³/d)'); ax[2].set_ylabel('Water cut (%)'); ax[2].set_xlabel('Elapsed time (days)')
fig.savefig(figs/'h03_p2_discrepancy.png',dpi=350); plt.close(fig)
