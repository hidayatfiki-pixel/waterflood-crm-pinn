"""Compare key tables with the archived numerical results; do not require bitwise-identical refits."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
archive='--archived-weights' in sys.argv
def compare(file, keys, cols):
    a=pd.read_csv(Path('reference')/file).set_index(keys).sort_index()
    b=pd.read_csv(file).set_index(keys).sort_index()
    assert a.index.equals(b.index),file
    print(file)
    for col in cols:
        delta=np.nanmax(np.abs(a[col]-b[col]))
        print(f"  {col}: maximum absolute difference {delta:.9g}")
        if archive:
            assert np.allclose(a[col],b[col],rtol=1e-7,atol=1e-7,equal_nan=True),(file,col,delta)
compare('crm_results/crm_metrics.csv',['scenario','producer'],['f','tau_day','RMSE_train','RMSE_test'])
compare('crm_analysis/residual_scenario_split.csv',['scenario','split'],['rmse','field_rmse','cancellation_fraction'])
compare('pinn_results/model_metrics_by_scenario.csv',['scenario','model','split'],['RMSE','physics_RMS'])
compare('pinn_results/model_metrics_by_well.csv',['scenario','producer','model','split'],['RMSE','physics_RMS'])
compare('pinn_results/pinn_predictions.csv',['scenario','producer','elapsed_days'],['CRM','NN_equal','PINN_equal','NN_monitor','PINN_monitor','D_PINN_equal','D_PINN_monitor'])
print('Archived-weight verification passed.' if archive else 'Refit comparison completed; review differences against the reference (optimizer/platform sensitivity).')
