"""Validate structure, units conventions and chronological split of the extracted data."""
import pandas as pd
import numpy as np
from pathlib import Path
p = pd.read_csv(Path("data/crm_pinn_master.csv"))
scenarios = {"H00","H01","H02","H03","H04","H05","O01"}
assert set(p.scenario) == scenarios
assert not p.duplicated(["scenario","elapsed_days"]).any()
assert len(p) == 1455
for case,g in p.groupby("scenario"):
    g = g.sort_values("elapsed_days")
    assert (g.elapsed_days.diff().dropna()>0).all()
    valid = g.loc[g.elapsed_days>=183]
    for j in range(1,5):
        assert np.isfinite(valid[f"qfluid_p{j}_rc_m3d"]).all()
        assert (valid[f"qfluid_p{j}_rc_m3d"]>=0).all()
    assert np.isfinite(valid.qinj_interval_avg_rc_m3d).all()
    assert (valid.qinj_interval_avg_rc_m3d>=0).all()
    assert (g.qinj_rc_m3d>=0).all()
used = p[p.elapsed_days>=183]
counts = (len(p),len(used)*4,int((used.elapsed_days<=3652).sum())*4,int((used.elapsed_days>3652).sum())*4)
assert counts==(1455,5208,3476,1732),counts
print("Data QC passed:",counts,"(source rows, producer observations, calibration, test)")
