# Extracted synthetic reservoir observations

`crm_pinn_master.csv` contains 1,455 irregularly reported scenario-time rows
from seven synthetic CMG IMEX numerical simulations. The source SR3 filenames
are recorded as provenance only; they are not included. No measured field
data are used. No raw simulation outputs or CMG decks are needed to rerun the
subsequent CRM and neural analysis. The chronological modeling subset has
1,302 scenario-time rows, or 5,208 producer-time observations (3,476
calibration/training and 1,732 testing).

**RC** = reservoir conditions; **SC** = surface conditions. The subscript
`p{j}` in the CSV denotes one of four producers (j = 1, 2, 3, 4).
Blank numeric fields represent missing or unavailable quantities, not zero.

| Column or pattern | Definition | Unit |
|---|---|---|
| scenario | Numerical scenario code (see scenario_manifest.csv) | — |
| experiment_id | CMOST experiment identifier | — |
| source_sr3 | Source simulator result filename (provenance) | — |
| timestep_id | Simulator reporting timestep identifier | — |
| elapsed_days | Elapsed simulation time | d |
| timestamp | Simulation reporting date/time | — |
| qinj_rc_m3d | Reported water injection rate at RC | m³/d |
| bhp_inj_kpa | Injector bottom-hole pressure | kPa |
| cum_inj_rc_m3 | Cumulative injection at RC | m³ |
| cum_inj_sc_m3 | Cumulative injection at SC | m³ |
| qfluid_p{j}_rc_m3d | Producer total liquid rate at RC; target | m³/d |
| qo_p{j}_sc_m3d | Producer oil rate at SC | m³/d |
| qw_p{j}_sc_m3d | Producer water rate at SC | m³/d |
| bhp_p{j}_kpa | Producer bottom-hole pressure | kPa |
| watercut_p{j}_sc_frac | Producer water cut at SC | fraction |
| cum_fluid_p{j}_rc_m3 | Cumulative produced fluid at RC | m³ |
| cum_oil_p{j}_sc_m3 | Cumulative produced oil at SC | m³ |
| cum_water_p{j}_sc_m3 | Cumulative produced water at SC | m³ |
| reservoir_pressure_kpa | Reported sector reservoir pressure when available | kPa |
| pressure_observed | Flag for available reservoir pressure record | Boolean |
| injector_bhp_above_pvt_max | Source QC flag for injector BHP above tabulated PVT range; not a local grid-pressure measurement or model feature | Boolean |
| delta_days | Time elapsed since preceding source row for same scenario | d |
| qinj_interval_avg_rc_m3d | Interval-average injection from cumulative RC volume difference divided by elapsed time | m³/d |
| qfluid_p{j}_interval_avg_rc_m3d | Interval-average producer RC fluid rate from cumulative volume increments | m³/d |

The CRM and neural models predict the reported instantaneous total liquid
rate at RC, not the interval-average producer rate. The CRM forcing uses
interval-average realized injection. The source data retain original missing
water-cut records; missing lagged values in the monitoring model are handled
as specified in the code. The first source row in each scenario has no
preceding interval, and interval averages can therefore be blank there.
