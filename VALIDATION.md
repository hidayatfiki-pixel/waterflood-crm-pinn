# Computational validation of the candidate release

Validated on 14 December 2026 using Python 3.12.16, NumPy 2.3.5,
pandas 2.2.3, SciPy 1.17.0, and Matplotlib 3.10.8 in a Linux CPU
environment. See requirements.txt. These are the packaging-test versions;
the original CMG and Python software versions are not independently attested
by this test.

## What passed

- Dataset structural validation: 1,455 source scenario-time rows; seven
  scenarios, four producers, 5,208 modeling observations; 3,476 calibration/
  training and 1,732 test observations.
- **Archived-reference evaluation** (`--frozen-crm --archived-weights`):
  the checked CRM metrics, residual scenario metrics, neural results and
  model predictions agree with the original reference.
- **Frozen-CRM neural retraining** (`--frozen-crm`): all four variants,
  each with three initializations, completed the prescribed 500 iterations.
  In this environment, the checked scenario-/well-level RMSE and physics RMS
  as well as all checked model prediction and discrepancy columns reproduced
  the reference exactly (maximum reported absolute difference zero).
- **Full fresh CRM calibration and neural retraining** (no flags):
  successfully executed. Newly calibrated CRM test RMSE differed by no more
  than 1.13e-5 m³/d, and estimated connectivity differed by no more than
  2.63e-8. The largest time-constant difference was about 0.000418 days.
  The downstream refitted neural metrics, however, did not exactly reproduce
  the archived test/training tables: maximum absolute difference of
  scenario-level RMSE was 13.152 m³/d and well-level RMSE 19.032 m³/d
  across train and test. This illustrates sensitivity to refitting the CRM
  starting point and numerical optimization. Use the frozen-CRM mode for
  reference replication; use the fresh calibration mode as a distinct
  computational sensitivity exercise. No output was selected by tuning to
  the test metrics, and original archived results were not replaced.

The validation compares numerical outputs and not the visual pixels of
figures (font and renderer versions can differ). Both numerical manuscript
diagnostic figures can be regenerated; the permeability and water-saturation
maps are supplied as archived images and cannot be regenerated from the
well-level CSV. Original simulations and raw SR3 extraction were not rerun.

The CLI workflow was tested; the notebooks contain corresponding original
algorithm cells with outputs cleared. Notebook kernel setup itself was not
separately tested in a Jupyter UI.
